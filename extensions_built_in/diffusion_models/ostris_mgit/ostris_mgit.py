"""ostris_mgit: Ostris MGIT, a masked-decode (MaskGIT) text to image model. No diffusion, no noise,
no timestep: a Qwen3 block stack writes the image as a grid of discrete codes, which the image
tokenizer inside the checkpoint decodes (src/transformer.py, src/latent_di.py).

Sequence: [chat(prompt) <|boi_token|>] [image tokens]. Text is causal over text only, image tokens
see all text and all image tokens. Training runs both as one sequence; sampling runs the text once
per prompt and the image tokens over its cached keys / values.

Training: a fraction of each image's code cells is masked (which ones: a Halton order, the one the
sampler locks in) and the loss is the cross-entropy on the masked cells, plus the code feature loss:
the known cells keep their codes, each masked cell takes the head's best code, the frozen tokenizer
decodes that grid with a gradient and SigLIP 2 features of the decode are compared (MSE) with the
real image's (src/siglip_loss.py). The best code is not differentiable, so the gradient that reaches
a masked cell's logits is the one of its per digit distributions (straight through).
Sampling starts all masked; every step draws all masked cells, then locks some of them on a cosine
schedule, in Halton order. guidance_scale is logit CFG against the negative prompt.

Image prompts (src/vision.py): a batch row that comes with a control image, or a sample with a
ctrl_img, does not use its caption. Its prompt is [the control image] "Recreate this image": the
image goes through the checkpoint's frozen vision tower and its tokens stand in the prompt before
the text. A batch can mix the two.

name_or_path: ostris/ostris_mgit_preview (its checkpoint, used from the comfy checkpoints folder
when it is already there), a folder with that layout, or an Ostris MGIT .safetensors file. The
prompt tokenizer is the tokenizer/ folder next to the checkpoint, or the repo's. Saves are one
.safetensors file, all in one: the transformer at the save dtype, then in bf16 the vision tower
(model.visual.*) and the image tokenizer (tokenizer_di.*), which is what ComfyUI-Ostris-MGIT reads.
Rides SDTrainer's LLM route (``is_llm`` -> ``get_llm_loss``): needs the raw images in the batch (no
cache_latents). The prompt "embeds" are token ids, so cache_text_embeddings works.

model_kwargs:
    max_text_tokens          the prompt is cut at this many of its own tokens (default 256)
    timestep_shift           the masked fraction is drawn like a shifted flow timestep, 1 = all
                             masked (default 1: uniform)
    first_timestep_chance    per-image chance to force everything masked (default 0.1)
    code_siglip_loss_weight  weight of the code feature loss (default 1; 0 = off). Logged as
                             loss/code_siglip_mse. The tokenizer's decoder runs with a gradient at
                             the full image size: several GB more VRAM per image at 1024 px.
    siglip_loss_cutoff       only images with at least this share of their cells known take part in
                             the code feature loss (default 0.2). The others count as 0 in the batch mean.
    sample_temperature       the draw temperature of the first sampling step (default 1)
    sample_temperature_end   and of the last, linear between (default 0.2)
    sample_overwrite_locked  false (default): locked cells stay fixed. true / "temp": on every
                             sampling step, overwrite previously locked cells whose current code
                             falls below sample_overwrite_ratio using the step's sampling
                             temperature and sample CFG. "argmax": overwrite them with argmax.
    sample_overwrite_ratio   when sample_overwrite_locked is enabled, overwrite a locked cell only
                             when prob(current_code) / prob(best_code) < this (0 to 1, default
                             0.01; 1 = overwrite all locked cells unconditionally).
    corrupt_known_chance     training: share of known (unmasked) cells corrupted to a random wrong
                             code (0 to 1, default 0). Known-cell CE runs whenever
                             clean_known_loss_weight > 0 or (corrupt_known_chance > 0 and
                             corrupt_known_loss_weight > 0); logged unscaled as loss/ce_known,
                             loss/ce_known_clean, loss/ce_known_corrupt, and ar/corrupt_frac.
    clean_known_loss_weight    multiplier on CE loss for uncorrupted known cells (default 10 when
                             corrupt_known_chance > 0, else 0; set > 0 with corrupt_known_chance 0
                             for clean-only known loss).
    corrupt_known_loss_weight  multiplier on CE loss for corrupted known cells (default 1 when
                             corrupt_known_chance > 0, else 0).
    use_as_control_chance    training: the chance (default 0) that an image without a control image
                             is used as its own image prompt in place of its caption. Logged as
                             ar/control_rows, the share of the batch's images with an image prompt.
    lock_by_group            false (default): the Halton order is over (row, col, group), the known
                             cells spread over the image and over each position's codes. true: group
                             by group, for a tokenizer whose code groups are coarse to fine: every
                             position's first code, then every second code, and so on, each group in
                             its own Halton order over the image. Training masks and the sampler both
                             follow it, so a training image has its first groups known in full, one
                             in part and the rest masked. A model samples well only in the order it
                             was trained with: the released preview is false.
"""

import glob
import math
import os
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

from toolkit.accelerator import unwrap_model
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.basic import flush
from toolkit.config_modules import GenerateImageConfig, ModelConfig
from toolkit.metadata import get_meta_for_safetensors
from toolkit.models.base_model import BaseModel
from toolkit.models.FakeVAE import FakeVAE
from toolkit.models.v2.resolver import repo_id_from_name_or_path, resolve_component_file
from toolkit.samplers.custom_flowmatch_sampler import CustomFlowMatchEulerDiscreteScheduler
from toolkit.util.quantize import dequantize_if_quantized
from toolkit.util.streamed_safetensors import save_file_streamed

from .src.codes import halton_mask, halton_rank, straight_through_digits
from .src.latent_di import LatentDI, load_latent_di
from .src.siglip_loss import SIGLIP_REPO, SiglipFeatureLoss
from .src.transformer import IMAGE_PAD_ID, PATCH_PX, TOKENIZER_PREFIX, MGITTransformer, read_state, read_vision
from .src.vision import VisionTower

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO

REPO = "ostris/ostris_mgit_preview"
WEIGHTS_FILE = "ostris_mgit_preview.safetensors"
BOI_TOKEN = "<|boi_token|>"
VISION_PROMPT = "Recreate this image"  # the prompt of a batch row / sample that comes with a control image
LOGITS_CHUNK = 2048  # cells per logits chunk


class _FakeTextEncoder(nn.Module):
    """The trainer wants a text encoder object; the text runs inside the transformer."""

    def __init__(self):
        super().__init__()
        self._dtype = torch.float32
        self._device = torch.device("cpu")

    @property
    def dtype(self):
        return self._dtype

    @property
    def device(self):
        return self._device

    def to(self, *args, **kwargs):
        if "dtype" in kwargs:
            self._dtype = kwargs["dtype"]
        if "device" in kwargs:
            self._device = kwargs["device"]
        return super().to(*args, **kwargs)


class OstrisMGITModel(BaseModel):
    arch = "ostris_mgit"
    is_llm = True  # the trainer calls get_llm_loss: no noise / scheduler

    def __init__(self, device, model_config: ModelConfig, dtype="bf16", custom_pipeline=None, noise_scheduler=None, **kwargs):
        super().__init__(device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs)
        self.use_old_lokr_format = False
        self.is_flow_matching = True
        self.is_transformer = True
        self.target_lora_modules = ["MGITTransformer"]
        if self.model_config.ignore_if_contains is None:
            self.model_config.ignore_if_contains = ["embed_tokens"]  # the token table stays frozen
        kw = self.model_config.model_kwargs
        self.max_text_tokens = int(kw.get("max_text_tokens", 256) or 0)
        self.timestep_shift = float(kw.get("timestep_shift", 1.0))
        self.first_timestep_chance = float(kw.get("first_timestep_chance", 0.1))
        self.code_siglip_loss_weight = float(kw.get("code_siglip_loss_weight", 1.0) or 0.0)
        self.siglip_loss_cutoff = float(kw.get("siglip_loss_cutoff", 0.2) or 0.0)
        self.sample_temperature = float(kw.get("sample_temperature", 1.0))
        self.sample_temperature_end = float(kw.get("sample_temperature_end", 0.2))
        ow = kw.get("sample_overwrite_locked", False)
        if isinstance(ow, bool):
            self.sample_overwrite_locked = "temp" if ow else None
        elif ow in (None, "", "false", "False", "none", "off"):
            self.sample_overwrite_locked = None
        elif ow in ("temp", "argmax", "true", "True"):
            self.sample_overwrite_locked = "argmax" if ow == "argmax" else "temp"
        else:
            raise ValueError(f"{self.arch}: sample_overwrite_locked must be false, true/'temp', or 'argmax', got {ow!r}")
        self.sample_overwrite_ratio = float(kw.get("sample_overwrite_ratio", 0.01))
        if not 0.0 <= self.sample_overwrite_ratio <= 1.0:
            raise ValueError(f"{self.arch}: sample_overwrite_ratio must be from 0 to 1, got {kw.get('sample_overwrite_ratio')!r}")
        self.corrupt_known_chance = float(kw.get("corrupt_known_chance", 0.0) or 0.0)
        if not 0.0 <= self.corrupt_known_chance <= 1.0:
            raise ValueError(f"{self.arch}: corrupt_known_chance must be from 0 to 1, got {kw.get('corrupt_known_chance')!r}")
        default_clean = 10.0 if self.corrupt_known_chance > 0 else 0.0
        default_corrupt = 1.0 if self.corrupt_known_chance > 0 else 0.0
        self.clean_known_loss_weight = float(kw.get("clean_known_loss_weight", default_clean) or 0.0)
        if self.clean_known_loss_weight < 0.0:
            raise ValueError(f"{self.arch}: clean_known_loss_weight must be >= 0, got {kw.get('clean_known_loss_weight')!r}")
        self.corrupt_known_loss_weight = float(kw.get("corrupt_known_loss_weight", default_corrupt) or 0.0)
        if self.corrupt_known_loss_weight < 0.0:
            raise ValueError(f"{self.arch}: corrupt_known_loss_weight must be >= 0, got {kw.get('corrupt_known_loss_weight')!r}")
        self.use_as_control_chance = float(kw.get("use_as_control_chance", 0.0) or 0.0)
        self.lock_by_group = bool(kw.get("lock_by_group", False))
        if not 0.0 <= self.use_as_control_chance <= 1.0:
            raise ValueError(f"{self.arch}: use_as_control_chance must be from 0 to 1, got {kw.get('use_as_control_chance')!r}")
        # outside the module tree: never trained or quantized
        self.code_tokenizer: Optional[LatentDI] = None
        self.siglip_loss: Optional[SiglipFeatureLoss] = None  # loaded at the first loss that needs it
        self.vision_state: Dict[str, torch.Tensor] = {}  # model.visual.* on the cpu in bf16: carried to the saves
        self.vision_tower: Optional[VisionTower] = None  # built from vision_state at the first control image
        self._vision_ids: Dict[int, torch.Tensor] = {}  # vision tokens -> the control prompt's ids
        self.code_px = None
        self.additional_loss_logs = {}

    @staticmethod
    def get_train_scheduler():
        # never stepped (LLM route); the trainer wants one to exist
        return CustomFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0, use_dynamic_shifting=False)

    def get_bucket_divisibility(self):
        return PATCH_PX

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def _weights_path(self) -> str:
        """name_or_path -> the local checkpoint file"""
        path = self.model_config.name_or_path
        if os.path.isfile(path):
            return path
        if os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
            if len(files) != 1:
                raise FileNotFoundError(f"{self.arch}: expected one .safetensors checkpoint in {path}, found {len(files)}")
            return files[0]
        # a hub repo: its checkpoint, from the comfy checkpoints folder when it is already there
        ref = path if path.endswith(".safetensors") else f"{path}/{WEIGHTS_FILE}"
        return resolve_component_file(ref, folder="checkpoints", component="Ostris MGIT checkpoint", status_fn=self.print_and_status_update)

    def _load_prompt_tokenizer(self, weights: str):
        """the tokenizer/ folder next to the checkpoint, or the repo's"""
        from transformers import AutoTokenizer

        folder = os.path.join(os.path.dirname(os.path.abspath(weights)), "tokenizer")
        if os.path.isdir(folder):
            return AutoTokenizer.from_pretrained(folder)
        repo = repo_id_from_name_or_path(self.model_config.name_or_path, REPO)
        try:
            return AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")
        except Exception as e:
            raise RuntimeError(f"{self.arch}: no prompt tokenizer in {folder}, and the one of {repo} could not be loaded from the hub") from e

    def load_model(self):
        dtype = self.torch_dtype
        weights = self._weights_path()
        self.tokenizer = self._load_prompt_tokenizer(weights)
        code_tokenizer = load_latent_di(weights, self.device_torch, TOKENIZER_PREFIX)
        cfg = code_tokenizer.cfg
        self.code_px = cfg.spatial_compression

        self.print_and_status_update("Loading transformer")
        load_device = torch.device("cpu") if self.model_config.low_vram else self.device_torch
        transformer = MGITTransformer.from_state(read_state(weights, load_device, dtype))
        self.vision_state = read_vision(weights)
        if self.use_as_control_chance > 0 and not self.vision_state:
            raise ValueError(f"{self.arch}: use_as_control_chance needs a vision tower, and the checkpoint has none")
        have = tuple(int(v) for v in transformer.model.code_levels.tolist())
        side = transformer.code_side
        if have != tuple(cfg.levels) or transformer.code_groups != cfg.groups or side * self.code_px != PATCH_PX:
            raise ValueError(
                f"{self.arch}: the checkpoint's code layers are for FSQ {list(have)} with {side}x{side} x {transformer.code_groups} cells per token, "
                f"its tokenizer writes FSQ {list(cfg.levels)} with {cfg.groups} codes per {self.code_px} px"
            )
        flush()
        # quantize + offload + placement, all driven by model_config
        transformer.aitk_post_load(**self.component_load_kwargs("transformer"))
        flush()

        self.noise_scheduler = OstrisMGITModel.get_train_scheduler()
        # fake ones so the trainer doesnt break
        self.vae = FakeVAE().to(self.device_torch, dtype=dtype)
        self.text_encoder = _FakeTextEncoder().to(device=self.device_torch, dtype=dtype)
        self.model = transformer
        self.pipeline = None
        self.code_tokenizer = code_tokenizer
        self.print_and_status_update(
            f"ostris_mgit: FSQ {list(cfg.levels)} = {cfg.codebook_size} codes, {cfg.groups} per {self.code_px} px, {side}x{side} x {cfg.groups} cells per token"
            f"{', codes lock group by group' if self.lock_by_group else ''}"
        )

    # ------------------------------------------------------------------
    # trainer surface
    # ------------------------------------------------------------------
    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    def encode_images(self, image_list: torch.Tensor, device=None, dtype=None):
        # no latent space: the trainer's "latents" are the images
        return image_list.to(device or self.vae_device_torch, dtype=dtype or self.vae_torch_dtype)

    def decode_latents(self, latents: torch.Tensor, device=None, dtype=None):
        return latents.to(device or self.vae_device_torch, dtype=dtype or self.vae_torch_dtype)

    def save_model(self, output_path, meta, save_dtype):
        transformer = unwrap_model(self.model)
        save_dict = {}
        for key, value in transformer.state_dict().items():
            key = key.replace("._orig_mod.", ".")  # block compile
            value = dequantize_if_quantized(value).detach()
            # integer buffers stay integer
            save_dict[key] = value.to("cpu", dtype=save_dtype) if value.is_floating_point() else value.to("cpu")
        # bf16 whatever the save dtype
        save_dict.update(self.vision_state)
        for key, value in self.code_tokenizer.state_dict().items():
            save_dict[TOKENIZER_PREFIX + key] = value.to("cpu", dtype=torch.bfloat16) if value.is_floating_point() else value.to("cpu")
        if not output_path.endswith(".safetensors"):
            output_path += ".safetensors"
        # sequential writer: mmap save_file fails with EINVAL on ntfs3 for large files
        save_file_streamed(save_dict, output_path, metadata=get_meta_for_safetensors(meta, name=self.arch))

    def get_base_model_version(self):
        return self.arch

    def get_transformer_block_names(self) -> Optional[List[str]]:
        return ["model.language_model.layers"]

    # comfy LoRA key layout (diffusion_model.*)
    def convert_lora_weights_before_save(self, state_dict):
        return {k.replace("transformer.", "diffusion_model.").replace(".model.", "."): v for k, v in state_dict.items()}

    def convert_lora_weights_before_load(self, state_dict):
        new_sd = {}
        for key, value in state_dict.items():
            new_key = key.replace("diffusion_model.", "transformer.model.")
            # to load legacy keys
            new_sd[new_key.replace("transformer.model.model.", "transformer.model.")] = value
        return new_sd

    def get_generation_pipeline(self):
        return self

    def generate_images(self, image_configs, sampler=None, pipeline=None):
        # the LLM route hands samples no prompt embeds; as a diffusion arch the base class supplies
        # them (the trainer's cached ones when text embeddings are cached)
        self.is_llm = False
        try:
            return super().generate_images(image_configs, sampler=sampler, pipeline=pipeline)
        finally:
            self.is_llm = True

    def get_prompt_embeds(self, prompt) -> AdvancedPromptEmbeds:
        """Token ids of [chat(prompt) <|boi_token|>], one (1, L) row per prompt."""
        if not isinstance(prompt, list):
            prompt = [prompt]
        tok = self.tokenizer
        token_list = []
        for p in prompt:
            if self.max_text_tokens:
                own = tok.encode(p, add_special_tokens=False)
                if len(own) > self.max_text_tokens:
                    p = tok.decode(own[: self.max_text_tokens])
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            token_list.append(tok.encode(text + BOI_TOKEN, return_tensors="pt", add_special_tokens=False))
        pe = AdvancedPromptEmbeds(text_embeds=token_list)
        pe._frozen_dtype_keys = ["text_embeds"]
        return pe

    def _vision_prompt(self, control: torch.Tensor) -> Tuple[torch.Tensor, tuple]:
        """control (B, 3, H, W) in [0, 1] -> (ids (B, T) of [chat(image, VISION_PROMPT) <|boi_token|>],
        the vision argument of encode_text / forward_joint: the tower's tokens for the image)."""
        if not self.vision_state:
            raise ValueError(f"{self.arch}: a control image came in, but the checkpoint has no vision tower (model.visual.*) to read it with")
        if self.vision_tower is None:
            self.print_and_status_update("Loading the vision tower for control images")
            self.vision_tower = VisionTower(self.vision_state, self.device_torch)
        tokens, grid_h, grid_w = self.vision_tower(control)
        count = grid_h * grid_w
        if count not in self._vision_ids:
            tok = self.tokenizer
            content = [{"type": "image"}, {"type": "text", "text": VISION_PROMPT}]
            text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(text + BOI_TOKEN, add_special_tokens=False)
            if ids.count(IMAGE_PAD_ID) != 1:
                raise RuntimeError(f"{self.arch}: the chat template gave {ids.count(IMAGE_PAD_ID)} image tokens for one image")
            at = ids.index(IMAGE_PAD_ID)
            self._vision_ids[count] = torch.tensor(ids[:at] + [IMAGE_PAD_ID] * count + ids[at + 1 :], dtype=torch.long)
        ids = self._vision_ids[count].to(self.device_torch)[None].expand(control.shape[0], -1)
        return ids, (tokens, grid_h, grid_w)

    def _control_rows(self, batch: "DataLoaderBatchDTO", bs: int) -> torch.Tensor:
        """(B,) bool: the batch rows that came with a control image (the batch gives the others a black one)."""
        device = self.device_torch
        if getattr(batch, "control_tensor", None) is None:
            return torch.zeros(bs, dtype=torch.bool, device=device)
        items = getattr(batch, "file_items", None)
        if items is None or len(items) != bs:
            return torch.ones(bs, dtype=torch.bool, device=device)
        return torch.tensor([getattr(item, "control_tensor", None) is not None for item in items], device=device)

    def _stack_ids(self, ids_list) -> Tuple[torch.Tensor, torch.Tensor]:
        """per-prompt (1, L) or (L,) id rows -> right-padded (B, T) ids + (B, T) valid mask."""
        device = self.device_torch
        rows = [ids.reshape(-1).to(device, torch.long) for ids in ids_list]
        length = max(r.shape[0] for r in rows)
        pad = self.tokenizer.pad_token_id or 0
        ids = torch.stack([F.pad(r, (0, length - r.shape[0]), value=pad) for r in rows])
        valid = torch.stack([torch.arange(length, device=device) < r.shape[0] for r in rows])
        return ids, valid

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def _train_code_mask(self, indices: torch.Tensor) -> torch.Tensor:
        """indices (B, h, w, groups) -> (B, n) bool over indices.flatten(1): the masked cells. Per row
        the fraction is drawn like a shifted flow timestep (1 = all masked, the first sampling step)."""
        batch, h, w, groups = indices.shape
        device = indices.device
        u = torch.rand(batch, 1, device=device)
        fraction = self.timestep_shift * u / (1 + (self.timestep_shift - 1) * u)
        if self.first_timestep_chance > 0:
            fraction = torch.where(torch.rand(batch, 1, device=device) < self.first_timestep_chance, torch.ones_like(fraction), fraction)
        return halton_mask(fraction, h, w, groups, device, self.lock_by_group)

    def _masked_ce(self, states: torch.Tensor, targets: torch.Tensor, digits: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """(N, head_dim) states / (N,) targets -> (the per-cell CE, with digits the per-cell
        straight_through_digits (N, sum(levels)) or None), logits materialized LOGITS_CHUNK rows at a time."""
        transformer = self.model_unwrapped
        levels = self.code_tokenizer.cfg.levels

        def chunk_ce(h, t):
            logits = transformer.code_logits(h)
            out = (F.cross_entropy(logits, t, reduction="none"),)
            return out + ((straight_through_digits(logits, levels),) if digits else ())

        out = []
        for start in range(0, targets.shape[0], LOGITS_CHUNK):
            h, t = states[start : start + LOGITS_CHUNK], targets[start : start + LOGITS_CHUNK]
            out.append(checkpoint(chunk_ce, h, t, use_reentrant=False) if torch.is_grad_enabled() else chunk_ce(h, t))
        out = [torch.cat(parts) for parts in zip(*out)]
        return out[0], out[1] if digits else None

    def get_llm_loss(self, batch: "DataLoaderBatchDTO") -> torch.Tensor:
        device = self.device_torch
        if self.model.device == torch.device("cpu"):
            self.model.to(device)
        transformer: MGITTransformer = self.model_unwrapped
        images = getattr(batch, "tensor", None)
        if images is None:
            raise ValueError("ostris_mgit needs the raw images in the batch (disable cache_latents_to_disk)")
        with torch.no_grad():
            images = images.to(device, torch.float32)
            indices = self.code_tokenizer.encode(images)  # (B, h, w, groups)
            bs = indices.shape[0]
            # per row: its control image, or with use_as_control_chance the image itself, or its caption
            has_control = self._control_rows(batch, bs)
            own_control = ~has_control & (torch.rand(bs, device=device) < self.use_as_control_chance)
            ids_list, vision = [None] * bs, []
            for rows, source in ((has_control, getattr(batch, "control_tensor", None)), (own_control, (images + 1) / 2)):
                if rows.any():
                    # the caption is not used: the prompt is the control image + VISION_PROMPT
                    index = rows.nonzero().flatten()
                    row_ids, (tokens, grid_h, grid_w) = self._vision_prompt(source.to(device)[index])
                    vision.append((index, tokens, grid_h, grid_w))
                    for row, one in zip(index.tolist(), row_ids):
                        ids_list[row] = one
            if not bool((has_control | own_control).all()):
                embeds = getattr(batch, "prompt_embeds", None)
                if embeds is None:
                    embeds = self.get_prompt_embeds(batch.get_caption_list())
                text_ids = embeds.text_embeds
                if len(text_ids) == 1 and bs > 1:
                    text_ids = list(text_ids) * bs
                ids_list = [text_ids[row] if one is None else one for row, one in enumerate(ids_list)]
            ids, valid = self._stack_ids(ids_list)
            vision = vision or None
            masked = self._train_code_mask(indices)
            input_indices = indices
            use_known_loss = self.clean_known_loss_weight > 0 or (self.corrupt_known_chance > 0 and self.corrupt_known_loss_weight > 0)
            corrupt = torch.zeros_like(masked) if use_known_loss else None
            if self.corrupt_known_chance > 0:
                corrupt = (~masked) & (torch.rand_like(masked, dtype=torch.float32) < self.corrupt_known_chance)
                if bool(corrupt.any()):
                    codebook = self.code_tokenizer.cfg.codebook_size
                    # non-zero shift guarantees a wrong code on every corrupted cell
                    shift = torch.randint(1, codebook, indices.shape, device=device)
                    input_indices = torch.where(corrupt.view_as(indices), (indices + shift) % codebook, indices)

        # one sequence, not encode_text + forward_image: one block compile
        states = transformer.forward_joint(input_indices, ~masked.view_as(indices), ids, valid, vision=vision)
        # the cutoff: an image takes part in the code feature loss only with at least that share of
        # its cells known; the others count as 0 in the batch mean (the log is the mean over the ones that took part)
        code_rows = (1.0 - masked.float().mean(1)) >= self.siglip_loss_cutoff
        use_code_image = self.code_siglip_loss_weight > 0 and bool(code_rows.any())
        if use_known_loss:
            n_cells = masked.shape[1]
            ce_all, digit_weights = self._masked_ce(states.reshape(-1, states.shape[-1]), indices.flatten(), use_code_image)
            ce_all = ce_all.view(bs, n_cells)
            # masked CE keeps the standard scale; clean and corrupted known cells are weighted separately
            weight_masked = (1.0 / (masked.sum(1, keepdim=True) * bs)).expand_as(masked)
            loss_masked = (ce_all * weight_masked * masked).sum()
            clean_known = (~masked) & (~corrupt)
            loss_clean = (ce_all * clean_known).sum() / (bs * n_cells)
            loss_corrupt = (ce_all * corrupt).sum() / (bs * n_cells)
            loss = loss_masked + self.clean_known_loss_weight * loss_clean + self.corrupt_known_loss_weight * loss_corrupt
            logs = {
                "loss/ce": loss_masked.detach().item(),
                "loss/ce_known": (loss_clean + loss_corrupt).detach().item(),
                "ar/masked_frac": masked.float().mean().item(),
            }
            if self.corrupt_known_chance > 0:
                logs["ar/corrupt_frac"] = corrupt.float().mean().item()
            if bool(clean_known.any()):
                logs["loss/ce_known_clean"] = ce_all[clean_known].detach().mean().item()
            if bool(corrupt.any()):
                logs["loss/ce_known_corrupt"] = ce_all[corrupt].detach().mean().item()
        else:
            ce, digit_weights = self._masked_ce(states[masked], indices.flatten(1)[masked], use_code_image)
            # mean over each row's masked cells, then over rows
            weight = (1.0 / (masked.sum(1, keepdim=True) * bs)).expand_as(masked)[masked]
            loss = (ce * weight).sum()
            logs = {"loss/ce": loss.detach().item(), "ar/masked_frac": masked.float().mean().item()}
        if vision is not None or self.use_as_control_chance > 0:
            logs["ar/control_rows"] = (has_control | own_control).float().mean().item()
        if use_code_image:
            if self.siglip_loss is None:
                self.print_and_status_update(f"Loading the feature loss encoder ({SIGLIP_REPO})")
                self.siglip_loss = SiglipFeatureLoss(device)
            if use_known_loss:
                weights = digit_weights.view(bs, indices.shape[1] * indices.shape[2], -1)
            else:
                # known cells: their codes; masked cells: the head's best code, gradient to its digit distributions
                weights = self.code_tokenizer.digit_weights(indices)
                weights.view(bs, masked.shape[1], -1)[masked] = digit_weights.to(weights.dtype)
            decoded = self.code_tokenizer.decode_weights(weights[code_rows], indices.shape[1], indices.shape[2])
            code_siglip_mse = self.siglip_loss(decoded, images[code_rows])
            loss = loss + self.code_siglip_loss_weight * code_siglip_mse * code_rows.float().mean()
            logs["loss/code_siglip_mse"] = code_siglip_mse.detach().item()
        self.additional_loss_logs = logs
        return loss

    # ------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sample_codes(self, cond: dict, uncond: Optional[dict], cell_h: int, cell_w: int, steps: int, guidance: float, generator) -> torch.Tensor:
        """cond / uncond: encode_text results for one prompt (computed once, reused every step),
        uncond None for no CFG -> code ids (1, h, w, groups)."""
        transformer: MGITTransformer = self.model_unwrapped
        device = self.device_torch
        groups = transformer.code_groups
        shape = (1, cell_h, cell_w, groups)
        n = cell_h * cell_w * groups
        codes = torch.zeros((1, n), dtype=torch.long, device=device)
        locked = torch.zeros(n, dtype=torch.bool, device=device)
        # a fixed rank per cell: lower locks first
        rank = halton_rank(cell_h, cell_w, groups, 1, generator, by_group=self.lock_by_group)[0].to(device)
        steps = max(1, min(int(steps), n))
        for s in tqdm(range(steps), desc="  codes", leave=False, dynamic_ncols=True):
            free = (~locked).nonzero().flatten()
            temperature = self.sample_temperature
            if steps > 1:
                temperature += (self.sample_temperature_end - self.sample_temperature) * s / (steps - 1)
            temperature = max(temperature, 1e-5)
            grid, known = codes.view(shape), locked.view(shape)
            states = transformer.forward_image(grid, known, cond)[0]
            if uncond is not None:
                states_uncond = transformer.forward_image(grid, known, uncond)[0]

            def draw(cell_idx: torch.Tensor, temp: float, cur_codes: Optional[torch.Tensor] = None, ratio_thresh: float = 1.0) -> torch.Tensor:
                out = []
                for start in range(0, cell_idx.shape[0], LOGITS_CHUNK):
                    chunk = cell_idx[start : start + LOGITS_CHUNK]
                    logits = transformer.code_logits(states[chunk])
                    if uncond is not None:
                        logits_uncond = transformer.code_logits(states_uncond[chunk])
                        logits = logits_uncond + guidance * (logits - logits_uncond)
                    if cur_codes is not None and ratio_thresh < 1.0:
                        cur = cur_codes[start : start + LOGITS_CHUNK]
                        cur_logit = logits.gather(-1, cur[:, None])[:, 0]
                        max_logit = logits.max(-1).values
                        bad = torch.exp(cur_logit - max_logit) < ratio_thresh
                        updated = cur.clone()
                        if bool(bad.any()):
                            bad_pos = bad.nonzero().flatten()
                            bad_logits = logits[bad_pos]
                            if temp <= 0.0:
                                updated[bad_pos] = bad_logits.argmax(-1)
                            else:
                                probs = torch.softmax(bad_logits / temp, dim=-1)
                                u = torch.rand(bad_pos.shape[0], 1, generator=generator).to(device) * probs.sum(-1, keepdim=True)
                                updated[bad_pos] = torch.searchsorted(probs.cumsum(-1), u).clamp_(max=probs.shape[-1] - 1)[:, 0]
                        out.append(updated)
                    elif temp <= 0.0:
                        out.append(logits.argmax(-1))
                    else:
                        probs = torch.softmax(logits / temp, dim=-1)
                        u = torch.rand(chunk.shape[0], 1, generator=generator).to(device) * probs.sum(-1, keepdim=True)
                        out.append(torch.searchsorted(probs.cumsum(-1), u).clamp_(max=probs.shape[-1] - 1)[:, 0])
                return torch.cat(out)

            # the cosine schedule: 0 left after the last step; at least one cell locks per step
            left = min(int(n * math.cos(math.pi / 2 * (s + 1) / steps)), free.shape[0] - 1) if s < steps - 1 else 0
            keep = (-rank[free]).topk(free.shape[0] - left).indices
            newly = free[keep]
            if self.sample_overwrite_locked is None:
                picked = draw(free, temperature)
                codes[0, newly] = picked[keep]
                locked[newly] = True
            else:
                prev_locked = locked.nonzero().flatten()
                codes[0, newly] = draw(newly, temperature)
                if prev_locked.numel() > 0 and self.sample_overwrite_ratio > 0.0:
                    ow_temp = 0.0 if self.sample_overwrite_locked == "argmax" else temperature
                    codes[0, prev_locked] = draw(
                        prev_locked, ow_temp, cur_codes=codes[0, prev_locked], ratio_thresh=self.sample_overwrite_ratio
                    )
                locked[newly] = True
        return codes.view(shape)

    def _sample_text(self, embeds, prompt: str) -> dict:
        if embeds is None:
            embeds = self.get_prompt_embeds(prompt or "")
        ids, _ = self._stack_ids(embeds.text_embeds[:1])
        return self.model_unwrapped.encode_text(ids)

    @torch.no_grad()
    def generate_single_image(self, pipeline, gen_config: GenerateImageConfig, conditional_embeds, unconditional_embeds, generator, extra):
        device = self.device_torch
        if self.model.device == torch.device("cpu"):
            self.model.to(device)
        sc = self.get_bucket_divisibility()
        width = max(sc, int(gen_config.width // sc * sc))
        height = max(sc, int(gen_config.height // sc * sc))
        guidance = gen_config.guidance_scale
        if gen_config.ctrl_img is not None:
            # the sample's prompt is not used: the control image + VISION_PROMPT. The image keeps its own aspect
            ctrl = Image.open(gen_config.ctrl_img).convert("RGB")
            ids, vision = self._vision_prompt(torch.from_numpy(np.asarray(ctrl)).permute(2, 0, 1).float().div(255.0)[None])
            cond = self.model_unwrapped.encode_text(ids, vision=vision)
        else:
            cond = self._sample_text(conditional_embeds, gen_config.prompt)
        uncond = None
        if guidance is not None and guidance > 1.0:
            uncond = self._sample_text(unconditional_embeds, gen_config.negative_prompt)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(gen_config.seed))
        indices = self._sample_codes(cond, uncond, height // self.code_px, width // self.code_px, int(gen_config.num_inference_steps), guidance, gen)

        image = self.code_tokenizer.decode(indices)[0].float()
        arr = ((image + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(arr)
