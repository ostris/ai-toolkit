"""SenseNova-U1.6-8B-MoT (sensenova/SenseNova-U1.6-8B-MoT) for ai-toolkit,
text-to-image and edit.

Pixel space, no VAE: 32x32 px RGB per token. One Qwen3-8B checkpoint carries
understanding weights (the prompt / reference prefix, ``src/model.py``
SenseNovaPrefixEncoder, frozen) and a full second copy for generation
(SenseNovaTransformer, what LoRA trains). See ``src/model.py``.

``model.name_or_path`` defaults to the Comfy-Org/SenseNova-U1 repack (int8
convrot for the default convrot8 qtype, bf16 otherwise); a single
``.safetensors`` checkpoint (local or ``org/repo/file``) loads as named. The
prefix follows the text-encoder settings (quantize_te / qtype_te / TE
offloading) but is not ``self.text_encoder``: it runs inside every training
step, so cached text embeddings (token ids here) never unload it.

Editing is not a separate model: control images in the dataset (or sample
ctrl_img) ride in the prefix; without them it is text-to-image.

Training: noise std sqrt(tokens / 64) (capped at 16) like the vendor, the
model predicts x0 and the loss target is the clean image. Flow convention is
the toolkit's (sigma 1 = noise).
"""

import json
import os
from typing import TYPE_CHECKING, List, Optional

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen2Tokenizer

from toolkit.accelerator import unwrap_model
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.basic import flush
from toolkit.config_modules import GenerateImageConfig, ModelConfig
from toolkit.metadata import get_meta_for_safetensors
from toolkit.models.FakeVAE import FakeVAE
from toolkit.models.base_model import BaseModel
from toolkit.models.v2._mixin import OstrisModelMixin, _markers_from_header
from toolkit.samplers.custom_flowmatch_sampler import (
    CustomFlowMatchEulerDiscreteScheduler,
)
from toolkit.unloader import FakeTextEncoder

from .src.checkpoints import (
    VENDOR_REPO,
    generation_key_to_vendor,
    prefix_key_to_vendor,
    read_split,
    resolve_checkpoint,
)
from .src.model import (
    SenseNovaPrefix,
    SenseNovaPrefixEncoder,
    SenseNovaTransformer,
    resolution_noise_scale,
)
from .src.pipeline import DEFAULT_SHIFT, SenseNovaPipeline
from .src.prompt import prefix_layout, prepare_references, tokenize_prompt

if TYPE_CHECKING:
    from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO

HF_TOKEN = os.getenv("HF_TOKEN", None)

scheduler_config = {
    "num_train_timesteps": 1000,
    "shift": DEFAULT_SHIFT,
    "use_dynamic_shifting": False,
}


class SenseNovaModel(BaseModel):
    arch = "sensenova_u16"

    def __init__(
        self,
        device,
        model_config: ModelConfig,
        dtype="bf16",
        custom_pipeline=None,
        noise_scheduler=None,
        **kwargs,
    ):
        super().__init__(
            device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs
        )
        self.is_flow_matching = True
        self.is_transformer = True
        self.x0_pred = True
        self.target_lora_modules = ["SenseNovaTransformer"]
        self.supports_model_paths = True
        self.use_old_lokr_format = False
        self.lora_keys_use_comfy_prefix = True
        # references are resized in prepare_references, from the raw images
        self.use_raw_control_images = True
        self.has_multiple_control_images = True
        self.prefix_encoder: Optional[SenseNovaPrefixEncoder] = None
        self.shift = float(self.model_config.model_kwargs.get("shift", DEFAULT_SHIFT))
        # vendor training t_eps (inference uses 0.02)
        self.loss_t_eps = float(self.model_config.model_kwargs.get("loss_t_eps", 0.05))
        self._loss_sigmas: Optional[torch.Tensor] = None
        # sampling replays one captured forward per image
        self.use_cuda_graphs = bool(self.model_config.model_kwargs.get("cuda_graphs", True))

    @staticmethod
    def get_train_scheduler():
        return CustomFlowMatchEulerDiscreteScheduler(**scheduler_config)

    def get_bucket_divisibility(self):
        return 32  # 16 px patches, 2x2 merge

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load_model(self):
        self.print_and_status_update("Loading SenseNova-U1.6 model")
        mc = self.model_config
        gen_kwargs = self.component_load_kwargs("transformer")
        te_kwargs = self.component_load_kwargs("te")

        path = resolve_checkpoint(
            mc.name_or_path,
            qtype=(gen_kwargs["qtype"] or "").split("|", 1)[0] or None,
            hf_token=HF_TOKEN,
            status_fn=self.print_and_status_update,
        )
        self.print_and_status_update(f" - weights: {path}")

        def read_device(kwargs):
            # straight onto the gpu unless it parks on cpu (low_vram / offloading)
            if kwargs["offload"] or str(kwargs["device"]) == "cpu":
                return torch.device("cpu")
            return torch.device(kwargs["device"])

        OstrisModelMixin._readahead(path)
        gen_sd, prefix_sd, w8a16 = read_split(
            path, read_device(gen_kwargs), read_device(te_kwargs)
        )
        gen_sd = _markers_from_header(path, gen_sd)
        prefix_sd = _markers_from_header(path, prefix_sd)

        self.print_and_status_update("Loading generation transformer")
        transformer = SenseNovaTransformer.load_from_state_dict(gen_sd, self.torch_dtype)
        del gen_sd
        transformer.aitk_post_load(**gen_kwargs)
        flush()

        self.print_and_status_update("Loading prefix encoder (understanding weights)")
        prefix_encoder = SenseNovaPrefixEncoder.load_from_state_dict(
            prefix_sd, te_kwargs["dtype"]
        )
        del prefix_sd
        prefix_encoder.mark_w8a16(w8a16)
        prefix_encoder.aitk_post_load(**te_kwargs)
        prefix_encoder.eval().requires_grad_(False)
        flush()

        tokenizer = OstrisModelMixin._local_first(
            Qwen2Tokenizer.from_pretrained,
            VENDOR_REPO,
            validate=OstrisModelMixin._tokenizer_complete,
        )

        self.noise_scheduler = SenseNovaModel.get_train_scheduler()
        self.vae = FakeVAE().to(self.device_torch, dtype=self.torch_dtype)
        self.text_encoder = FakeTextEncoder(self.device_torch, self.torch_dtype)
        self.tokenizer = tokenizer
        self.prefix_encoder = prefix_encoder
        self.model = transformer
        self.pipeline = SenseNovaPipeline(self)
        self.print_and_status_update("Model Loaded")

    # ------------------------------------------------------------------
    # Prefix / noise helpers
    # ------------------------------------------------------------------
    def _ready(self, module):
        if not hasattr(module, "_memory_manager") and module.device.type == "cpu":
            module.to(self.device_torch)
        return module

    def noise_scale_for(self, height: int, width: int) -> float:
        return resolution_noise_scale(height, width, self.transformer.params)

    @torch.no_grad()
    def build_prefix(self, items) -> SenseNovaPrefix:
        """[(template ids, prepared references or None), ...] -> one batched
        prefix (keys / values per layer), encoded in a single pass."""
        encoder = self._ready(self.prefix_encoder)
        layouts = []
        for ids, references in items:
            references = list(references or [])
            layouts.append(
                (*prefix_layout(ids.reshape(-1).cpu(), references), references)
            )
        return encoder.encode(layouts, self.torch_dtype, self.device_torch)

    # ------------------------------------------------------------------
    # Generation (training previews)
    # ------------------------------------------------------------------
    def get_generation_pipeline(self):
        return SenseNovaPipeline(self)

    def generate_single_image(
        self,
        pipeline: SenseNovaPipeline,
        gen_config: GenerateImageConfig,
        conditional_embeds: AdvancedPromptEmbeds,
        unconditional_embeds: AdvancedPromptEmbeds,
        generator: torch.Generator,
        extra: dict,
    ):
        self._ready(self.model)
        sc = self.get_bucket_divisibility()
        gen_config.width = int(gen_config.width // sc * sc)
        gen_config.height = int(gen_config.height // sc * sc)

        paths = []
        for path in (
            gen_config.ctrl_img,
            gen_config.ctrl_img_1,
            gen_config.ctrl_img_2,
            gen_config.ctrl_img_3,
        ):
            if path is not None and path not in paths:
                paths.append(path)
        references = prepare_references(
            [TF.to_tensor(Image.open(p).convert("RGB")) for p in paths]
        )

        result = pipeline(
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            height=gen_config.height,
            width=gen_config.width,
            num_inference_steps=gen_config.num_inference_steps,
            sigmas=gen_config.sigmas,
            guidance_scale=gen_config.guidance_scale,
            latents=gen_config.latents,
            generator=generator,
            references=references,
            shift=self.shift,
        )
        return result[0]

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------
    @staticmethod
    def _batch_references(batch, batch_size: int) -> List[List[torch.Tensor]]:
        """Raw control images per item, [0, 1]."""
        control = batch.control_tensor_list
        if control is None:
            control = batch.control_tensor
        if control is None:
            return [[] for _ in range(batch_size)]
        if isinstance(control, torch.Tensor):
            if control.dim() == 5:
                return [list(item) for item in control]
            return [[item] for item in control]
        items = []
        for item in control:
            if isinstance(item, torch.Tensor):
                item = [item] if item.dim() == 3 else list(item)
            items.append([t for t in item if t is not None])
        return items

    def add_noise(self, original_samples, noise, timesteps, **kwargs):
        scale = self.noise_scale_for(*original_samples.shape[-2:])
        return super().add_noise(original_samples, noise * scale, timesteps, **kwargs)

    def get_noise_prediction(
        self,
        latent_model_input: torch.Tensor,  # (B, 3, H, W) noisy pixels
        timestep: torch.Tensor,  # 0..1000, 1000 = noise
        text_embeddings: AdvancedPromptEmbeds,
        batch: "DataLoaderBatchDTO" = None,
        **kwargs,
    ):
        self._ready(self.model)
        batch_size = latent_model_input.shape[0]
        ids_list = text_embeddings.text_embeds
        if len(ids_list) == 1 and batch_size > 1:
            ids_list = ids_list * batch_size
        refs = (
            self._batch_references(batch, batch_size)
            if batch is not None
            else [[] for _ in range(batch_size)]
        )
        prefix = self.build_prefix(
            [
                (ids, prepare_references(item_refs))
                for ids, item_refs in zip(ids_list, refs)
            ]
        )
        t = 1.0 - timestep.to(self.device_torch, torch.float32).reshape(-1) / 1000.0
        if t.shape[0] != batch_size:
            t = t.expand(batch_size)
        self._loss_sigmas = (1.0 - t).detach()
        return self.transformer(latent_model_input, t, prefix)

    def scale_loss(self, loss):
        """The vendor's loss: MSE between velocities derived from the x0
        prediction and the clean image, (x0 - noisy) / max(sigma, t_eps), i.e.
        the x0 error / max(sigma, t_eps)^2 per sample. Their per-image
        1 / sqrt(tokens) weight is a plain mean for same-size images (one
        bucket per batch), so it is not applied."""
        sigmas = self._loss_sigmas
        self._loss_sigmas = None  # one loss per forward
        if sigmas is None or loss.dim() < 1 or loss.shape[0] != sigmas.shape[0]:
            return loss
        weight = sigmas.to(loss.device).clamp_min(self.loss_t_eps).pow(-2).to(loss.dtype)
        return loss * weight.view(-1, *([1] * (loss.dim() - 1)))

    def get_prompt_embeds(self, prompt, control_images=None) -> AdvancedPromptEmbeds:
        if isinstance(prompt, str):
            prompt = [prompt]
        # (1, L) per prompt: predict_noise reads 2D list items as one batch item each
        pe = AdvancedPromptEmbeds(
            text_embeds=[tokenize_prompt(self.tokenizer, p)[None] for p in prompt]
        )
        pe.frozen_dtype_keys = ["text_embeds"]
        return pe

    def get_text_embedding_space_version(self) -> str:
        # caches written before the (1, L) layout held (L,) ids
        return f"{self.arch}_ids2d"

    def get_loss_target(self, *args, **kwargs):
        return kwargs.get("batch").latents.detach()

    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    # ------------------------------------------------------------------
    # Pixel space: no VAE
    # ------------------------------------------------------------------
    def encode_images(self, image_list, device=None, dtype=None):
        if device is None:
            device = self.vae_device_torch
        if dtype is None:
            dtype = self.vae_torch_dtype
        if isinstance(image_list, (list, tuple)):
            image_list = torch.stack([img for img in image_list])
        return image_list.to(device, dtype=dtype)

    def decode_latents(self, latents: torch.Tensor, device=None, dtype=None):
        if device is None:
            device = self.vae_device_torch
        if dtype is None:
            dtype = self.vae_torch_dtype
        return latents.to(device, dtype=dtype)

    # ------------------------------------------------------------------
    # Saving / bookkeeping
    # ------------------------------------------------------------------
    def save_model(self, output_path, meta, save_dtype):
        """One checkpoint in the vendor / ComfyUI layout (generation +
        understanding weights), loadable as name_or_path and by ComfyUI."""
        if not output_path.endswith(".safetensors"):
            output_path = output_path + ".safetensors"
        state_dict = {}
        for module, to_vendor in (
            (unwrap_model(self.model), generation_key_to_vendor),
            (self.prefix_encoder, prefix_key_to_vendor),
        ):
            for key, value in module.aitk_export_state_dict(dtype=save_dtype).items():
                state_dict[to_vendor(key)] = value
        # the importer consumed the W8A16 flag; keep it for ComfyUI
        for name, mlp in self.prefix_encoder.named_modules():
            marker = f"{name}.down_proj.comfy_quant"
            if getattr(mlp, "down_w8a16", False) and marker in state_dict:
                conf = json.loads(bytes(state_dict[marker].tolist()).decode("utf-8"))
                conf["full_precision_matrix_mult"] = True
                state_dict[marker] = torch.tensor(
                    list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8
                )
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        save_file(
            state_dict, output_path, metadata=get_meta_for_safetensors(meta, name=self.arch)
        )
        del state_dict
        flush()

    def get_base_model_version(self):
        return self.arch

    def get_transformer_block_names(self) -> Optional[List[str]]:
        return SenseNovaTransformer.get_transformer_block_names()

    def get_quantization_exclude_modules(self):
        return SenseNovaTransformer.get_quantization_exclude_modules()
