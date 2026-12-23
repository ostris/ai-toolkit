"""Qwen3.8-27B as a trainable text-generation model (arch ``qwen38``).

Image or video in (plus a .txt caption), text out. The frozen vision tower encodes
the media into embeddings [N, H] plus the processor's expanded placeholder span and
the MRoPE grid metadata (cached as the "latent" when latent caching is on). Training
runs the text stack on ``prefix + media span + instruction + assistant header +
caption`` with next-token cross-entropy on the caption (LoRA on the text stack;
towers, embeddings and lm_head stay frozen). ``is_llm`` routes the trainer to
``train_llm_accumulation`` -> ``get_llm_loss``: no noise, scheduler, VAE or prompt
encoding.

Weights: the ComfyUI single file (W4A8 codebook language model, int8 convrot
embeddings / lm_head / MTP / vision) is loaded with its quantization kept as-is
through the toolkit's convrotw4a8 / convrot8 backends, or an HF layout (bf16 shards)
is loaded and quantized to the requested qtype. See src/qwen38_model.py for the
model itself (static caches, CUDA-graph decode, MTP speculative decoding).

Samples: ``ctrl_img`` is the media file, the sample prompt is the instruction; the
generated text is written as a .txt.

model_kwargs:
  instruction            user-turn text used for every training item (default below)
  system_prompt          optional system message
  enable_thinking        keep the model's thinking mode on (default false: direct answers)
  max_pixels/min_pixels  image and video frame budget for the vision tower
  video_fps              fps the dataset extracted video frames at (dataset fps)
  max_new_tokens         sample generation budget (default 512)
  mtp_depth              MTP speculative draft depth for samples (default 3, 0 = off)
  mtp_draft_vocab        draft tokens are picked from the first N token ids (default 98304,
                         0 = full vocab); output is unchanged, only the acceptance rate can drop
  cuda_graph             CUDA-graph the decode step (default true)
  vision_bf16            run the vision tower with bf16 activations on its dequantized int8
                         weights (default true; int8 activations drift the image embeddings ~6%)
  loss_chunk             positions per lm_head chunk in the CE (default 512)
"""

import os
import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import AutoConfig, AutoProcessor

from toolkit.basic import flush
from toolkit.config_modules import GenerateImageConfig, ModelConfig
from toolkit.dto import DTO
from toolkit.models.base_model import BaseModel
from toolkit.models.v2.resolver import resolve_component_file
from toolkit.print import print_acc

from .src.qwen38_model import Qwen38Generator, build_sequence_embeds

BASE_REPO = "Qwen/Qwen3.8-27B"
DEFAULT_CHECKPOINT = "Comfy-Org/Qwen3.8-27B/text_encoders/qwen3.8_27b_w4a8.safetensors"
DEFAULT_INSTRUCTION = "Describe this in detail."
# MTP drafts argmax over the first token ids only: 99.8% of English caption tokens lie
# below this id (the vocab is 248k), and a draft outside it only costs acceptance
DEFAULT_DRAFT_VOCAB = 98304

KIND_IMAGE, KIND_VIDEO = 1, 2
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".webm", ".mkv", ".wmv", ".m4v", ".flv")
AUDIO_EXTS = (".mp3", ".wav", ".flac", ".aac", ".ogg", ".m4a")


def _media_kind(path: str) -> int:
    ext = os.path.splitext(path)[1].lower()
    if ext in AUDIO_EXTS:
        raise ValueError(f"Qwen3.5-family models take images and videos, not audio: {path}")
    return KIND_VIDEO if ext in VIDEO_EXTS else KIND_IMAGE


class Qwen38LLM(BaseModel):
    arch = "qwen38"
    is_llm = True
    # subclasses (other Qwen3.5-family checkpoints) override these
    model_label = "Qwen3.8"
    default_checkpoint = DEFAULT_CHECKPOINT
    base_repo = BASE_REPO
    # the data loader accepts image and video files in one dataset
    is_multimodal_llm = True
    sample_rate = 16000

    def __init__(self, device, model_config: ModelConfig, dtype="bf16", custom_pipeline=None, noise_scheduler=None, **kwargs):
        super().__init__(device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs)
        self.is_transformer = True
        # LoRA goes on the text stack only (vision tower, embeddings and lm_head stay frozen)
        self.target_lora_modules = ["Qwen38TextModel"]
        kw = self.model_config.model_kwargs
        self.instruction = str(kw.get("instruction", DEFAULT_INSTRUCTION))
        self.system_prompt: Optional[str] = kw.get("system_prompt", None)
        self.enable_thinking = bool(kw.get("enable_thinking", False))
        self.max_pixels = int(kw.get("max_pixels", 1024 * 1024))
        self.min_pixels = int(kw.get("min_pixels", 64 * 32 * 32))
        self.video_fps = float(kw.get("video_fps", 24))
        self.max_new_tokens = int(kw.get("max_new_tokens", 512))
        self.mtp_depth = int(kw.get("mtp_depth", 3))
        self.mtp_draft_vocab = int(kw.get("mtp_draft_vocab", DEFAULT_DRAFT_VOCAB))
        self.cuda_graph = bool(kw.get("cuda_graph", True)) and self.device_torch.type == "cuda"
        self.vision_bf16 = bool(kw.get("vision_bf16", True))
        self.loss_chunk = int(kw.get("loss_chunk", 512))
        self.debug = bool(kw.get("debug", False))
        self.processor = None
        self.additional_loss_logs = {}

    @staticmethod
    def get_train_scheduler():
        # no diffusion: the trainer never samples timesteps for this model
        return None

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def _config_source(self, ckpt: Optional[str] = None) -> str:
        """HF repo / dir holding config + processor. ckpt: the resolved single file, if any."""
        extras = self.model_config.extras_name_or_path
        if extras and extras != self.model_config.name_or_path and not extras.endswith(".safetensors"):
            return extras
        return self.base_repo

    def load_model(self):
        dtype = self.torch_dtype
        device = self.device_torch
        name_or_path = self.model_config.name_or_path or self.default_checkpoint
        label = self.model_label
        want_quant = self.model_config.quantize
        qtype = self.model_config.qtype
        if self.model_config.layer_offloading and self.model_config.layer_offloading_transformer_percent > 0:
            raise NotImplementedError(f"Layer offloading is not implemented for {self.arch}")

        from .src.qwen38_load import dequantize_vision_tower, load_qwen38

        if name_or_path.endswith(".safetensors"):
            ckpt = resolve_component_file(name_or_path, folder="text_encoders", component=label)
            self.print_and_status_update(f"Loading {label} from {os.path.basename(ckpt)}")
            source = ckpt
            cfg_src = self._config_source(ckpt)
        else:
            self.print_and_status_update(f"Loading {label} from {name_or_path}")
            source = name_or_path
            cfg_src = self._config_source()
            if os.path.isdir(name_or_path) or "/" in name_or_path:
                cfg_src = name_or_path if self.model_config.extras_name_or_path in (None, "", name_or_path) else cfg_src
        config = AutoConfig.from_pretrained(cfg_src)
        model, prequantized = load_qwen38(source, config, dtype, device, status_fn=self.print_and_status_update)
        if prequantized:
            model.aitk_is_quantized = True
            if want_quant and qtype not in ("convrotw4a8", "convrot8"):
                print_acc(f"Checkpoint is pre-quantized (W4A8 / int8 convrot); keeping it instead of {qtype}")
            want_quant = False
        if self.vision_bf16 and prequantized:
            n = dequantize_vision_tower(model, dtype)
            print_acc(f"Vision tower: {n} int8 linears dequantized to {dtype} (model_kwargs.vision_bf16)")
        if prequantized and model.mtp is not None:
            from toolkit.util.ostris_quant import OstrisLinear
            from toolkit.util.quantize import get_qtype, quantize

            # bf16 draft linears in a quantized file (the W4A8 9B ships its MTP layer in bf16):
            # read once per draft token, and drafts only steer acceptance, never the output
            if any(isinstance(m, torch.nn.Linear) and not isinstance(m, OstrisLinear) for m in model.mtp.modules()):
                quantize(model.mtp, weights=get_qtype("convrot8"))
                print_acc("MTP draft head: bf16 linears quantized to convrot8")
        model.eval()
        model.requires_grad_(False)
        if want_quant:
            from toolkit.util.quantize import get_qtype, quantize

            self.print_and_status_update(f"Quantizing {label} ({qtype})")
            # vision_bf16: the tower runs once per image, keep it in full precision
            quantize(model, weights=get_qtype(qtype), exclude=["model.visual*"] if self.vision_bf16 else None)
            model.aitk_is_quantized = True
            flush()
        self.model = model
        self.model.generator = Qwen38Generator(model, use_cuda_graph=self.cuda_graph, draft_vocab=self.mtp_draft_vocab)
        self.processor = AutoProcessor.from_pretrained(cfg_src)
        self.tokenizer = self.processor.tokenizer
        self.text_encoder = None
        self.vae = None
        self.pipeline = self
        self._build_template()
        flush()

    def _template_kwargs(self):
        return {"enable_thinking": self.enable_thinking}

    def _build_template(self):
        """Split the chat template once around the media span and the instruction so
        training sequences can be assembled from cached media spans without the processor."""
        mark = "<<AITK_INSTRUCTION>>"
        msgs = []
        if self.system_prompt is not None:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": [{"type": "image", "image": "x"}, {"type": "text", "text": mark}]})
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **self._template_kwargs())
        span = "<|vision_start|><|image_pad|><|vision_end|>"
        if span not in text or mark not in text:
            raise RuntimeError(f"Unexpected {self.model_label} chat template; cannot locate the media span")
        before, rest = text.split(span, 1)
        mid, after = rest.split(mark, 1)
        enc = lambda t: self.tokenizer(t, add_special_tokens=False).input_ids
        self._prefix_ids = enc(before)
        self._mid_ids = enc(mid)
        self._after_ids = enc(after)
        self._probe = {
            KIND_IMAGE: text.replace(mark, "x"),
            KIND_VIDEO: text.replace(span, "<|vision_start|><|video_pad|><|vision_end|>").replace(mark, "x"),
        }
        self._tail_ids = enc(mid + "x" + after)
        cfg = self.model.config
        self._placeholder = {KIND_IMAGE: cfg.image_token_id, KIND_VIDEO: cfg.video_token_id}
        self._im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._eos_ids = [self._im_end, self.tokenizer.convert_tokens_to_ids("<|endoftext|>")]

    def get_transformer_block_names(self) -> Optional[List[str]]:
        return ["model.language_model.layers"]

    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    def get_bucket_divisibility(self):
        return 32

    def save_model(self, output_path, meta, save_dtype):
        """Single safetensors file in the HF / ComfyUI key layout, fully dequantized
        (loads back through load_qwen38 and quantizes on load like the bf16 files)."""
        from safetensors.torch import save_file

        from toolkit.metadata import get_meta_for_safetensors

        from .src.qwen38_load import full_state_dict

        if not output_path.endswith(".safetensors"):
            output_path += ".safetensors"
        sd = full_state_dict(self.model, save_dtype)
        save_file(sd, output_path, metadata=get_meta_for_safetensors(meta, name=self.arch))
        del sd
        flush()

    # LoRA keys are model-relative (model.language_model.layers.N....), the HF layout
    def convert_lora_weights_before_save(self, state_dict):
        return {(k[len("transformer.") :] if k.startswith("transformer.") else k): v for k, v in state_dict.items()}

    def convert_lora_weights_before_load(self, state_dict):
        return {(k if k.startswith("transformer.") else "transformer." + k): v for k, v in state_dict.items()}

    # ------------------------------------------------------------------
    # media encoding (latent cache)
    # ------------------------------------------------------------------
    def _span(self, input_ids: torch.Tensor, types: torch.Tensor):
        """The processor-expanded media span (tokens between the template prefix and
        the instruction tail), with its token-type ids."""
        ids = input_ids[0]
        n = ids.shape[0]
        p, t = len(self._prefix_ids), len(self._tail_ids)
        if ids[:p].tolist() != self._prefix_ids or ids[n - t :].tolist() != self._tail_ids:
            raise RuntimeError("Processor output does not start/end with the template prefix/tail")
        return ids[p : n - t].to(torch.int32), types[0, p : n - t].to(torch.int32)

    def _pack(self, embeds, media_ids, media_types, kind, grid):
        dev = embeds.device
        return DTO(
            embeds[None].to(self.torch_dtype),
            media_ids=media_ids[None].to(dev),
            media_types=media_types[None].to(dev),
            kind=torch.tensor([kind], dtype=torch.int32, device=dev),
            grid_thw=torch.tensor([list(grid)], dtype=torch.int32, device=dev),
        )

    @torch.no_grad()
    def encode_images(self, image_list: torch.Tensor, device=None, dtype=None):
        """[1, 3, H, W] image in [-1, 1] | [1, F, 3, H, W] frames."""
        if image_list.shape[0] != 1:
            raise ValueError(f"{self.arch} encodes one item at a time (batch_size 1)")
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)
        x = image_list[0]
        if x.ndim == 2:
            raise ValueError(f"{self.arch} does not take audio")
        if x.ndim == 3:
            return self._encode_image_item(x)
        if x.ndim == 4:
            return self._encode_video_item(x)
        raise ValueError(f"Unexpected media tensor shape {tuple(image_list.shape)}")

    def encode_audio(self, audio_data_list):
        # the data loader offers a video's own audio track here; video is vision-only
        return torch.zeros(len(audio_data_list), 1)

    @staticmethod
    def _to_uint8(img: torch.Tensor) -> np.ndarray:
        return ((img.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    def _encode_image_item(self, img: torch.Tensor):
        from PIL import Image

        pil = Image.fromarray(self._to_uint8(img))
        inputs = self.processor(text=self._probe[KIND_IMAGE], images=[pil], return_tensors="pt", min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        grid = inputs["image_grid_thw"]
        feats = self.model.get_image_features(inputs["pixel_values"].to(self.device_torch), grid.to(self.device_torch))
        ids, types = self._span(inputs["input_ids"], inputs["mm_token_type_ids"])
        return self._pack(feats, ids, types, KIND_IMAGE, grid[0].tolist())

    def _encode_video_item(self, frames: torch.Tensor):
        video = np.stack([self._to_uint8(f) for f in frames])  # [F, H, W, 3]
        inputs = self.processor(
            text=self._probe[KIND_VIDEO], videos=[video], return_tensors="pt", fps=self.video_fps,
            min_pixels=self.min_pixels, max_pixels=self.max_pixels,
        )
        grid = inputs["video_grid_thw"]
        feats = self.model.get_image_features(inputs["pixel_values_videos"].to(self.device_torch), grid.to(self.device_torch))
        ids, types = self._span(inputs["input_ids"], inputs["mm_token_type_ids"])
        return self._pack(feats, ids, types, KIND_VIDEO, grid[0].tolist())

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def _sequence(self, media_ids: torch.Tensor, media_types: torch.Tensor, caption: str):
        """ids [L], token types [L] and the index where the caption (loss span) starts."""
        instr = self.tokenizer(self.instruction, add_special_tokens=False).input_ids
        target = self.tokenizer(caption, add_special_tokens=False).input_ids + [self._im_end]
        head = self._prefix_ids + media_ids.tolist() + self._mid_ids + instr + self._after_ids
        ids = torch.tensor(head + target, dtype=torch.long, device=self.device_torch)
        types = torch.zeros_like(ids)
        p = len(self._prefix_ids)
        types[p : p + media_ids.shape[0]] = media_types.to(types.dtype)
        return ids, types, len(head)

    def _lm_loss(self, ids, types, start: int, media: torch.Tensor, kind: int, grid):
        model = self.model
        embeds = build_sequence_embeds(model, ids, media, [self._placeholder[kind]])
        grid_t = torch.tensor([list(grid)], device=ids.device)
        position_ids, _ = model.get_rope_index(
            ids, types, image_grid_thw=grid_t if kind == KIND_IMAGE else None, video_grid_thw=grid_t if kind == KIND_VIDEO else None
        )
        hidden = model.forward_hidden(embeds, position_ids)[0, start - 1 : -1]
        targets = ids[start:]
        lm_head = model.lm_head

        def chunk_ce(h, t):
            return F.cross_entropy(lm_head(h).float(), t, reduction="sum")

        total = hidden.new_zeros((), dtype=torch.float32)
        for s0 in range(0, targets.shape[0], self.loss_chunk):
            h, t = hidden[s0 : s0 + self.loss_chunk], targets[s0 : s0 + self.loss_chunk]
            if torch.is_grad_enabled():
                total = total + torch.utils.checkpoint.checkpoint(chunk_ce, h, t, use_reentrant=False)
            else:
                total = total + chunk_ce(h, t)
        return total / targets.shape[0]

    def get_llm_loss(self, batch) -> torch.Tensor:
        """Next-token cross-entropy on the caption, from the cached media embeddings.
        Called by the trainer's train_llm_accumulation; logs ride in additional_loss_logs."""
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)
        lat = batch.latents
        if not isinstance(lat, DTO) or lat.get("media_ids") is None:
            if batch.tensor is None:
                raise ValueError(f"{self.arch} got a batch with neither media tensors nor cached embeddings")
            lat = self.encode_images(batch.tensor)
        if lat.shape[0] != 1:
            raise ValueError(f"{self.arch} trains with batch_size 1")
        captions = batch.get_caption_list()
        media = lat.tensor[0].to(self.device_torch, self.torch_dtype)
        kind = int(lat.get("kind")[0])
        ids, types, start = self._sequence(lat.get("media_ids")[0].long(), lat.get("media_types")[0].long(), captions[0])
        ce = self._lm_loss(ids, types, start, media, kind, lat.get("grid_thw")[0].tolist())
        if self.debug:
            print_acc(
                f"{self.arch}: seq {ids.shape[0]} target {ids.shape[0] - start} ce {ce.item():.4f} "
                f"peak {torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0:.1f} GB"
            )
        self.additional_loss_logs = {"loss/ce": ce.detach().float().item()}
        return ce

    # ------------------------------------------------------------------
    # sampling: ctrl_img is the media file, prompt is the instruction, output is text
    # ------------------------------------------------------------------
    def get_generation_pipeline(self):
        return self

    def _load_sample_media(self, path: str):
        kind = _media_kind(path)
        if kind == KIND_IMAGE:
            return kind, {"type": "image", "image": "x"}, {"images": [self._open_image(path)]}
        from transformers.video_utils import load_video

        frames = load_video(path, fps=self.video_fps)
        if isinstance(frames, tuple):
            frames = frames[0]
        return kind, {"type": "video", "video": "x"}, {"videos": [frames], "fps": self.video_fps}

    def _open_image(self, path: str):
        """The image, already at the size the processor would resize it to when it is
        larger: the processor's own resize of a many-megapixel image takes most of a
        second on one core. A JPEG is decoded at a reduced scale to begin with."""
        from PIL import Image
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        img = Image.open(path)
        ip = self.processor.image_processor
        try:
            height, width = smart_resize(
                img.height, img.width, factor=ip.patch_size * ip.merge_size, min_pixels=self.min_pixels, max_pixels=self.max_pixels
            )
        except (ValueError, AttributeError):
            return img.convert("RGB")
        if img.width * img.height <= 2 * width * height:
            return img.convert("RGB")
        img.draft("RGB", (width, height))
        return img.convert("RGB").resize((width, height), Image.BICUBIC)

    def prepare_caption_inputs(self, media_path: Optional[str], instruction: Optional[str] = None, use_system_prompt: bool = True) -> dict:
        """CPU half of caption(): media decode + processor. Safe in a worker thread."""
        instruction = instruction.strip() if instruction and instruction.strip() else self.instruction
        content = []
        media_kwargs = {}
        kind = None
        if media_path:
            kind, entry, media_kwargs = self._load_sample_media(media_path)
            content.append(entry)
        content.append({"type": "text", "text": instruction})
        system = self.system_prompt if use_system_prompt else None
        msgs = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **self._template_kwargs())
        inputs = self.processor(text=text, return_tensors="pt", min_pixels=self.min_pixels, max_pixels=self.max_pixels, **media_kwargs)
        return {"kind": kind, "inputs": inputs}

    @torch.no_grad()
    def generate_from_inputs(self, prepared: dict, max_new_tokens: Optional[int] = None, mtp_depth: Optional[int] = None) -> List[int]:
        """GPU half of caption(): vision tower, prefill and decode. Returns token ids."""
        model = self.model
        embeds, ids, position_ids, delta = self._prompt_inputs(prepared)
        t0 = time.perf_counter()
        out_ids = model.generator.generate(
            embeds, ids, position_ids, delta,
            max_new_tokens=self.max_new_tokens if max_new_tokens is None else max_new_tokens,
            eos_ids=self._eos_ids, mtp_depth=self.mtp_depth if mtp_depth is None else mtp_depth,
        )
        self.last_generation_stats = dict(model.generator.last_stats, seconds=time.perf_counter() - t0, prompt_tokens=int(ids.shape[1]))
        return out_ids

    def _prompt_inputs(self, prepared: dict):
        """Vision tower and embeddings of prepared inputs: inputs_embeds [1, T, H],
        input_ids [1, T], position_ids [3, 1, T] and the rope delta."""
        if self.model.device == torch.device("cpu"):
            self.model.to(self.device_torch)
        kind, inputs = prepared["kind"], prepared["inputs"]
        ids = inputs["input_ids"][0].to(self.device_torch)
        types = inputs["mm_token_type_ids"][0].to(self.device_torch)
        model = self.model
        media = None
        image_grid = video_grid = None
        if kind == KIND_IMAGE:
            image_grid = inputs["image_grid_thw"].to(self.device_torch)
            media = model.get_image_features(inputs["pixel_values"].to(self.device_torch), image_grid)
        elif kind == KIND_VIDEO:
            video_grid = inputs["video_grid_thw"].to(self.device_torch)
            media = model.get_image_features(inputs["pixel_values_videos"].to(self.device_torch), video_grid)
        embeds = build_sequence_embeds(model, ids, media, [self._placeholder[KIND_IMAGE], self._placeholder[KIND_VIDEO]])
        position_ids, delta = model.get_rope_index(ids, types, image_grid_thw=image_grid, video_grid_thw=video_grid)
        return embeds, ids[None], position_ids, delta

    @torch.no_grad()
    def generate_stream(self, prepared_iter, batch_size: int, max_new_tokens: Optional[int] = None, mtp_depth: Optional[int] = None):
        """generate_from_inputs for many prepared inputs, batch_size of them decoding
        together (src/qwen38_batch.py). prepared_iter is read as rows come free. Yields
        (prepared, token ids) as each one ends, in no fixed order; an input whose vision
        pass fails is yielded with its exception instead."""
        from .src.qwen38_batch import Qwen38BatchGenerator

        gen = getattr(self, "_batch_generator", None)
        if gen is None or gen.batch != batch_size:
            gen = self._batch_generator = Qwen38BatchGenerator(self.model, batch_size, use_cuda_graph=self.cuda_graph, draft_vocab=self.mtp_draft_vocab)
        failed = []

        def feed():
            for prepared in prepared_iter:
                try:
                    yield (prepared, *self._prompt_inputs(prepared))
                except Exception as e:
                    failed.append((prepared, e))

        stream = gen.generate_stream(
            feed(), max_new_tokens=self.max_new_tokens if max_new_tokens is None else max_new_tokens,
            eos_ids=self._eos_ids, mtp_depth=self.mtp_depth if mtp_depth is None else mtp_depth,
        )
        for result in stream:
            while failed:
                yield failed.pop(0)
            yield result
        while failed:
            yield failed.pop(0)

    def decode_text(self, out_ids: List[int]) -> str:
        text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        # thinking mode: keep only the answer after the think block
        if "</think>" in text:
            text = text.split("</think>")[-1]
        return text.strip()

    @torch.no_grad()
    def caption(self, media_path: Optional[str], instruction: Optional[str] = None, max_new_tokens: Optional[int] = None, mtp_depth: Optional[int] = None) -> str:
        """Generate text for one media file (or none). Also the sample path."""
        return self.decode_text(self.generate_from_inputs(self.prepare_caption_inputs(media_path, instruction), max_new_tokens, mtp_depth))

    def generate_single_image(self, pipeline, gen_config: GenerateImageConfig, conditional_embeds, unconditional_embeds, generator, extra):
        # a str return is saved as <sample>.txt by GenerateImageConfig.save_image
        return self.caption(gen_config.ctrl_img, gen_config.prompt)
