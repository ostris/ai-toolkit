"""Muse Glimmer 1.5 30B as a trainable text-generation model (arch ``muse_glimmer``).

Image or video in (plus a .txt caption), text out. The training path is the Qwen3.8 arch's:
the frozen vision tower's embeddings are the cached "latent", the loss is next-token
cross-entropy on the caption, the LoRA goes on the text stack (see qwen38.py). The model is
src/muse_glimmer_model.py: gated attention with a 2048 token sliding window on three of
every four layers, static caches, CUDA-graph decode and DFlash2 speculative decoding.

Weights: one ComfyUI-layout file with everything in it (W4A8 text stack and drafter, int8
embeddings / lm_head / vision tower, tokenizer), made by
scripts/convert_muse_glimmer_to_w4a8.py; or the HF repo / folder with the bf16 shards,
quantized to qtype while it is read (no drafter in there, so plain decoding).

Samples: ``ctrl_img`` is the media file, the sample prompt is the instruction; the
generated text is written as a .txt.

model_kwargs:
  instruction            user-turn text used for every training item (default below)
  system_prompt          optional system message
  enable_thinking        let the model reason before it answers (default false)
  max_pixels             image and video frame budget for the vision tower
  video_fps              fps the dataset extracted video frames at (dataset fps); the model
                         sees 2 of them per second
  max_new_tokens         sample generation budget (default 512)
  mtp_depth              tokens the DFlash drafter proposes per step (default 7, at most 15,
                         0 = off); output is unchanged
  cuda_graph             CUDA-graph the decode step (default true)
  vision_bf16            run the vision tower with bf16 activations on its dequantized int8
                         weights (default true)
  loss_chunk             positions per lm_head chunk in the CE (default 512)
"""

import os
import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from toolkit.basic import flush
from toolkit.config_modules import ModelConfig
from toolkit.models.v2.resolver import resolve_component_file
from toolkit.print import print_acc

from .qwen38 import DEFAULT_INSTRUCTION, KIND_IMAGE, KIND_VIDEO, Qwen38LLM, _media_kind
from .src import muse_glimmer_media as media
from .src.muse_glimmer_model import MuseGlimmerGenerator

DEFAULT_CHECKPOINT = "ai-toolkit/Muse-Glimmer-1.5-30B/text_encoders/muse_glimmer_1.5_30b_w4a8.safetensors"
DEFAULT_DRAFT_DEPTH = 7
# logits = softcap * tanh(lm_head(h) * multiplier / softcap)
OUTPUT_MULTIPLIER = 0.19611613513818404
LOGIT_SOFTCAP = 20.0

__all__ = ["MuseGlimmerLLM", "DEFAULT_INSTRUCTION"]


class MuseGlimmerLLM(Qwen38LLM):
    arch = "muse_glimmer"
    model_label = "Muse Glimmer 1.5"
    default_checkpoint = DEFAULT_CHECKPOINT

    def __init__(self, device, model_config: ModelConfig, dtype="bf16", custom_pipeline=None, noise_scheduler=None, **kwargs):
        super().__init__(device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs)
        self.target_lora_modules = ["MuseGlimmerTextModel"]
        self.mtp_depth = int(self.model_config.model_kwargs.get("mtp_depth", DEFAULT_DRAFT_DEPTH))

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def load_model(self):
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast

        from .src.muse_glimmer_load import dequantize_linears, load_muse_glimmer

        dtype = self.torch_dtype
        mc = self.model_config
        if mc.layer_offloading and mc.layer_offloading_transformer_percent > 0:
            raise NotImplementedError(f"Layer offloading is not implemented for {self.arch}")
        source = mc.name_or_path or self.default_checkpoint
        if source.endswith(".safetensors"):
            source = resolve_component_file(source, folder="text_encoders", component=self.model_label)
        self.print_and_status_update(f"Loading {self.model_label} from {os.path.basename(source.rstrip('/'))}")
        qtype = mc.qtype if mc.quantize else None
        model, prequantized, tokenizer_json, self._side_tensors = load_muse_glimmer(
            source, dtype, self.device_torch, qtype=qtype, quantize_vision=not self.vision_bf16,
            status_fn=self.print_and_status_update,
        )
        if prequantized:
            if qtype not in (None, "convrotw4a8", "convrot8"):
                print_acc(f"Checkpoint is pre-quantized (W4A8 / int8 convrot); keeping it instead of {qtype}")
            if self.vision_bf16:
                n = dequantize_linears(model.model.vision_tower, dtype)
                print_acc(f"Vision tower: {n} int8 linears dequantized to {dtype} (model_kwargs.vision_bf16)")
        model.aitk_is_quantized = prequantized or qtype is not None
        self.model = model
        model.generator = MuseGlimmerGenerator(model, use_cuda_graph=self.cuda_graph)
        if model.dflash is None and self.mtp_depth > 0:
            print_acc("No DFlash drafter in the checkpoint: decoding one token at a time")
        self._tokenizer_json = tokenizer_json
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer.from_str(tokenizer_json), bos_token="<|begin_of_text|>",
            eos_token="<|end_of_text|>", pad_token="<|finetune_right_pad|>", clean_up_tokenization_spaces=False,
        )
        self.processor = None
        self.text_encoder = None
        self.vae = None
        self.pipeline = self
        self._build_template()
        flush()

    def _ids(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def _build_template(self):
        before, after = media.prompt_parts(self.system_prompt, self.enable_thinking)
        self._prefix_ids, self._mid_ids, self._after_ids = self._ids(before), [], self._ids(after)
        token = self.tokenizer.convert_tokens_to_ids
        self._placeholder = {KIND_IMAGE: token("<|patch|>"), KIND_VIDEO: token("<|video|>")}
        self._im_end = token("<|eot|>")
        self._eos_ids = [self._im_end, token("<|end_of_text|>")]

    def get_bucket_divisibility(self):
        return media.PATCH * media.MERGE

    def save_model(self, output_path, meta, save_dtype):
        """One safetensors file in the ComfyUI key layout, fully dequantized (loads back
        through load_muse_glimmer and quantizes on load like the bf16 shards)."""
        from safetensors.torch import save_file

        from toolkit.metadata import get_meta_for_safetensors

        from .src.muse_glimmer_load import TOKENIZER_KEY, json_tensor
        from .src.qwen38_load import full_state_dict

        if not output_path.endswith(".safetensors"):
            output_path += ".safetensors"
        sd = full_state_dict(self.model, save_dtype)
        sd["model.lm_head.weight"] = sd.pop("lm_head.weight")
        sd.update({k: v.cpu() for k, v in self._side_tensors.items()})
        sd.setdefault(TOKENIZER_KEY, json_tensor(self._tokenizer_json))
        save_file(sd, output_path, metadata=get_meta_for_safetensors(meta, name=self.arch))
        del sd
        flush()

    # ------------------------------------------------------------------
    # media encoding (latent cache)
    # ------------------------------------------------------------------
    @property
    def _max_tokens(self) -> int:
        return max(1, self.max_pixels // (media.PATCH * media.MERGE) ** 2)

    @property
    def _video_pool(self) -> int:
        return self.model.model.vision_tower.config.video_pool

    def _video_inputs(self, frames: np.ndarray, times):
        pool = self._video_pool
        patches, grid, stamps = media.video_patches(frames, times, self._max_tokens // pool**2, pool)
        return patches, grid, media.video_span(grid, stamps, pool)

    def _encode(self, patches, grid, span: str, kind: int):
        feats = self.model.get_media_features(patches.to(self.device_torch), grid, video=kind == KIND_VIDEO)
        ids = torch.tensor(self._ids(span), dtype=torch.int32)
        return self._pack(feats, ids, torch.zeros_like(ids), kind, grid)

    def _encode_image_item(self, img: torch.Tensor):
        from PIL import Image

        patches, grid = media.image_patches(Image.fromarray(self._to_uint8(img)), self._max_tokens)
        return self._encode(patches, grid, media.image_span(grid), KIND_IMAGE)

    def _encode_video_item(self, frames: torch.Tensor):
        keep = media.sample_frames(frames.shape[0], self.video_fps, media.MODEL_FPS)
        video = np.stack([self._to_uint8(frames[i]) for i in keep])
        patches, grid, span = self._video_inputs(video, [i / self.video_fps for i in keep])
        return self._encode(patches, grid, span, KIND_VIDEO)

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def _sequence(self, media_ids: torch.Tensor, media_types: torch.Tensor, caption: str):
        ids, types, start = super()._sequence(media_ids, media_types, media.escape(caption))
        return ids, types, start

    def _lm_loss(self, ids, types, start: int, media_embeds: torch.Tensor, kind: int, grid):
        model = self.model
        embeds = model.sequence_embeds(ids, media_embeds, self._placeholder[kind])
        hidden = model.forward_hidden(embeds)[0][0, start - 1 : -1]
        targets = ids[start:]

        def chunk_ce(h, t):
            logits = model.raw_logits(h) * (OUTPUT_MULTIPLIER / LOGIT_SOFTCAP)
            return F.cross_entropy(torch.tanh(logits) * LOGIT_SOFTCAP, t, reduction="sum")

        total = hidden.new_zeros((), dtype=torch.float32)
        for h, t in zip(hidden.split(self.loss_chunk), targets.split(self.loss_chunk)):
            if torch.is_grad_enabled():
                total = total + torch.utils.checkpoint.checkpoint(chunk_ce, h, t, use_reentrant=False)
            else:
                total = total + chunk_ce(h, t)
        return total / targets.shape[0]

    # ------------------------------------------------------------------
    # sampling / captioning
    # ------------------------------------------------------------------
    def _load_video_file(self, path: str):
        """(frames, times). A dataset fps (24 and the like) is not what a file should be
        read at, so only a low video_fps counts here."""
        from transformers.video_utils import load_video

        fps = self.video_fps if self.video_fps < 8 else media.MODEL_FPS
        picked = []

        def pick(metadata, **kwargs):
            source_fps = metadata.fps or 24
            picked[:] = [i / source_fps for i in media.sample_frames(metadata.total_num_frames, source_fps, fps)]
            return np.array(media.sample_frames(metadata.total_num_frames, source_fps, fps))

        frames = load_video(path, sample_indices_fn=pick)[0]
        # the container's frame count can be a little higher than what decodes
        return np.asarray(frames), picked[: len(frames)]

    def prepare_caption_inputs(self, media_path: Optional[str], instruction: Optional[str] = None, use_system_prompt: bool = True) -> dict:
        """CPU half of caption(): media decode, patches, tokens. Safe in a worker thread."""
        instruction = instruction.strip() if instruction and instruction.strip() else self.instruction
        kind = patches = grid = None
        span = ""
        if media_path:
            kind = _media_kind(media_path)
            if kind == KIND_IMAGE:
                patches, grid = media.image_patches(media.open_image(media_path, self._max_tokens), self._max_tokens)
                span = media.image_span(grid)
            else:
                patches, grid, span = self._video_inputs(*self._load_video_file(media_path))
        before, after = media.prompt_parts(self.system_prompt if use_system_prompt else None, self.enable_thinking)
        # tokenized in the same pieces as a training sequence
        ids = self._ids(before) + self._ids(span) + self._ids(media.escape(instruction)) + self._ids(after)
        return {"kind": kind, "inputs": {"ids": torch.tensor(ids), "patches": patches, "grid": grid}}

    @torch.no_grad()
    def generate_from_inputs(self, prepared: dict, max_new_tokens: Optional[int] = None, mtp_depth: Optional[int] = None) -> List[int]:
        """GPU half of caption(): vision tower, prefill and decode. Returns token ids."""
        model = self.model
        if model.device == torch.device("cpu"):
            model.to(self.device_torch)
        kind, inputs = prepared["kind"], prepared["inputs"]
        ids = inputs["ids"].to(self.device_torch)
        feats = None
        if kind is not None:
            feats = model.get_media_features(inputs["patches"].to(self.device_torch), inputs["grid"], video=kind == KIND_VIDEO)
        embeds = model.sequence_embeds(ids, feats, self._placeholder.get(kind))
        t0 = time.perf_counter()
        out_ids = model.generator.generate(
            embeds, self.max_new_tokens if max_new_tokens is None else max_new_tokens, self._eos_ids,
            draft_depth=self.mtp_depth if mtp_depth is None else mtp_depth,
        )
        self.last_generation_stats = dict(model.generator.last_stats, seconds=time.perf_counter() - t0, prompt_tokens=int(ids.shape[0]))
        return out_ids

    def generate_stream(self, *args, **kwargs):
        raise NotImplementedError(f"Batched decoding is not implemented for {self.arch}")

    def decode_text(self, out_ids: List[int]) -> str:
        return media.answer_text(self.tokenizer.decode(out_ids, skip_special_tokens=False))
