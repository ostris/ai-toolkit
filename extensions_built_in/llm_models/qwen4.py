"""Qwen4-35B-A3B as a trainable text-generation model (arch ``qwen4``).

Same contract as ``qwen38`` (image / video + caption in, text out, LoRA on the text
stack, ``is_llm`` training through ``get_llm_loss``, ctrl_img samples), on the Qwen4
MoE stack of src/qwen4_model.py.

Weights: our ComfyUI-layout single file (W4A8 codebook linears and expert banks, int8
embeddings and n-gram table, bf16 output projections, stream mixers and vision tower),
pulled from the hub into MODELS_PATH/text_encoders like the Qwen3.8 one. It is built offline, never on
the fly: scripts/convert_qwen4_to_w4a8.py, then scripts/calibrate_qwen4_w4a8.py. A HF
repo / folder of float weights as name_or_path loads as bf16 (~70 GB on the GPU, the
41 GB n-gram table stays on the CPU).

LoRA targets: every nn.Linear of the text stack (DeltaNet / attention projections,
shared expert, hyper-connection mixers, n-gram key / value). The routed expert banks,
router and gates are not LoRA targets.

model_kwargs: those of qwen38 (mtp_depth defaults to 2 here), plus
  reasoning_effort       chat-template reasoning level when thinking is on (xhigh | high | low)
  ngram_device           device of the n-gram table (default "cpu": ~22 GB of VRAM instead
                         of ~41 GB, rows are looked up on the host between decode graphs;
                         "gpu" keeps it on the model device)
"""

import json
import os
from typing import Optional

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from toolkit.basic import flush
from toolkit.config_modules import ModelConfig
from toolkit.models.v2.resolver import resolve_component_file
from toolkit.print import print_acc

from .qwen38 import KIND_IMAGE, KIND_VIDEO, Qwen38LLM
from .src.qwen4_model import Qwen4Generator, build_sequence_embeds

BASE_REPO = "Qwen/Qwen4-35B-A3B"
DEFAULT_CHECKPOINT = "ai-toolkit/Qwen4-35B-A3B/text_encoders/qwen4_35b_a3b_w4a8.safetensors"
PROCESSOR_FILES = ["tokenizer-compat/*", "preprocessor_config.json", "video_preprocessor_config.json"]
_PROCESSOR_META_KEYS = ("processor_class", "auto_map", "image_processor_type", "video_processor_type")


def build_processor(source: str):
    """Qwen3-VL processor on the repo's compat tokenizer + chat template (same rendered
    prompt as the repo's tiktoken remote-code tokenizer, without tiktoken or remote
    code). source: a local folder or hub repo holding the Qwen4 processor files."""
    from transformers import AutoTokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    if not os.path.isdir(source):
        import huggingface_hub

        source = huggingface_hub.snapshot_download(source, allow_patterns=PROCESSOR_FILES)
    compat = os.path.join(source, "tokenizer-compat")

    def cfg(name):
        with open(os.path.join(source, name), "r") as f:
            return {k: v for k, v in json.load(f).items() if k not in _PROCESSOR_META_KEYS}

    with open(os.path.join(compat, "chat_template.jinja"), "r", encoding="utf-8") as f:
        template = f.read()
    return Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(**cfg("preprocessor_config.json")),
        tokenizer=AutoTokenizer.from_pretrained(compat),
        video_processor=Qwen3VLVideoProcessor(**cfg("video_preprocessor_config.json")),
        chat_template=template,
    )


class Qwen4LLM(Qwen38LLM):
    arch = "qwen4"

    def __init__(self, device, model_config: ModelConfig, dtype="bf16", custom_pipeline=None, noise_scheduler=None, **kwargs):
        super().__init__(device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs)
        self.target_lora_modules = ["Qwen4TextModel"]
        kw = self.model_config.model_kwargs
        self.reasoning_effort: Optional[str] = kw.get("reasoning_effort", None)
        # depth 2 measures fastest here (depth 3 drafts are accepted too rarely to pay)
        self.mtp_depth = int(kw.get("mtp_depth", 2))
        # the n-gram table (20 GB of the file) stays in system RAM unless asked onto the gpu
        ngram_device = kw.get("ngram_device", None) or "cpu"
        self.ngram_device = None if ngram_device in ("gpu", "model") else ngram_device

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------
    def _processor_source(self) -> str:
        extras = self.model_config.extras_name_or_path
        name = self.model_config.name_or_path
        if extras and extras != name and not extras.endswith(".safetensors"):
            return extras
        if name and os.path.isdir(os.path.join(name, "tokenizer-compat")):
            return name
        return BASE_REPO

    def load_model(self):
        dtype = self.torch_dtype
        device = self.device_torch
        name_or_path = self.model_config.name_or_path or DEFAULT_CHECKPOINT
        if self.model_config.layer_offloading and self.model_config.layer_offloading_transformer_percent > 0:
            raise NotImplementedError("Layer offloading is not implemented for qwen4")

        from .src.qwen4_load import load_qwen4

        if name_or_path.endswith(".safetensors"):
            source = resolve_component_file(
                name_or_path, folder="text_encoders", component="qwen4", status_fn=self.print_and_status_update
            )
        else:
            if self.model_config.quantize:
                print_acc(
                    "qwen4 does not quantize on the fly: loading the float weights as bf16. Build a W4A8 file "
                    "with scripts/convert_qwen4_to_w4a8.py and point name_or_path at it."
                )
            source = name_or_path
        self.print_and_status_update(f"Loading Qwen4 from {os.path.basename(os.path.normpath(source))}")
        model, config, prequantized = load_qwen4(
            source, dtype, device, status_fn=self.print_and_status_update, ngram_device=self.ngram_device
        )
        if prequantized:
            model.aitk_is_quantized = True
        model.eval()
        model.requires_grad_(False)
        self.model = model
        self.model.generator = Qwen4Generator(model, use_cuda_graph=self.cuda_graph)
        self.processor = build_processor(self._processor_source())
        self.tokenizer = self.processor.tokenizer
        self.text_encoder = None
        self.vae = None
        self.pipeline = self
        self._build_template()
        self._eos_ids = sorted(set(self._eos_ids) | set(config.eos_token_ids))
        flush()

    def _template_kwargs(self):
        kw = {"enable_thinking": self.enable_thinking}
        if self.enable_thinking and self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        return kw

    def save_model(self, output_path, meta, save_dtype):
        raise NotImplementedError("qwen4: only LoRA training is supported (no full-model save)")

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def _lm_loss(self, ids, types, start: int, media: torch.Tensor, kind: int, grid):
        model = self.model
        embeds = build_sequence_embeds(model, ids, media, [self._placeholder[kind]])
        grid_t = torch.tensor([list(grid)], device=ids.device)
        position_ids, _ = model.get_rope_index(
            ids, types, image_grid_thw=grid_t if kind == KIND_IMAGE else None, video_grid_thw=grid_t if kind == KIND_VIDEO else None
        )
        # the n-gram embedding hashes the token ids (media placeholders included)
        hidden = model.forward_hidden(embeds, position_ids, ids[None])[0, start - 1 : -1]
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
