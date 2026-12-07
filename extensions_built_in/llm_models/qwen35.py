"""Qwen3.5 (dense 0.8B / 2B / 4B / 9B) as a trainable text-generation model (arch ``qwen35``).

Same architecture as Qwen3.8 (hybrid Gated DeltaNet + gated attention text stack,
Qwen3.5 vision tower, MTP draft head), so this is the qwen38 arch with other weights:
same training path, LoRA keys, sampling, CUDA-graph decode and MTP speculative
decoding (see qwen38.py for the model_kwargs).

Weights: the ComfyUI files in Comfy-Org/Qwen3.5/text_encoders
  qwen3.5_9b_int8_convrot   int8 convrot layers kept as-is (default)
  qwen3.5_9b_w4a8_gptq      W4A8 codebook layers kept as-is
  qwen3.5_{2b,4b,9b}_bf16   bf16; quantized on load when quantize is set
or an HF repo / dir (Qwen/Qwen3.5-9B, ...). Config and processor come from the
Qwen/Qwen3.5-* repo whose text stack matches the checkpoint's tensor shapes
(model.extras_name_or_path overrides). 0.8B-4B tie lm_head to the embedding table.
"""

import json
import os
import struct
from typing import Optional

from .qwen38 import Qwen38LLM

DEFAULT_CHECKPOINT = "Comfy-Org/Qwen3.5/text_encoders/qwen3.5_9b_int8_convrot.safetensors"

# (hidden_size, num_hidden_layers) of the text stack -> config / processor repo
SIZE_REPOS = {
    (1024, 24): "Qwen/Qwen3.5-0.8B",
    (2048, 24): "Qwen/Qwen3.5-2B",
    (2560, 32): "Qwen/Qwen3.5-4B",
    (4096, 32): "Qwen/Qwen3.5-9B",
}
EMBED_KEY = "model.language_model.embed_tokens.weight"
LAYER_PREFIX = "model.language_model.layers."


def _text_stack_shape(path: str):
    """(hidden_size, num_hidden_layers) from a single file's safetensors header."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    if EMBED_KEY not in header:
        raise ValueError(f"{os.path.basename(path)} has no {EMBED_KEY}; not a Qwen3.5 checkpoint")
    hidden = int(header[EMBED_KEY]["shape"][1])
    layers = 1 + max(int(k[len(LAYER_PREFIX) :].split(".")[0]) for k in header if k.startswith(LAYER_PREFIX))
    return hidden, layers


class Qwen35LLM(Qwen38LLM):
    arch = "qwen35"
    model_label = "Qwen3.5"
    default_checkpoint = DEFAULT_CHECKPOINT
    base_repo = SIZE_REPOS[(4096, 32)]

    def _config_source(self, ckpt: Optional[str] = None) -> str:
        extras = self.model_config.extras_name_or_path
        if extras and extras != self.model_config.name_or_path and not extras.endswith(".safetensors"):
            return extras
        if ckpt is None:
            return self.base_repo
        shape = _text_stack_shape(ckpt)
        if shape not in SIZE_REPOS:
            raise ValueError(
                f"No Qwen3.5 config for a text stack of hidden size {shape[0]} and {shape[1]} layers "
                f"({os.path.basename(ckpt)}); set model.extras_name_or_path to the matching HF repo"
            )
        return SIZE_REPOS[shape]
