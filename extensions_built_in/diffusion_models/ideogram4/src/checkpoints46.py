"""Ideogram 4.6 weights in the ComfyUI layout.

Files live under MODELS_PATH named like the ideogram-ai/Ideogram-4.6-dev-Comfy
repack and are downloaded there only when missing.

- ``ideogram-ai/Ideogram-4.6-dev-Comfy``: the DiT, int8 convrot or bf16,
  whichever is local (ranked for the requested qtype), else the best-ranked
  one is downloaded.
- ``org/repo/path/file.safetensors`` or a local file: that file.

Any other name_or_path (the diffusers repo, a local diffusers folder) is not
handled here and loads exactly as named.

The text encoder is stock Qwen3-VL-8B-Instruct, so config + tokenizer come
from the Qwen repo. The VAE is the shared FLUX.2 file.
"""

import os
from typing import Callable, Optional

from toolkit.models.v2.resolver import comfy_precision_rank, resolve_comfy_candidates
from toolkit.models.v2.text_encoders.qwen3_vl import Qwen3VLModelEncoder

COMFY_REPO = "ideogram-ai/Ideogram-4.6-dev-Comfy"
QWEN3_VL_8B_REPO = "Qwen/Qwen3-VL-8B-Instruct"

COMFY_TRANSFORMER_FILES = [
    "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
    "diffusion_models/ideogram_4.6_bf16.safetensors",
]
COMFY_TEXT_ENCODER_FILES = [
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "text_encoders/qwen3vl_8b_bf16.safetensors",
]
COMFY_VAE_FILE = "vae/flux2-vae.safetensors"

# comfy prefix -> Qwen3VLModel prefix
_TE_PREFIXES = (
    ("model.layers.", "language_model.layers."),
    ("model.embed_tokens.", "language_model.embed_tokens."),
    ("model.norm.", "language_model.norm."),
    ("model.visual.", "visual."),
)


class Ideogram46TextEncoder(Qwen3VLModelEncoder):
    """Qwen3-VL-8B from the Comfy single file, int8 convrot or bf16."""

    aitk_config_repo = QWEN3_VL_8B_REPO
    aitk_tokenizer_repo = QWEN3_VL_8B_REPO
    aitk_tokenizer_subfolder = ""

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        converted = {}
        for key, value in state_dict.items():
            if key.startswith("lm_head."):
                continue  # the base model has no head
            for comfy_prefix, hf_prefix in _TE_PREFIXES:
                if key.startswith(comfy_prefix):
                    key = hf_prefix + key[len(comfy_prefix) :]
                    break
            converted[key] = value
        return converted

    @classmethod
    def convert_state_dict_on_save(cls, state_dict):
        converted = {}
        for key, value in state_dict.items():
            for comfy_prefix, hf_prefix in _TE_PREFIXES:
                if key.startswith(hf_prefix):
                    key = comfy_prefix + key[len(hf_prefix) :]
                    break
            converted[key] = value
        return converted


def is_comfy_source(name_or_path: str) -> bool:
    return name_or_path == COMFY_REPO or name_or_path.endswith(".safetensors")


def resolve_hub_file(
    ref: str,
    hf_token: Optional[str] = None,
    status_fn: Optional[Callable[[str], None]] = None,
) -> str:
    """A local path, or 'org/repo/rel/file.safetensors' found at / downloaded
    to its comfy spot under MODELS_PATH."""
    if os.path.isfile(ref):
        return ref
    parts = ref.split("/")
    if len(parts) < 3:
        raise FileNotFoundError(
            f"{ref} is not a local file or an 'org/repo/path/file.safetensors' reference"
        )
    return resolve_comfy_candidates(
        ["/".join(parts[2:])],
        repo_id="/".join(parts[:2]),
        hf_token=hf_token,
        status_fn=status_fn,
    )


def _best_comfy_file(candidates, qtype, hf_token, status_fn) -> str:
    found = resolve_comfy_candidates(
        candidates, repo_id=COMFY_REPO, local_only=True, qtype=qtype
    )
    if found is not None:
        return found
    best = min(candidates, key=lambda c: comfy_precision_rank(c, qtype=qtype))
    return resolve_comfy_candidates(
        [best], repo_id=COMFY_REPO, hf_token=hf_token, status_fn=status_fn
    )


def comfy_transformer_file(
    name_or_path: str,
    qtype: Optional[str] = None,
    hf_token: Optional[str] = None,
    status_fn: Optional[Callable[[str], None]] = None,
) -> str:
    if name_or_path.endswith(".safetensors"):
        return resolve_hub_file(name_or_path, hf_token=hf_token, status_fn=status_fn)
    return _best_comfy_file(COMFY_TRANSFORMER_FILES, qtype, hf_token, status_fn)


def comfy_text_encoder_file(
    qtype: Optional[str] = None,
    hf_token: Optional[str] = None,
    status_fn: Optional[Callable[[str], None]] = None,
) -> str:
    return _best_comfy_file(COMFY_TEXT_ENCODER_FILES, qtype, hf_token, status_fn)


def comfy_vae_file(
    hf_token: Optional[str] = None,
    status_fn: Optional[Callable[[str], None]] = None,
) -> str:
    return resolve_comfy_candidates(
        [COMFY_VAE_FILE], repo_id=COMFY_REPO, hf_token=hf_token, status_fn=status_fn
    )
