"""Where Ideogram 4.6 weights come from.

Two packagings of the same weights: the diffusers repo
(ideogram-ai/Ideogram-4.6-dev, bf16, HF cache) and the ComfyUI files
(ideogram-ai/Ideogram-4.6-dev-Comfy, int8 convrot or bf16, under MODELS_PATH).
Either repo id as name_or_path picks, per component:

1. the local int8 convrot file, only when convrot8 is the requested
   quantization (it then loads as it is);
2. the local bf16 comfy file;
3. the diffusers repo already in the HF cache (stock Qwen3-VL for the text
   encoder);
4. nothing local: a download from the repo that was named. The Comfy repo
   gives the int8 convrot file for convrot8 and the bf16 file otherwise.

The int8 convrot file is never dequantized to serve another request.

``org/repo/path/file.safetensors`` or a local file loads that file. Any other
name_or_path (a fine-tune repo, a local diffusers folder) loads as named.

The text encoder is stock Qwen3-VL-8B-Instruct, so config + tokenizer come
from the Qwen repo. The VAE is the shared FLUX.2 file.
"""

import json
import os
from typing import Callable, Optional, Tuple

from toolkit.models.v2.resolver import resolve_comfy_candidates
from toolkit.models.v2.text_encoders.qwen3_vl import Qwen3VLModelEncoder

DIFFUSERS_REPO = "ideogram-ai/Ideogram-4.6-dev"
COMFY_REPO = "ideogram-ai/Ideogram-4.6-dev-Comfy"
QWEN3_VL_8B_REPO = "Qwen/Qwen3-VL-8B-Instruct"

# the quantization the int8 convrot files hold
CONVROT_QTYPE = "convrot8"

# (int8 convrot, bf16)
COMFY_TRANSFORMER_FILES = (
    "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
    "diffusion_models/ideogram_4.6_bf16.safetensors",
)
COMFY_TEXT_ENCODER_FILES = (
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "text_encoders/qwen3vl_8b_bf16.safetensors",
)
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


def _is_file_ref(name_or_path: str) -> bool:
    return name_or_path.endswith(".safetensors")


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


def _local_comfy_file(repo_rel: str) -> Optional[str]:
    return resolve_comfy_candidates([repo_rel], repo_id=COMFY_REPO, local_only=True)


def _hub_cached(repo_id: str, subfolder: str, basename: str) -> bool:
    """Whether a diffusers-layout component (single file or every shard) is
    already in the HF cache."""
    from huggingface_hub import try_to_load_from_cache

    def cached(rel: str) -> Optional[str]:
        found = try_to_load_from_cache(repo_id, rel)
        return found if isinstance(found, str) else None

    prefix = f"{subfolder}/" if subfolder else ""
    index = cached(f"{prefix}{basename}.safetensors.index.json")
    if index is None:
        return cached(f"{prefix}{basename}.safetensors") is not None
    with open(index) as f:
        shards = set(json.load(f)["weight_map"].values())
    return all(cached(f"{prefix}{shard}") is not None for shard in shards)


def _pick_comfy_file(
    files: Tuple[str, str],
    convrot8: bool,
    hub_cached: bool,
    download: bool,
    hf_token: Optional[str],
    status_fn: Optional[Callable[[str], None]],
) -> Optional[str]:
    """The comfy file to load, or None for the diffusers-layout source."""
    convrot_file, bf16_file = files
    if convrot8:
        found = _local_comfy_file(convrot_file)
        if found is not None:
            return found
    found = _local_comfy_file(bf16_file)
    if found is not None:
        return found
    if hub_cached or not download:
        return None
    return resolve_comfy_candidates(
        [convrot_file if convrot8 else bf16_file],
        repo_id=COMFY_REPO,
        hf_token=hf_token,
        status_fn=status_fn,
    )


def transformer_source(
    name_or_path: str,
    convrot8: bool = False,
    hf_token: Optional[str] = None,
    status_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """(comfy file, diffusers checkpoint): one of them is set."""
    if _is_file_ref(name_or_path):
        return resolve_hub_file(name_or_path, hf_token=hf_token, status_fn=status_fn), None
    if name_or_path not in (DIFFUSERS_REPO, COMFY_REPO):
        return None, name_or_path
    path = _pick_comfy_file(
        COMFY_TRANSFORMER_FILES,
        convrot8,
        hub_cached=_hub_cached(DIFFUSERS_REPO, "transformer", "diffusion_pytorch_model"),
        download=name_or_path == COMFY_REPO,
        hf_token=hf_token,
        status_fn=status_fn,
    )
    return path, (DIFFUSERS_REPO if path is None else None)


def text_encoder_source(
    name_or_path: str,
    convrot8: bool = False,
    hf_token: Optional[str] = None,
    status_fn: Optional[Callable[[str], None]] = None,
) -> Optional[str]:
    """The comfy file to load, or None for the stock Qwen3-VL repo. Every
    checkpoint uses the same text encoder, so local files serve all of them."""
    return _pick_comfy_file(
        COMFY_TEXT_ENCODER_FILES,
        convrot8,
        hub_cached=_hub_cached(QWEN3_VL_8B_REPO, "", "model"),
        download=name_or_path == COMFY_REPO or _is_file_ref(name_or_path),
        hf_token=hf_token,
        status_fn=status_fn,
    )


def vae_source(
    name_or_path: str,
    hf_token: Optional[str] = None,
    status_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """(comfy file, diffusers checkpoint): one of them is set."""
    if not _is_file_ref(name_or_path) and name_or_path not in (DIFFUSERS_REPO, COMFY_REPO):
        return None, name_or_path
    found = _local_comfy_file(COMFY_VAE_FILE)
    if found is not None:
        return found, None
    if name_or_path == DIFFUSERS_REPO or _hub_cached(
        DIFFUSERS_REPO, "vae", "diffusion_pytorch_model"
    ):
        return None, DIFFUSERS_REPO
    path = resolve_comfy_candidates(
        [COMFY_VAE_FILE], repo_id=COMFY_REPO, hf_token=hf_token, status_fn=status_fn
    )
    return path, None
