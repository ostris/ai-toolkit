"""Where SenseNova weights come from, and the one-file split.

- ``Comfy-Org/SenseNova-U1`` (the UI default): ``checkpoints/`` int8 convrot
  or bf16 under MODELS_PATH, ranked for the requested qtype (convrot8 -> the
  int8 file), downloaded when none is local.
- ``org/repo/path/file.safetensors`` or a local file: that file, loaded as
  named (fine-tunes saved by the toolkit use the same layout).

The file is the vendor's key layout (``language_model.*`` / ``fm_modules.*``
/ ``vision_model.*``), understanding and generation weights side by side; it
is split exactly like ComfyUI's ``convert_sensenova`` and each half is read
straight onto its device.
"""

import json
import os
from typing import Callable, Dict, Optional, Tuple

import torch
from safetensors import safe_open

from toolkit.models.v2.resolver import resolve_comfy_candidates

COMFY_REPO = "Comfy-Org/SenseNova-U1"
VENDOR_REPO = "sensenova/SenseNova-U1.6-8B-MoT"
COMFY_FILES = [
    "checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors",
    "checkpoints/sensenova_u1.6_8b_mot_bf16.safetensors",
]


def resolve_checkpoint(
    name_or_path: str,
    qtype: Optional[str] = None,
    hf_token: Optional[str] = None,
    status_fn: Optional[Callable[[str], None]] = None,
) -> str:
    if os.path.isfile(name_or_path):
        return name_or_path
    if name_or_path == COMFY_REPO:
        return resolve_comfy_candidates(
            COMFY_FILES, repo_id=COMFY_REPO, hf_token=hf_token, status_fn=status_fn, qtype=qtype
        )
    parts = name_or_path.split("/")
    if name_or_path.endswith(".safetensors") and len(parts) >= 3:
        return resolve_comfy_candidates(
            ["/".join(parts[2:])],
            repo_id="/".join(parts[:2]),
            hf_token=hf_token,
            status_fn=status_fn,
        )
    raise ValueError(
        f"SenseNova loads {COMFY_REPO} or a single-file .safetensors checkpoint, not {name_or_path}"
    )


def generation_key(key: str) -> Optional[str]:
    """Vendor key -> SenseNovaTransformer key, None for understanding keys."""
    if key.startswith("fm_modules."):
        key = key[len("fm_modules.") :]
        key = key.replace("vision_model_mot_gen.embeddings.", "patch_embed.", 1)
        return key.replace("fm_head.", "head.", 1)
    if key.startswith("language_model.model.") and "_mot_gen" in key:
        return key[len("language_model.model.") :].replace("_mot_gen", "")
    return None


def prefix_key(key: str) -> Optional[str]:
    """Vendor key -> SenseNovaPrefixEncoder key, None when not part of it."""
    if key.startswith("vision_model.embeddings."):
        return key.replace("vision_model.embeddings.", "vision_model.", 1)
    if key.startswith("language_model.model.") and "_mot_gen" not in key:
        return key
    return None  # lm_head: unused for images


def generation_key_to_vendor(key: str) -> str:
    for top, vendor in (
        ("patch_embed.", "fm_modules.vision_model_mot_gen.embeddings."),
        ("head.", "fm_modules.fm_head."),
        ("timestep_embedder.", "fm_modules.timestep_embedder."),
        ("noise_scale_embedder.", "fm_modules.noise_scale_embedder."),
    ):
        if key.startswith(top):
            return vendor + key[len(top) :]
    if key.startswith("norm."):
        return "language_model.model.norm_mot_gen." + key[len("norm.") :]
    # layers.N.self_attn.<module>.* / layers.N.mlp.* / layers.N.<norm>.*
    parts = key.split(".")
    if parts[2] == "mlp":
        parts[2] = "mlp_mot_gen"
    else:
        i = 3 if parts[2] == "self_attn" else 2
        parts[i] += "_mot_gen"
    return "language_model.model." + ".".join(parts)


def prefix_key_to_vendor(key: str) -> str:
    if key.startswith("vision_model."):
        return key.replace("vision_model.", "vision_model.embeddings.", 1)
    return key


def read_split(
    path: str, gen_device, prefix_device
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], list]:
    """-> (generation state dict, prefix state dict, prefixes of layers whose
    comfy marker asks for full precision matmuls)."""
    gen, pre, w8a16 = {}, {}, []
    for device, keep in ((gen_device, generation_key), (prefix_device, prefix_key)):
        target = gen if keep is generation_key else pre
        with safe_open(path, "pt", device=str(device)) as f:
            for key in f.keys():
                new = keep(key)
                if new is None:
                    continue
                tensor = f.get_tensor(key)
                if new.endswith(".comfy_quant"):
                    conf = json.loads(bytes(tensor.cpu().tolist()).decode("utf-8"))
                    if keep is prefix_key and conf.get("full_precision_matrix_mult"):
                        w8a16.append(new[: -len(".comfy_quant")])
                target[new] = tensor
    return gen, pre, w8a16
