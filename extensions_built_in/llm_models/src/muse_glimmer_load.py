"""Build a MuseGlimmerForConditionalGeneration from a ComfyUI-layout single file (quantized
layers attached to the toolkit backends as they are) or the HF bf16 shards."""

import json
import os
from collections import Counter
from typing import Callable, Dict, Optional, Tuple

import torch
from safetensors import safe_open

from toolkit.print import print_acc

from .muse_glimmer_model import DFlashConfig, MuseGlimmerForConditionalGeneration, MuseTextConfig, MuseVisionConfig
from .qwen38_load import _list_source_files

# single tensors the ComfyUI layout carries next to the weights
TOKENIZER_KEY = "tokenizer_json"
TEXT_CONFIG_KEY = "muse_glimmer_config"
DFLASH_CONFIG_KEY = "dflash.config"
SIDE_KEYS = (TOKENIZER_KEY, TEXT_CONFIG_KEY, DFLASH_CONFIG_KEY)

LM = "model.language_model."


def json_tensor(data) -> torch.Tensor:
    text = data if isinstance(data, str) else json.dumps(data)
    return torch.frombuffer(bytearray(text.encode("utf-8")), dtype=torch.uint8).clone()


def tensor_text(t: torch.Tensor) -> str:
    return t.cpu().numpy().tobytes().decode("utf-8")


def model_key(key: str) -> str:
    """File key -> module path. ComfyUI keeps lm_head under model."""
    return key[len("model.") :] if key.startswith("model.lm_head.") else key


def _count_layers(keys, prefix: str) -> int:
    return 1 + max((int(k[len(prefix) :].split(".")[0]) for k in keys if k.startswith(prefix)), default=-1)


def configs_from_shapes(shapes: Dict[str, tuple], dflash_config: Optional[dict] = None):
    """Text, vision and drafter configs from the tensor shapes. Row counts and norm sizes
    only: a packed weight's column count is not its input size."""
    text = MuseTextConfig()
    norm = f"{LM}norm.weight"
    if norm not in shapes or f"{LM}layers.0.self_attn.gate_proj.weight" not in shapes:
        raise ValueError("Not a Muse Glimmer checkpoint")
    text.hidden_size = shapes[norm][0]
    text.vocab_size = shapes[f"{LM}embed_tokens.weight"][0]
    text.num_hidden_layers = _count_layers(shapes, f"{LM}layers.")
    text.intermediate_size = shapes[f"{LM}layers.0.mlp.gate_proj.weight"][0]
    text.num_attention_heads = shapes[f"{LM}layers.0.self_attn.q_proj.weight"][0] // text.head_dim
    text.num_key_value_heads = shapes[f"{LM}layers.0.self_attn.k_proj.weight"][0] // text.head_dim

    vision = MuseVisionConfig()
    if "model.vision_tower.ln_pre.weight" not in shapes:
        raise ValueError("The checkpoint has no vision tower; a text-only Muse Glimmer file cannot see media")
    vision.hidden_size = shapes["model.vision_tower.ln_pre.weight"][0]
    vision.num_hidden_layers = _count_layers(shapes, "model.vision_tower.layers.")
    vision.intermediate_size = shapes["model.vision_tower.layers.0.mlp.fc1.weight"][0]
    vision.projector_hidden_size = shapes["model.vision_adapter.fc1.weight"][0]

    drafter = None
    if "dflash.norm.weight" in shapes:
        drafter = DFlashConfig()
        drafter.num_hidden_layers = _count_layers(shapes, "dflash.layers.")
        drafter.intermediate_size = shapes["dflash.layers.0.mlp.gate_proj.weight"][0]
        drafter.num_attention_heads = shapes["dflash.layers.0.self_attn.q_proj.weight"][0] // drafter.head_dim
        drafter.num_key_value_heads = shapes["dflash.layers.0.self_attn.k_proj.weight"][0] // drafter.head_dim
        # which target layers feed the drafter is not visible in any shape
        inner = (dflash_config or {}).get("dflash_config", {})
        if "target_layer_ids" in inner:
            drafter.target_layer_ids = tuple(inner["target_layer_ids"])
            drafter.mask_token_id = int(inner["mask_token_id"])
    return text, vision, drafter


def _read_header(files):
    shapes, side = {}, {}
    for f in files:
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                if k in SIDE_KEYS:
                    side[k] = sf.get_tensor(k)
                else:
                    shapes[k] = tuple(sf.get_slice(k).get_shape())
    return shapes, side


@torch.no_grad()
def load_muse_glimmer(
    source: str,
    dtype: torch.dtype,
    device,
    qtype: Optional[str] = None,
    quantize_vision: bool = False,
    status_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[MuseGlimmerForConditionalGeneration, bool, str, Dict[str, torch.Tensor]]:
    """source: a .safetensors file, an HF dir or a repo id. Returns (model on `device`, was
    it already quantized, tokenizer JSON, the file's side tensors). Quantized files keep
    their storage. A float source is quantized to `qtype` layer by layer while it is read,
    so the whole bf16 model never has to fit."""
    from toolkit.util.comfy_quant_import import import_comfy_quantized_layers
    from toolkit.util.quantize import get_qtype, quantize

    files, single = _list_source_files(source)
    shapes, side = _read_header(files)
    dflash_config = json.loads(tensor_text(side[DFLASH_CONFIG_KEY])) if DFLASH_CONFIG_KEY in side else None
    configs = configs_from_shapes(shapes, dflash_config)
    with torch.device("meta"):
        model = MuseGlimmerForConditionalGeneration(*configs)
    model.eval().requires_grad_(False)

    if TOKENIZER_KEY in side:
        tokenizer_json = tensor_text(side[TOKENIZER_KEY])
    else:
        path = os.path.join(os.path.dirname(files[0]), "tokenizer.json")
        if single or not os.path.isfile(path):
            raise RuntimeError(f"{os.path.basename(files[0])} has no embedded {TOKENIZER_KEY}")
        with open(path, encoding="utf-8") as fh:
            tokenizer_json = fh.read()

    def unit(key: str) -> str:
        """The part of the model a tensor is loaded and quantized with."""
        parts = model_key(key).split(".")
        if parts[0] == "lm_head":
            return parts[0]
        for i, p in enumerate(parts):
            if p == "layers":
                return ".".join(parts[: i + 2])
        return ".".join(parts[:2])

    prequantized = any(k.endswith(".comfy_quant") for k in shapes)
    pending = Counter(unit(k) for k in shapes)
    held: Dict[str, dict] = {}
    loaded = 0

    def finish(name: str):
        sd = held.pop(name)
        if prequantized:
            sd, _ = import_comfy_quantized_layers(model, sd, orig_dtype=dtype, rotated_embedding_rows=True)
        sd = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}
        result = model.load_state_dict(sd, assign=True, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"Muse Glimmer checkpoint has unknown tensors: {result.unexpected_keys[:8]}")
        if qtype is None or prequantized or (name.startswith("model.vision_") and not quantize_vision):
            return
        if ".layers." in name or name in ("lm_head", "dflash.fc"):
            # the drafter's small projections stay float, as in the shipped file
            quantize(model, weights=get_qtype(qtype), include=[name, f"{name}.*"], exclude=["*.kernel_projection"])

    for n, f in enumerate(files):
        if status_fn is not None:
            status_fn(f"Reading weight file {n + 1}/{len(files)} onto {device}")
        # mps has no float8: the fp8 scales go over as bytes
        direct = torch.device(device).type != "mps"
        with safe_open(f, "pt", device=str(device) if direct else "cpu") as sf:
            for k in sf.keys():
                if k in SIDE_KEYS:
                    continue
                name = unit(k)
                t = sf.get_tensor(k)
                if not direct:
                    t = (t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t).to(device)
                held.setdefault(name, {})[model_key(k)] = t
                pending[name] -= 1
                loaded += 1
                if pending[name] == 0:
                    finish(name)
    leftover = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"Muse Glimmer checkpoint is missing tensors: {leftover[:8]}")
    print_acc(f"Muse Glimmer: {loaded} tensors, {'pre-quantized' if prequantized else 'float'} weights, "
              f"{'with' if model.dflash is not None else 'no'} DFlash drafter")
    return model, prequantized, tokenizer_json, side


@torch.no_grad()
def dequantize_linears(root: torch.nn.Module, dtype: torch.dtype) -> int:
    """Swap root's quantized linears for plain ones holding the dequantized weights. The
    stored weights are kept exactly; only the int8 activations go away."""
    from toolkit.util.ostris_quant import OstrisLinear

    n = 0
    for name, mod in list(root.named_modules()):
        if not isinstance(mod, OstrisLinear):
            continue
        lin = torch.nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None, device="meta", dtype=dtype)
        lin.weight = torch.nn.Parameter(mod.ostris_quantizer.dequantize(mod).to(dtype), requires_grad=False)
        if mod.bias is not None:
            lin.bias = torch.nn.Parameter(mod.bias.detach().to(dtype), requires_grad=False)
        root.set_submodule(name, lin)
        n += 1
    return n
