"""Convert the HF Muse Glimmer 1.5 checkpoint and its DFlash2 drafter into one
ComfyUI-layout safetensors file, quantized the way Comfy ships Qwen3.8 W4A8:

  text stack and drafter linears  asym_w4a8_int8 (ConvRot 256, 16-level codebook, group 16)
  embed_tokens, lm_head           int8_tensorwise + convrot
  vision tower linears            int8_tensorwise + convrot
  everything else                 bf16 (norms, vision adapter and projection, drafter convs
                                  and candidate selector)

plus the side tensors ComfyUI builds the model from: tokenizer_json, muse_glimmer_config and
dflash.config. lm_head is stored as model.lm_head: ComfyUI's Muse Glimmer loader moves only
the bare lm_head.weight there, not its scale and quantization marker.

The 4-bit codes of the text stack are rounded against real inputs (GPTQ / LDLQ: round one
input column at a time and push its error onto the columns still to round, through the
inverse of the input moments). The layers are done in order, each measured on the outputs
of the quantized layers before it, so only one float layer is on the GPU at a time.
"""

import json
import os
from dataclasses import asdict, replace
from typing import Callable, Dict, List, Optional, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from toolkit.util.comfy_quant_import import import_comfy_quantized_layers
from toolkit.util.convrot_quant import largest_pow4_divisor, quantize_int8_rows, rotate
from toolkit.util.convrot_w4a8_quant import _pack_codes, _unpack_codes, grid_levels, quantize_w4a8_rotated

from .muse_glimmer_load import (
    DFLASH_CONFIG_KEY,
    LM,
    TEXT_CONFIG_KEY,
    TOKENIZER_KEY,
    configs_from_shapes,
    json_tensor,
)
from .muse_glimmer_model import MuseDecoderLayer, MuseGlimmerForConditionalGeneration, rope_cos_sin

DEFAULT_FILENAME = "muse_glimmer_1.5_30b_w4a8.safetensors"
STOP_TOKENS = [200001, 200008]
IMAGE_TOKEN = 200092

# layer linears that read the same input, with the module whose input is measured
SHARED_INPUTS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


class Shards:
    """Random access to the tensors of an HF folder."""

    def __init__(self, folder: str):
        self.files = {}
        for name in sorted(os.listdir(folder)):
            if name.endswith(".safetensors"):
                f = safe_open(os.path.join(folder, name), "pt")
                self.files.update({k: f for k in f.keys()})

    def __iter__(self):
        return iter(self.files)

    def shape(self, key: str):
        return tuple(self.files[key].get_slice(key).get_shape())

    def get(self, key: str, device) -> torch.Tensor:
        return self.files[key].get_tensor(key).to(device)


def rot_for(in_features: int) -> int:
    return min(256, largest_pow4_divisor(in_features))


def output_error(delta: torch.Tensor, hess: torch.Tensor) -> float:
    """Summed squared output error of the weight error delta on the measured inputs."""
    return ((delta @ hess) * delta).sum(dtype=torch.float64).item()


@torch.no_grad()
def ldlq_codes(w: torch.Tensor, hess: torch.Tensor, levels: torch.Tensor, damp: float = 0.01, block: int = 128) -> torch.Tensor:
    """w [N, K] rotated float weights, hess [K, K] input second moments, levels
    [N, K / group, 16] the value of every code. Returns codes [N, K]."""
    n, k = w.shape
    group = k // levels.shape[1]
    h = hess.double()
    h.diagonal().add_(damp * h.diagonal().mean().clamp(min=1e-30))
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    del h
    u = torch.linalg.cholesky(hinv, upper=True).float()
    del hinv
    u /= u.diagonal()[:, None].clone()  # unit diagonal: an error times row j is its compensation
    w = w.clone()
    codes = torch.empty(n, k, dtype=torch.uint8, device=w.device)
    for c0 in range(0, k, block):
        c1 = min(c0 + block, k)
        err = torch.empty(n, c1 - c0, device=w.device)
        for j in range(c0, c1):
            col = w[:, j]
            lv = levels[:, j // group]
            idx = (col[:, None] - lv).abs_().argmin(dim=-1, keepdim=True)
            codes[:, j] = idx[:, 0]
            e = col - lv.gather(-1, idx)[:, 0]
            err[:, j - c0] = e
            w[:, j:c1].addmm_(e[:, None], u[None, j, j:c1], alpha=-1)
        if c1 < k:
            w[:, c1:].addmm_(err, u[c0:c1, c1:], alpha=-1)
    return codes


class Writer:
    """Collects the quantized tensors of the output file on the CPU."""

    def __init__(self):
        self.sd: Dict[str, torch.Tensor] = {}
        self.layers: Dict[str, dict] = {}

    def put(self, key: str, t: torch.Tensor):
        self.sd[key] = t.detach().contiguous().to("cpu", copy=True)

    def _mark(self, layer: str, conf: dict):
        self.put(f"{layer}.comfy_quant", json_tensor(conf))
        self.layers[layer] = conf

    def int8(self, layer: str, weight: torch.Tensor):
        rot = rot_for(weight.shape[1])
        parts = [quantize_int8_rows(rotate(w.float(), rot)) for w in weight.split(16384)]
        self.put(f"{layer}.weight", torch.cat([q for q, _ in parts]))
        self.put(f"{layer}.weight_scale", torch.cat([s for _, s in parts]).reshape(-1, 1))
        self._mark(layer, {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": rot})

    def w4a8(self, layer: str, packed, srel, s_channel, codebook, rot: int):
        self.put(f"{layer}.weight", packed)
        self.put(f"{layer}.weight_s_rel", srel)
        self.put(f"{layer}.weight_s_channel", s_channel)
        self.put(f"{layer}.weight_codebook", codebook)
        self._mark(layer, {"format": "asym_w4a8_int8", "group_size": 16, "convrot": True, "convrot_groupsize": rot})

    def nearest_w4a8(self, layer: str, weight: torch.Tensor):
        rot = rot_for(weight.shape[1])
        self.w4a8(layer, *quantize_w4a8_rotated(rotate(weight.float(), rot), 16), rot)


def calibration_items(source: str, dataset: str, images: int, max_pixels: int, text_files: Sequence[str], texts: int):
    """[(token ids, patches, grid)]: captioned images as finished caption turns, and pages
    of text files (patches None)."""
    from PIL import Image
    from tokenizers import Tokenizer

    from . import muse_glimmer_media as media

    tokenizer = Tokenizer.from_file(os.path.join(source, "tokenizer.json"))

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    before, after = media.prompt_parts()
    items = []
    # scandir order is as good as any and does not sort a dataset of 100k files
    with os.scandir(dataset) as entries:
        for entry in entries:
            if len(items) == images:
                break
            stem, ext = os.path.splitext(entry.path)
            if ext.lower() not in (".jpg", ".jpeg", ".png", ".webp") or not os.path.isfile(f"{stem}.txt"):
                continue
            with open(f"{stem}.txt", encoding="utf-8") as f:
                caption = media.escape(f.read().strip())
            patches, grid = media.image_patches(Image.open(entry.path), max_pixels // (media.PATCH * media.MERGE) ** 2)
            prompt = f"{before}{media.image_span(grid)}Describe this image in detail.{after}"
            items.append(((ids(prompt) + ids(f"{caption}<|eot|>"))[:2048], patches, grid))
    if texts:
        corpus = []
        for path in text_files:
            with open(path, encoding="utf-8") as f:
                corpus += ids(media.escape(f.read()))
        pages = [corpus[i : i + 1024] for i in range(0, len(corpus) - 1023, 1024)]
        items += [(page, None, None) for page in pages[:: max(1, len(pages) // texts)][:texts]]
    return items


@torch.no_grad()
def calibration_embeds(source: str, items, device) -> List[torch.Tensor]:
    """Input embeddings of the items from the float vision tower and embedding table."""
    src = Shards(source)
    text, vision, _ = configs_from_shapes({k: src.shape(k) for k in src})
    with torch.device("meta"):
        model = MuseGlimmerForConditionalGeneration(replace(text, num_hidden_layers=0), vision)
    sd = {k: src.get(k, device) for k in src if not k.startswith(f"{LM}layers.") and k != "lm_head.weight"}
    model.load_state_dict(sd, assign=True, strict=False)
    out = []
    for ids, patches, grid in items:
        feats = model.get_media_features(patches.to(device), grid) if patches is not None else None
        out.append(model.sequence_embeds(torch.tensor(ids, device=device), feats, IMAGE_TOKEN).cpu())
    return out


@torch.no_grad()
def _measure(layer: MuseDecoderLayer, run: Callable[[], None]) -> List[torch.Tensor]:
    """Second moments of the four distinct linear inputs of a layer, in the rotated basis."""
    stats, hooks = [], []
    for names in SHARED_INPUTS:
        mod = layer.get_submodule(names[0])
        hess = torch.zeros(mod.in_features, mod.in_features, device=mod.weight.device)
        stats.append(hess)

        def hook(m, args, hess=hess):
            x = rotate(args[0].reshape(-1, m.in_features).float(), rot_for(m.in_features))
            hess.addmm_(x.t(), x)

        hooks.append(mod.register_forward_pre_hook(hook))
    run()
    for h in hooks:
        h.remove()
    return stats


@torch.no_grad()
def _round_layer(prefix: str, layer: MuseDecoderLayer, stats, writer: Writer) -> str:
    """Quantize a float layer's linears into the writer. Returns the relative output error
    of nearest rounding -> of the rounding used, per shared input."""
    report = []
    for names, hess in zip(SHARED_INPUTS, stats):
        weights = [layer.get_submodule(n).weight for n in names]
        rot = rot_for(weights[0].shape[1])
        w = rotate(torch.cat(weights).float(), rot)
        packed, srel, sch, cb = quantize_w4a8_rotated(w, 16)
        levels = grid_levels(cb, srel) * sch.view(-1, 1, 1)

        def error(codes):
            values = levels.gather(-1, codes.long().view(*levels.shape[:2], 16)).view_as(w)
            return output_error(w - values, hess)

        codes = ldlq_codes(w, hess, levels)
        energy = output_error(w, hess)
        report.append(f"{error(_unpack_codes(packed)) / energy:.1e}->{error(codes) / energy:.1e}")
        packed = _pack_codes(codes)
        row = 0
        for n, weight in zip(names, weights):
            rows = slice(row, row + weight.shape[0])
            writer.w4a8(f"{prefix}.{n}", packed[rows], srel[rows], sch[rows], cb, rot)
            row += weight.shape[0]
    return " ".join(report)


@torch.no_grad()
def convert_muse_glimmer_to_w4a8(
    source: str,
    drafter: Optional[str],
    out_path: str,
    embeds: Optional[List[torch.Tensor]] = None,
    device="cuda",
    status_fn: Callable[[str], None] = print,
) -> str:
    """source / drafter: folders of the bf16 HF repos. embeds: calibration sequences as
    input embeddings [1, T, H] on the CPU; None rounds every code to its nearest level."""
    src = Shards(source)
    text, _, _ = configs_from_shapes({k: src.shape(k) for k in src})
    writer = Writer()

    for key in src:
        if key.startswith(f"{LM}layers."):
            continue
        t = src.get(key, device)
        layer = key.removesuffix(".weight")
        if key == "lm_head.weight":
            writer.int8("model.lm_head", t)
        elif key == f"{LM}embed_tokens.weight":
            writer.int8(layer, t)
        elif ".vision_tower.layers." in key and key.endswith(".weight") and t.ndim == 2:
            writer.int8(layer, t)
        else:
            writer.put(key, t.to(torch.bfloat16))
    status_fn("Embeddings, head and vision tower done")

    if embeds is not None:
        hidden = [e.to(device, torch.bfloat16) for e in embeds]
        ropes = {}
        for h in hidden:
            t = h.shape[1]
            if t > text.sliding_window:
                raise ValueError(f"calibration sequences are limited to the {text.sliding_window} token window, got {t}")
            ropes.setdefault(t, rope_cos_sin(torch.arange(t, device=device), text.head_dim, text.rope_theta))

    for i in range(text.num_hidden_layers):
        prefix = f"{LM}layers.{i}"
        sd = {k[len(prefix) + 1 :]: src.get(k, device) for k in src if k.startswith(f"{prefix}.")}
        with torch.device("meta"):
            layer = MuseDecoderLayer(text, i)
        layer.load_state_dict(sd, assign=True)
        for k, t in sd.items():
            if t.ndim == 1:
                writer.put(f"{prefix}.{k}", t)
            elif embeds is None:
                writer.nearest_w4a8(f"{prefix}.{k.removesuffix('.weight')}", t)
        if embeds is None:
            continue

        def run():
            for n, h in enumerate(hidden):
                yield n, layer(h, *ropes[h.shape[1]])

        note = _round_layer(prefix, layer, _measure(layer, lambda: [None for _ in run()]), writer)
        # the next layer is measured on what this one really outputs
        packed = {k[len(prefix) + 1 :]: t.to(device) for k, t in writer.sd.items() if k.startswith(f"{prefix}.")}
        with torch.device("meta"):
            layer = MuseDecoderLayer(text, i)
        rest, _ = import_comfy_quantized_layers(layer, packed)
        layer.load_state_dict(rest, assign=True, strict=False)
        for n, h in run():
            hidden[n] = h
        status_fn(f"Layer {i + 1}/{text.num_hidden_layers}: {note}")

    if drafter is not None:
        d = Shards(drafter)
        for key in d:
            t = d.get(key, device)
            if key.endswith("_proj.weight") or key == "fc.weight":
                writer.nearest_w4a8(f"dflash.{key.removesuffix('.weight')}", t)
            else:
                # the codebooks are embedding modules in ComfyUI
                name = f"{key}.weight" if key.endswith("_codebook") else key
                writer.put(f"dflash.{name}", t.to(torch.bfloat16))
        with open(os.path.join(drafter, "config.json"), encoding="utf-8") as f:
            writer.put(DFLASH_CONFIG_KEY, json_tensor(json.load(f)))
        status_fn("DFlash drafter done")

    writer.put(TEXT_CONFIG_KEY, json_tensor({**asdict(text), "stop_tokens": STOP_TOKENS}))
    with open(os.path.join(source, "tokenizer.json"), encoding="utf-8") as f:
        writer.put(TOKENIZER_KEY, json_tensor(f.read()))
    metadata = {"format": "pt", "_quantization_metadata": json.dumps({"format_version": "1.0", "layers": writer.layers})}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_file(writer.sd, out_path + ".tmp", metadata=metadata)
    os.replace(out_path + ".tmp", out_path)
    return out_path
