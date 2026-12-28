"""Convert the HF Qwen4 checkpoint into one ComfyUI-layout safetensors file, quantized
the way Comfy ships Qwen3.8 W4A8:

  routed expert banks    asym_w4a8_int8 (ConvRot 256, 16-level codebook, group 16) on the
                         fused [E, N, K] banks (<bank>.gate_up_proj.weight /
                         .down_proj.weight, "num_experts" in the marker)
  input-side linears     the same W4A8 storage (DeltaNet in_proj_qkv / in_proj_z, attention
                         q / k / v, shared expert, n-gram key / value)
  embed_tokens, lm_head  int8_tensorwise + convrot
  n-gram table           int8_tensorwise per row, the 128 shards joined into one tensor
  everything else        bf16 (DeltaNet out_proj, attention o_proj, hyper-connection
                         mixers, norms, convs, gates, router, indexer, vision tower)

The split is measured, not guessed: on captions the bf16 model writes for
/mnt/Datasets2/synthetical images, 4-bit weights on the layers that write into the
hyper stream (the two output projections, the stream mixers) cost 2-3x the KL of any
other group. They are ~1% of the file, and at 2048 x 2048 a bf16 matrix-vector product
is faster at decode than the int8 kernel (no rotation, no activation quant), so they
stay bf16. The int8 activations and the int8 tables measure at the bf16 rounding-noise
floor. The 4-bit codes written here are nearest-level; qwen4_calibrate.py re-rounds
them against real inputs.

The output is written tensor by tensor (header space reserved up front), so the
113 GB source never has to fit in memory.
"""

import json
import os
import struct
from typing import Callable, Dict, Optional

import torch
from safetensors import safe_open

from toolkit.util.convrot_quant import largest_pow4_divisor, quantize_int8_rows, rotate
from toolkit.util.convrot_w4a8_quant import quantize_w4a8_rotated

from .qwen38_load import _list_source_files
from .qwen4_load import BANK_RE, NGRAM_SHARD_RE, read_tensor_index

DEFAULT_FILENAME = "qwen4_35b_a3b_w4a8.safetensors"

# linears by key suffix (text stack and the MTP block alike)
W4A8_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight",
    ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight",
    ".mlp.shared_expert.gate_proj.weight", ".mlp.shared_expert.up_proj.weight", ".mlp.shared_expert.down_proj.weight",
    ".ple.key_proj.weight", ".ple.value_proj.weight",
)
INT8_KEYS = ("lm_head.weight", "model.language_model.embed_tokens.weight")

_ST_DTYPES = {
    torch.int8: "I8", torch.uint8: "U8", torch.int32: "I32", torch.int64: "I64", torch.bool: "BOOL",
    torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.float8_e4m3fn: "F8_E4M3",
}


class SafetensorsStreamWriter:
    """Writes a safetensors file one tensor at a time. The header goes in last, into
    space reserved at the start (padded with spaces, which the format allows)."""

    def __init__(self, path: str, header_reserve: int = 16 << 20):
        self.path = path
        self.tmp = path + ".tmp"
        self.reserve = header_reserve
        self.f = open(self.tmp, "wb")
        self.f.write(b"\0" * (8 + header_reserve))
        self.entries: Dict[str, dict] = {}
        self.offset = 0
        self._open = None

    def _write(self, t: torch.Tensor) -> int:
        t = t.detach().to("cpu").contiguous()
        raw = t.reshape(-1).view(torch.uint8) if t.numel() else t.new_empty(0, dtype=torch.uint8)
        self.f.write(memoryview(raw.numpy()))
        return raw.numel()

    def add(self, key: str, t: torch.Tensor):
        if key in self.entries:
            raise KeyError(f"duplicate tensor {key}")
        n = self._write(t)
        self.entries[key] = {"dtype": _ST_DTYPES[t.dtype], "shape": list(t.shape), "data_offsets": [self.offset, self.offset + n]}
        self.offset += n

    def begin(self, key: str, dtype: torch.dtype, shape):
        """Start a tensor whose rows arrive in pieces (append with write_rows, then end)."""
        self._open = (key, dtype, list(shape), self.offset)

    def write_rows(self, t: torch.Tensor):
        self.offset += self._write(t)

    def end(self):
        key, dtype, shape, start = self._open
        expect = torch.empty(0, dtype=dtype).element_size()
        for s in shape:
            expect *= s
        if self.offset - start != expect:
            raise RuntimeError(f"{key}: wrote {self.offset - start} bytes, shape {shape} needs {expect}")
        self.entries[key] = {"dtype": _ST_DTYPES[dtype], "shape": shape, "data_offsets": [start, self.offset]}
        self._open = None

    def close(self, metadata: Optional[Dict[str, str]] = None):
        header = {"__metadata__": metadata or {}}
        header.update(self.entries)
        blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if len(blob) > self.reserve:
            raise RuntimeError(f"safetensors header {len(blob)} bytes exceeds the reserved {self.reserve}")
        self.f.seek(0)
        self.f.write(struct.pack("<Q", self.reserve))
        self.f.write(blob + b" " * (self.reserve - len(blob)))
        self.f.close()
        os.replace(self.tmp, self.path)


def quant_marker(conf: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def rot_for(in_features: int) -> int:
    return min(256, largest_pow4_divisor(in_features))


@torch.no_grad()
def quantize_w4a8(weight: torch.Tensor, device, refine: Optional[Callable] = None):
    """[.., N, K] float -> (codes [.., N, K/2], group scales fp8 [.., N, K/16], channel
    scales fp32 [.., N], codebook [16], rotation). refine(w_rot) may reshape the rotated
    weight before quantization (data-driven variants)."""
    shape = weight.shape
    rot = rot_for(shape[-1])
    w = rotate(weight.to(device=device, dtype=torch.float32).reshape(-1, shape[-1]), rot)
    if refine is not None:
        w = refine(w)
    packed, srel, sch, cb = quantize_w4a8_rotated(w, 16)
    lead = shape[:-1]
    return packed.reshape(*lead, shape[-1] // 2), srel.reshape(*lead, shape[-1] // 16), sch.reshape(*lead), cb, rot


@torch.no_grad()
def convert_qwen4_to_w4a8(
    source: str,
    out_path: str,
    device="cuda",
    status_fn: Optional[Callable[[str], None]] = None,
    keep_float=(),
) -> str:
    """source: HF repo id or local dir of Qwen4-35B-A3B. keep_float: key substrings left
    in bf16 (sensitivity experiments). Returns out_path."""
    files, single = _list_source_files(source)
    index = read_tensor_index(files)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer = SafetensorsStreamWriter(out_path)
    layers = {}

    def say(msg):
        if status_fn is not None:
            status_fn(msg)

    def add_w4a8(layer: str, weight: torch.Tensor, extra=None):
        packed, srel, sch, cb, rot = quantize_w4a8(weight, device)
        conf = {"format": "asym_w4a8_int8", "group_size": 16, "convrot": True, "convrot_groupsize": rot}
        if extra:
            conf.update(extra)
        writer.add(f"{layer}.weight", packed)
        writer.add(f"{layer}.weight_s_rel", srel)
        writer.add(f"{layer}.weight_s_channel", sch)
        writer.add(f"{layer}.weight_codebook", cb)
        writer.add(f"{layer}.comfy_quant", quant_marker(conf))
        layers[layer] = conf

    def add_int8(layer: str, weight: torch.Tensor):
        rot = rot_for(weight.shape[-1])
        q, scales = quantize_int8_rows(rotate(weight.to(device=device, dtype=torch.float32), rot))
        conf = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": rot}
        writer.add(f"{layer}.weight", q)
        writer.add(f"{layer}.weight_scale", scales.reshape(-1, 1).float())
        writer.add(f"{layer}.comfy_quant", quant_marker(conf))
        layers[layer] = conf

    tables = {}
    total = len(files)
    for n, f in enumerate(files):
        say(f"Quantizing Qwen4 shard {n + 1}/{total}")
        with safe_open(f, "pt", device="cpu") as sf:
            for key in sf.keys():
                m = NGRAM_SHARD_RE.match(key)
                if m is not None:
                    tables.setdefault(m.group("prefix"), {})[int(m.group("idx"))] = key
                    continue
                t = sf.get_tensor(key)
                floats = any(s in key for s in keep_float)
                bank = BANK_RE.match(key)
                if bank is not None and not floats:
                    add_w4a8(f"{bank.group('bank')}.{bank.group('proj')}", t, {"num_experts": t.shape[0]})
                elif bank is not None:
                    writer.add(f"{bank.group('bank')}.{bank.group('proj')}.weight", t.to(torch.bfloat16))
                elif key.endswith(W4A8_SUFFIXES) and not floats:
                    add_w4a8(key[: -len(".weight")], t)
                elif key in INT8_KEYS and not floats:
                    add_int8(key[: -len(".weight")], t)
                elif t.is_floating_point():
                    writer.add(key, t.to(torch.bfloat16))
                else:
                    writer.add(key, t)

    for prefix, shards in tables.items():
        order = sorted(shards)
        rows = sum(index[shards[i]][2][0] for i in order)
        dim = index[shards[order[0]]][2][1]
        writer.begin(f"{prefix}.weight", torch.int8, (rows, dim))
        scales = []
        for i in order:
            if i % 16 == 0:
                say(f"Quantizing Qwen4 n-gram table {i}/{len(order)}")
            with safe_open(index[shards[i]][0], "pt", device="cpu") as sf:
                part = sf.get_tensor(shards[i])
            q, s = quantize_int8_rows(part.to(device=device, dtype=torch.float32))
            writer.write_rows(q)
            scales.append(s.reshape(-1).float().cpu())
        writer.end()
        conf = {"format": "int8_tensorwise"}
        writer.add(f"{prefix}.weight_scale", torch.cat(scales).reshape(-1, 1))
        writer.add(f"{prefix}.comfy_quant", quant_marker(conf))
        layers[prefix] = conf

    say("Finishing Qwen4 W4A8 file")
    writer.close({"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})})
    return out_path
