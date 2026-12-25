"""Data-aware rounding for a converted Qwen4 W4A8 file.

The converter rounds each weight to its nearest codebook level. That is the best choice
weight by weight, not for the layer's output: the inputs are far from white, so an error
along a direction the inputs use a lot costs much more than one they barely use. This
pass re-picks the 4-bit codes of every W4A8 layer of the text stack against the layer's
measured input second moments (GPTQ / LDLQ: round one input column at a time and push
its error onto the columns still to round, through the inverse of the input moments).
Group and channel scales are kept, so only the packed code tensors change: same file
layout, same size, same kernels.

A routed expert sees a sliver of the tokens (top-8 of 256), so its moments are pulled
toward the bank-wide moments by `prior_rows` pseudo-rows; an expert that was never
routed is rounded against the bank-wide moments alone.
"""

import json
import os
import struct
from typing import Callable, Dict, Iterable, Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open

from toolkit.util.convrot_quant import rotate
from toolkit.util.convrot_w4a8_quant import ConvRotW4A8Quantizer, _pack_codes, _unpack_codes, grid_levels

from .qwen38_load import _list_source_files
from .qwen4_load import read_tensor_index
from .qwen4_model import ExpertBank

LAYER_PREFIX = "model.language_model.layers."


class SafetensorsPatcher:
    """Overwrites tensors of an existing safetensors file in place (same dtype, same shape)."""

    def __init__(self, path: str):
        self.f = open(path, "r+b")
        (self.header_len,) = struct.unpack("<Q", self.f.read(8))
        self.header = json.loads(self.f.read(self.header_len))
        self.base = 8 + self.header_len

    def write(self, key: str, t: torch.Tensor):
        entry = self.header[key]
        t = t.detach().to("cpu").contiguous()
        raw = t.reshape(-1).view(torch.uint8)
        start, end = entry["data_offsets"]
        if list(t.shape) != entry["shape"] or raw.numel() != end - start:
            raise ValueError(f"{key}: {list(t.shape)} does not fit the stored {entry['shape']}")
        self.f.seek(self.base + start)
        self.f.write(memoryview(raw.numpy()))

    def set_metadata(self, key: str, value: str):
        self.header.setdefault("__metadata__", {})[key] = value
        blob = json.dumps(self.header, separators=(",", ":")).encode("utf-8")
        if len(blob) > self.header_len:
            raise RuntimeError("no room left in the safetensors header")
        self.f.seek(8)
        self.f.write(blob + b" " * (self.header_len - len(blob)))

    def close(self):
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()


# ------------------------------------------------------------------ input moments


class LinearStats:
    """Second moments of one linear's inputs in its rotated basis."""

    def __init__(self, mod):
        self.rot = mod.cw4_rot_size
        self.hess = torch.zeros(mod.in_features, mod.in_features, device=mod.cw4_qdata.device)
        self.rows = 0
        self.handle = mod.register_forward_hook(self)

    def __call__(self, mod, args, out):
        x = rotate(args[0].detach().reshape(-1, mod.in_features), self.rot).float()
        self.hess.addmm_(x.t(), x)
        self.rows += x.shape[0]

    def remove(self):
        self.handle.remove()


class BankStats:
    """Per-expert second moments of an expert bank's inputs (gate_up) and of the
    activations fed to down_proj, both in the rotated basis, rows weighted by their route
    weight (the weight their output error is summed with)."""

    def __init__(self, bank: ExpertBank):
        e, dev = bank.num_experts, bank.gu_q.device
        self.gu = torch.zeros(e, bank.hidden, bank.hidden, device=dev)
        self.dn = torch.zeros(e, bank.inter, bank.inter, device=dev)
        self.mass = torch.zeros(e, device=dev, dtype=torch.float64)
        self.rows = torch.zeros(e, device=dev, dtype=torch.float64)
        self.bank = bank
        bank.tap = self

    def __call__(self, xs, hr, offs, wt):
        wt = wt.float()
        xs = xs.float() * wt[:, None]
        hr = hr.float() * wt[:, None]
        bounds = offs.tolist()
        for e in range(len(bounds) - 1):
            a, b = bounds[e], bounds[e + 1]
            if a == b:
                continue
            self.gu[e].addmm_(xs[a:b].t(), xs[a:b])
            self.dn[e].addmm_(hr[a:b].t(), hr[a:b])
        csum = F.pad((wt.double() ** 2).cumsum(0), (1, 0))
        o = offs.long()
        self.mass += csum[o[1:]] - csum[o[:-1]]
        self.rows += (o[1:] - o[:-1]).double()

    def remove(self):
        self.bank.tap = None


def calibration_targets(model, layer_ids: Iterable[int]) -> Dict[str, torch.nn.Module]:
    """name -> module for the expert banks and W4A8 linears of the given text layers."""
    wanted = tuple(f"{LAYER_PREFIX}{i}." for i in layer_ids)
    out = {}
    for name, mod in model.named_modules():
        if not name.startswith(wanted):
            continue
        if isinstance(mod, ExpertBank) and mod.quantized:
            out[name] = mod
        elif isinstance(getattr(mod, "ostris_quantizer", None), ConvRotW4A8Quantizer) and mod.cw4_group_size == 16:
            out[name] = mod
    return out


@torch.no_grad()
def collect_stats(model, layer_ids: Iterable[int], run: Callable[[], None]) -> dict:
    """Run the calibration passes (run()) with moment collectors on the given layers."""
    stats = {}
    try:
        for name, mod in calibration_targets(model, layer_ids).items():
            stats[name] = BankStats(mod) if isinstance(mod, ExpertBank) else LinearStats(mod)
        run()
    finally:
        for s in stats.values():
            s.remove()
    return stats


# ------------------------------------------------------------------ rounding


def code_levels(codebook: torch.Tensor, srel_u8: torch.Tensor, s_channel: torch.Tensor) -> torch.Tensor:
    """The weight value each code decodes to: [.., N, G, 16] (rotated basis)."""
    lv = grid_levels(codebook, srel_u8.view(torch.float8_e4m3fn))
    return lv * s_channel.float().reshape(*lv.shape[:-2], 1, 1)


def decode_codes(codes: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """codes [.., N, K] -> weight values [.., N, K]."""
    group = codes.shape[-1] // levels.shape[-2]
    c = codes.long().unflatten(-1, (levels.shape[-2], group))
    return torch.gather(levels, -1, c).flatten(-2)


def output_error(delta: torch.Tensor, hess: torch.Tensor) -> torch.Tensor:
    """Summed squared output error of a weight error delta [B, N, K] on inputs with second
    moments hess [B, K, K]: one value per batch entry."""
    return (torch.bmm(delta, hess.to(delta.dtype)) * delta).sum(dim=(1, 2))


@torch.no_grad()
def ldlq_codes(w: torch.Tensor, hess: torch.Tensor, levels: torch.Tensor, damp: float = 0.01, block: int = 128) -> torch.Tensor:
    """w [B, N, K] rotated float weights, hess [B, K, K] input second moments, levels
    [B, N, K/group, 16]. Codes [B, N, K] (uint8) picked column by column, each column's
    rounding error compensated on the columns after it."""
    b, n, k = w.shape
    group = k // levels.shape[2]
    h = hess.double()
    mean_diag = h.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-30)
    h.diagonal(dim1=-2, dim2=-1).add_((damp * mean_diag)[:, None])
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    del h
    u = torch.linalg.cholesky(hinv, upper=True).float()
    del hinv
    w = w.clone()
    codes = torch.empty(b, n, k, dtype=torch.uint8, device=w.device)
    for c0 in range(0, k, block):
        c1 = min(c0 + block, k)
        err = torch.empty(b, n, c1 - c0, device=w.device, dtype=w.dtype)
        for j in range(c0, c1):
            col = w[:, :, j]
            lv = levels[:, :, j // group]
            idx = (col.unsqueeze(-1) - lv).abs_().argmin(dim=-1, keepdim=True)
            codes[:, :, j] = idx.squeeze(-1)
            e = (col - torch.gather(lv, -1, idx).squeeze(-1)) / u[:, j, j, None]
            err[:, :, j - c0] = e
            w[:, :, j:c1] -= e.unsqueeze(-1) * u[:, j, None, j:c1]
        if c1 < k:
            w[:, :, c1:] -= torch.bmm(err, u[:, c0:c1, c1:])
    return codes


def _pack(codes: torch.Tensor) -> torch.Tensor:
    return _pack_codes(codes.reshape(-1, codes.shape[-1])).reshape(*codes.shape[:-1], codes.shape[-1] // 2)


def _unpack(qdata: torch.Tensor) -> torch.Tensor:
    return _unpack_codes(qdata.reshape(-1, qdata.shape[-1])).reshape(*qdata.shape[:-1], qdata.shape[-1] * 2)


@torch.no_grad()
def round_bank(
    w: torch.Tensor,
    qdata: torch.Tensor,
    srel_u8: torch.Tensor,
    s_channel: torch.Tensor,
    codebook: torch.Tensor,
    rot: int,
    hess: torch.Tensor,
    mass: Optional[torch.Tensor] = None,
    rows: Optional[torch.Tensor] = None,
    prior_rows: float = 0.0,
    damp: float = 0.01,
    chunk: int = 16,
    eval_hess: Optional[torch.Tensor] = None,
):
    """w [E, N, K] float weights in the original basis; qdata / srel_u8 / s_channel the
    stored W4A8 tensors of the same layer; hess [E, K, K]. Returns (packed codes
    [E, N, K/2], error of the stored codes [E], error of the new codes [E], signal [E]):
    output errors and output energy measured on eval_hess (default hess)."""
    e_total, n, k = w.shape
    dev = qdata.device
    mean = prior = None
    if prior_rows > 0 and mass is not None:
        total_mass = mass.sum().clamp(min=1e-30)
        mean = hess.sum(dim=0).double() / total_mass
        prior = prior_rows * total_mass / rows.sum().clamp(min=1.0)
    measure = hess if eval_hess is None else eval_hess
    packed = torch.empty_like(qdata)
    before = torch.empty(e_total, dtype=torch.float64, device=dev)
    after = torch.empty_like(before)
    signal = torch.empty_like(before)
    for e0 in range(0, e_total, chunk):
        sl = slice(e0, min(e0 + chunk, e_total))
        w_rot = rotate(w[sl].to(device=dev, dtype=torch.float32), rot)
        levels = code_levels(codebook, srel_u8[sl], s_channel[sl])
        h = hess[sl].double()
        if mean is not None:
            h = h + prior * mean
        codes = ldlq_codes(w_rot, h, levels, damp=damp)
        del h
        m = measure[sl]
        before[sl] = output_error(w_rot - decode_codes(_unpack(qdata[sl]), levels), m).double()
        after[sl] = output_error(w_rot - decode_codes(codes, levels), m).double()
        signal[sl] = output_error(w_rot, m).double()
        packed[sl] = _pack(codes)
    return packed, before, after, signal


# ------------------------------------------------------------------ whole file


def _source_tensor(index: dict, name: str, device) -> torch.Tensor:
    key = name if name in index else f"{name}.weight"
    with safe_open(index[key][0], "pt", device=str(device)) as sf:
        return sf.get_tensor(key)


@torch.no_grad()
def calibrate_layers(model, stats: dict, index: dict, patcher: Optional[SafetensorsPatcher], prior_rows: float, damp: float) -> dict:
    """Re-round every collected layer (model buffers, and the file through patcher).
    Returns name -> (error before, error after) relative to the output energy."""
    report = {}
    for name, st in stats.items():
        mod = model.get_submodule(name)
        dev = st.gu.device if isinstance(st, BankStats) else st.hess.device
        if isinstance(st, BankStats):
            n_exp = mod.num_experts
            jobs = (
                ("gate_up_proj", mod.gu_q, mod.gu_s, mod.gu_ch, mod.rot_gu, st.gu),
                ("down_proj", mod.dn_q, mod.dn_s, mod.dn_ch, mod.rot_down, st.dn),
            )
            for proj, q, s, ch, rot, hess in jobs:
                w = _source_tensor(index, f"{name}.{proj}", dev)
                packed, before, after, signal = round_bank(
                    w, q[:n_exp], s[:n_exp], ch[:n_exp], mod.codebook, rot, hess, st.mass, st.rows, prior_rows, damp
                )
                q[:n_exp].copy_(packed)
                if patcher is not None:
                    patcher.write(f"{name}.{proj}.weight", packed)
                report[f"{name}.{proj}"] = (before.sum().item() / signal.sum().item(), after.sum().item() / signal.sum().item())
                del w
        else:
            w = _source_tensor(index, name, dev)[None]
            packed, before, after, signal = round_bank(
                w, mod.cw4_qdata[None], mod.cw4_srel[None], mod.cw4_scales.view(torch.float32)[None],
                mod.cw4_codebook.view(torch.float32), mod.cw4_rot_size, st.hess[None], damp=damp, chunk=1,
            )
            mod.cw4_qdata.copy_(packed[0])
            if patcher is not None:
                patcher.write(f"{name}.weight", packed[0])
            report[name] = (before.item() / signal.item(), after.item() / signal.item())
    return report


@torch.no_grad()
def calibrate_qwen4_w4a8(
    model,
    run: Callable[[], None],
    source: str,
    w4a8_file: Optional[str],
    layers_per_pass: int = 8,
    prior_rows: float = 1024.0,
    damp: float = 0.01,
    status_fn: Optional[Callable[[str], None]] = None,
    first_layer: int = 0,
) -> dict:
    """model: the Qwen4 model loaded from w4a8_file. run(): forwards the calibration
    sequences through it (called once per group of layers; layers already done run with
    their new codes). source: the float weights (HF repo id or folder). The codes are
    rewritten in the model and, when w4a8_file is given, in the file. first_layer: resume
    an interrupted run (the file is patched layer by layer and stays loadable)."""
    files, _ = _list_source_files(source)
    index = read_tensor_index(files)
    n_layers = len(model.model.language_model.layers)
    patcher = SafetensorsPatcher(w4a8_file) if w4a8_file else None
    report = {}
    try:
        for a in range(first_layer, n_layers, layers_per_pass):
            ids = range(a, min(a + layers_per_pass, n_layers))
            if status_fn is not None:
                status_fn(f"Calibrating Qwen4 layers {ids.start}-{ids.stop - 1} of {n_layers}")
            stats = collect_stats(model, ids, run)
            for name in list(stats):
                report.update(calibrate_layers(model, {name: stats.pop(name)}, index, patcher, prior_rows, damp))
            torch.cuda.empty_cache()
        if patcher is not None:
            patcher.set_metadata("qwen4_calibration", json.dumps({"method": "ldlq", "prior_rows": prior_rows, "damp": damp}))
    finally:
        if patcher is not None:
            patcher.close()
    return report
