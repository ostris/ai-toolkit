"""Qwen4 (qwen4_moe: hyper-connection MoE hybrid VLM) built for throughput.

Module tree and parameter names mirror transformers' Qwen4MoeForConditionalGeneration
(model.language_model.layers.N.{linear_attn|self_attn,mlp,ple,*_hyper_connection},
model.visual.*, lm_head, mtp.*) so the HF checkpoint loads 1:1 and LoRA keys stay
standard. The vision tower is transformers' Qwen3_5VisionModel (same tower).

Text stack: the residual stream is hc_count parallel streams ("hyper connections").
Every block reads a gated mix of the normed streams and writes back through per-stream
injection weights. 3 of every 4 blocks are Gated DeltaNet, the 4th is sparse attention
(an indexer picks which 4-token groups a query may attend; with <= indexer_budget + 3
tokens that is plain causal attention). Every block's MLP is a routed MoE (expert bank
+ shared expert). One early layer adds hashed n-gram embeddings (PLE).

Decode mirrors qwen38_model: static caches, one fixed decode graph, MTP drafts.
"""

import math
from types import SimpleNamespace
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from toolkit.util.convrot_quant import rotate
from toolkit.util.convrot_w4a8_quant import (
    ConvRotW4A8Quantizer,
    _w4a8_act_quant_op,
    apply_forward_hooks,
    module_hooks_only,
    module_is_plain,
    w4a8_grouped_linear,
)

from .qwen38_kernels import swiglu
from .qwen38_model import (
    DecodeCtx,
    GatedAttention,
    GatedDeltaNet,
    InterleavedMRope,
    Qwen38ForConditionalGeneration,
    Qwen38Generator,
    RMSNorm,
    _fla,
    build_sequence_embeds,  # noqa: F401 (re-exported)
    decode_attention,
    rotate_half,
)
from .qwen4_kernels import (
    bank_dequant,
    expert_decode,
    expert_decode_ok,
    group_rmsnorm,
    grouped_w4a8_linear,
    hc_mix,
    hc_norm,
    route,
    route_ok,
    router_topk,
)

# float expert banks: up to this many rows gather their experts instead of looping
FLOAT_GATHER_ROWS = 8
# decode: run the shared expert as one more slot of the routed-expert kernels
FUSE_SHARED_EXPERT = True

VISION_CONFIG_KEYS = (
    "depth", "hidden_size", "hidden_act", "intermediate_size", "num_heads", "in_channels", "patch_size",
    "spatial_merge_size", "temporal_patch_size", "out_hidden_size", "num_position_embeddings", "initializer_range",
)


def build_config(cfg: dict) -> SimpleNamespace:
    """config.json dict -> attribute config (transformers has no qwen4_moe class here)."""
    text = dict(norm_topk_prob=True, rms_norm_eps=1e-6, attention_bias=False)
    text.update(cfg["text_config"])
    vision = Qwen3_5VisionConfig(**{k: v for k, v in cfg["vision_config"].items() if k in VISION_CONFIG_KEYS})
    return SimpleNamespace(
        text_config=SimpleNamespace(**text),
        vision_config=vision,
        image_token_id=cfg["image_token_id"],
        video_token_id=cfg["video_token_id"],
        vision_start_token_id=cfg["vision_start_token_id"],
        vision_end_token_id=cfg["vision_end_token_id"],
    )


# ------------------------------------------------------------------ small modules


class Weight(nn.Module):
    """A bare bias-free projection. Not an nn.Linear on purpose: quant import and LoRA
    targeting skip it (router, gates, inject weights, indexer projection)."""

    def __init__(self, out_features: int, in_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype))


class GroupRMSNorm(nn.Module):
    """RMSNorm over each of `groups` slices of the last dim; fp32 math, (1 + weight)."""

    def __init__(self, dim: int, groups: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.groups = groups
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return group_rmsnorm(x, self.weight, self.eps, self.groups)


def rope_first(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first cos.shape[-1] dims of x; cos/sin broadcast against x."""
    r = cos.shape[-1]
    xr = x[..., :r]
    return torch.cat([xr * cos + rotate_half(xr) * sin, x[..., r:]], dim=-1)


class GatedResidual(nn.Module):
    """Hyper-connection read/write head of one block. Read: mix = mean over streams of
    sigmoid(up(silu(down(normed) / hc))) * normed. Write: block output added to every
    stream scaled by 2 * sigmoid(inject(normed) / hc). The norm and inject weights run in
    hc_norm (fused with the previous block's write)."""

    def __init__(self, cfg, use_combine: bool = True):
        super().__init__()
        self.hc = cfg.hc_count
        wide = cfg.hc_count * cfg.hidden_size
        self.hc_norm = GroupRMSNorm(wide, cfg.hc_count, eps=cfg.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(wide, cfg.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(cfg.hc_lowrank, wide, bias=False)
        self.block_inject_weight = Weight(cfg.hc_count, wide) if use_combine else None

    def read(self, h: torch.Tensor, pending):
        """(h with the pending write applied, block input [.., H], injection weights)."""
        iw = self.block_inject_weight.weight if self.block_inject_weight is not None else None
        h, normed, inj = hc_norm(h, pending, self.hc_norm.weight, iw, self.hc_norm.eps, self.hc)
        g = self.input_mix_weight_up(F.silu(self.input_mix_weight_down(normed) * (1.0 / self.hc)))
        return h, hc_mix(g, normed, self.hc), inj


def apply_pending(h: torch.Tensor, pending) -> torch.Tensor:
    y, inj = pending
    return h + (y.unsqueeze(-2) * inj.unsqueeze(-1).to(y.dtype)).flatten(-2)


# ------------------------------------------------------------------ caches


class Qwen4LayerCache:
    def __init__(self):
        self.k = self.v = None  # attention: [B, Hk, L, D]
        self.conv = self.rec = None  # deltanet conv inputs / recurrent state
        self.spec = None  # deltanet speculative stash
        # sparse attention indexer: raw keys + their rope per token, pooled group keys
        self.ik = self.icos = self.isin = self.gk = None
        # PLE: last conv inputs [B, C, S], last n-1 token ids [B, n-1]
        self.ple_conv = self.ple_ctx = None
        self.ple_spec = None


class Qwen4Cache:
    def __init__(self, cfg, batch: int, max_len: int, device, dtype, layer_types=None, with_linear=True, ple=True, indexer=False):
        self.max_len = max_len
        self.batch = batch
        self.eos = cfg.eos_token_id
        layer_types = cfg.layer_types if layer_types is None else layer_types
        ratio = cfg.indexer_compress_ratio
        rot = int(cfg.head_dim * cfg.rope_parameters.get("partial_rotary_factor", 1.0))
        self.layers: List[Qwen4LayerCache] = []
        for i, lt in enumerate(layer_types):
            lc = Qwen4LayerCache()
            if lt == "full_attention":
                lc.k = torch.zeros(batch, cfg.num_key_value_heads, max_len, cfg.head_dim, device=device, dtype=dtype)
                lc.v = torch.zeros_like(lc.k)
                if indexer:
                    groups = max_len // ratio + 2
                    lc.ik = torch.zeros(batch, groups * ratio, cfg.indexer_head_dim, device=device, dtype=dtype)
                    lc.icos = torch.zeros(batch, groups * ratio, rot, device=device, dtype=dtype)
                    lc.isin = torch.zeros_like(lc.icos)
                    lc.gk = torch.zeros(batch, groups, cfg.indexer_head_dim, device=device, dtype=dtype)
            elif with_linear:
                conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 + cfg.linear_num_value_heads * cfg.linear_value_head_dim
                lc.conv = torch.zeros(batch, conv_dim, cfg.linear_conv_kernel_dim - 1, device=device, dtype=dtype)
                lc.rec = torch.zeros(
                    batch, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                    device=device, dtype=torch.float32,
                )
            if ple and (i + 1) in cfg.ple_layer_ids:
                state = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
                lc.ple_conv = torch.zeros(batch, cfg.hc_count * cfg.hidden_size, state, device=device, dtype=dtype)
                lc.ple_ctx = torch.full((batch, cfg.ngram_size - 1), self.eos, device=device, dtype=torch.long)
            self.layers.append(lc)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)

    def reset(self):
        for lc in self.layers:
            for t in (lc.k, lc.v, lc.conv, lc.rec, lc.ik, lc.icos, lc.isin, lc.gk, lc.ple_conv):
                if t is not None:
                    t.zero_()
            if lc.ple_ctx is not None:
                lc.ple_ctx.fill_(self.eos)
        self.pos.zero_()


# ------------------------------------------------------------------ mixers


class Qwen4GatedDeltaNet(GatedDeltaNet):
    """Qwen3.5's Gated DeltaNet with a configurable output gate (sigmoid here)."""

    def __init__(self, cfg, layer_idx: int):
        super().__init__(cfg, layer_idx)
        self.norm = _fla()[0](self.head_v_dim, eps=cfg.rms_norm_eps, activation=getattr(cfg, "output_gate_type", None) or "silu")


class QSAIndexer(nn.Module):
    """Picks the keys a query may attend. Keys are pooled in groups of `ratio` tokens
    (mean -> norm -> rope at the group's first token); a query scores every complete
    group before it (sum over index heads of relu(q . k)), keeps the top budget / ratio
    groups, and always sees the unfinished group it sits in."""

    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.indexer_n_heads
        self.kv_heads = cfg.indexer_kv_heads
        self.dim = cfg.indexer_head_dim
        self.ratio = cfg.indexer_compress_ratio
        self.group_budget = cfg.indexer_budget // cfg.indexer_compress_ratio
        self.index_qk_proj = Weight((self.heads + self.kv_heads) * self.dim, cfg.hidden_size)
        self.q_layernorm = RMSNorm(self.dim, eps=cfg.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.dim, eps=cfg.rms_norm_eps)

    def _qk(self, x, cos, sin):
        b, t, _ = x.shape
        qk = self.index_qk_proj(x)
        q = self.q_layernorm(qk[..., : self.heads * self.dim].reshape(b, t, self.heads, self.dim))
        return rope_first(q, cos.unsqueeze(2), sin.unsqueeze(2)), qk[..., self.heads * self.dim :]

    def _pool(self, grouped: torch.Tensor, cos, sin) -> torch.Tensor:
        """grouped [B, G, ratio, D] raw keys -> group keys [B, G, D]."""
        k = self.k_layernorm(grouped.float().mean(dim=2).to(grouped.dtype))
        return rope_first(k, cos, sin)

    def _select(self, q, gk, count, length: int) -> torch.Tensor:
        """q [B, M, heads, D], gk [B, G, D], count [M] tokens visible to each query (itself
        included) -> allowed keys [B, M, length] bool."""
        b, m = q.shape[:2]
        g = gk.shape[1]
        scores = torch.matmul(q.float(), gk.float().transpose(-1, -2).unsqueeze(1)).relu_().sum(dim=2) / math.sqrt(self.dim)
        complete = count // self.ratio
        valid = torch.arange(g, device=q.device)[None, :] < complete[:, None]
        scores = scores.masked_fill(~valid[None], -1.0)
        top, ind = scores.topk(min(self.group_budget, g), dim=-1)
        groups = torch.zeros(b, m, g, dtype=torch.bool, device=q.device).scatter_(2, ind, top >= 0)
        tokens = groups.repeat_interleave(self.ratio, dim=2)
        if tokens.shape[-1] < length:
            tokens = F.pad(tokens, (0, length - tokens.shape[-1]))
        keys = torch.arange(length, device=q.device)[None, :]
        tail = (keys >= (complete * self.ratio)[:, None]) & (keys < count[:, None])
        return tokens[..., :length] | tail[None]

    def prefill(self, x, cos, sin, cache: Optional[Qwen4LayerCache], need_mask: bool):
        b, t, _ = x.shape
        q, kraw = self._qk(x, cos, sin)
        g = t // self.ratio
        used = g * self.ratio
        gk = self._pool(kraw[:, :used].reshape(b, g, self.ratio, self.dim), cos[:, 0:used : self.ratio], sin[:, 0:used : self.ratio])
        if cache is not None:
            cache.ik[:, :t].copy_(kraw)
            cache.icos[:, :t].copy_(cos.expand(b, -1, -1))
            cache.isin[:, :t].copy_(sin.expand(b, -1, -1))
            cache.gk[:, :g].copy_(gk)
        if not need_mask:
            return None
        count = torch.arange(1, t + 1, device=x.device)
        return torch.cat([self._select(q[:, s : s + 1024], gk, count[s : s + 1024], t) for s in range(0, t, 1024)], dim=1)

    def decode(self, x, ctx: DecodeCtx, cache: Qwen4LayerCache) -> torch.Tensor:
        b, m, _ = x.shape
        q, kraw = self._qk(x, ctx.cos, ctx.sin)
        cache.ik.index_copy_(1, ctx.pos_idx, kraw)
        cache.icos.index_copy_(1, ctx.pos_idx, ctx.cos.expand(b, -1, -1))
        cache.isin.index_copy_(1, ctx.pos_idx, ctx.sin.expand(b, -1, -1))
        # re-pool the groups the new tokens fall in (several tokens of one group write
        # the same value)
        group = ctx.pos_idx // self.ratio
        first = group * self.ratio
        slots = (first[:, None] + torch.arange(self.ratio, device=x.device)[None, :]).reshape(-1)
        gk = self._pool(
            cache.ik.index_select(1, slots).view(b, m, self.ratio, self.dim),
            cache.icos.index_select(1, first), cache.isin.index_select(1, first),
        )
        cache.gk.index_copy_(1, group, gk)
        return self._select(q, cache.gk, ctx.qpos + 1, cache.k.shape[2])


def decode_attention_selected(q, k_cache, v_cache, allowed, scale):
    """decode_attention with an explicit key mask. allowed [B, M, L] bool."""
    b, hq, m, d = q.shape
    hk, length = k_cache.shape[1], k_cache.shape[2]
    g = hq // hk
    qg = q.reshape(b, hk, g, m, d).reshape(b * hk, g * m, d)
    scores = torch.bmm(qg, k_cache.reshape(b * hk, length, d).transpose(-1, -2), out_dtype=torch.float32)
    scores = scores.view(b, hk, g, m, length) * scale
    scores = scores.masked_fill(~allowed[:, None, None], float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(q.dtype).view(b * hk, g * m, length)
    out = torch.bmm(probs, v_cache.reshape(b * hk, length, d))
    return out.view(b, hk, g, m, d).reshape(b, hq, m, d)


class Qwen4Attention(GatedAttention):
    """Qwen3.5 gated attention + the sparse-attention indexer."""

    def __init__(self, cfg, layer_idx: int, use_indexer: bool = True):
        super().__init__(cfg, layer_idx)
        self.indexer = QSAIndexer(cfg)
        self.use_indexer = use_indexer
        # with this many tokens or fewer every causal key is selected
        self.full_len = cfg.indexer_budget + cfg.indexer_compress_ratio - 1

    def forward(self, x, cos, sin, cache: Optional[Qwen4LayerCache] = None, ctx: Optional[DecodeCtx] = None, start: int = 0):
        b, t, _ = x.shape
        q, k, v, gate = self._qkv(x, cos, sin)
        if ctx is None:
            if cache is not None:
                cache.k[:, :, start : start + t].copy_(k)
                cache.v[:, :, start : start + t].copy_(v)
            allowed = None
            if self.use_indexer:
                track = cache is not None and cache.gk is not None
                if track or t > self.full_len:
                    allowed = self.indexer.prefill(x, cos, sin, cache if track else None, t > self.full_len)
            if allowed is None:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=self.scaling)
            else:
                o = torch.cat([
                    F.scaled_dot_product_attention(
                        q[:, :, s : s + 2048], k, v, attn_mask=allowed[:, None, s : s + 2048], enable_gqa=True, scale=self.scaling
                    )
                    for s in range(0, t, 2048)
                ], dim=2)
        else:
            cache.k.index_copy_(2, ctx.pos_idx, k)
            cache.v.index_copy_(2, ctx.pos_idx, v)
            if self.use_indexer and cache.gk is not None:
                o = decode_attention_selected(q, cache.k, cache.v, self.indexer.decode(x, ctx, cache), self.scaling)
            else:
                o = decode_attention(q, cache.k, cache.v, ctx.qpos, self.scaling, ctx.min_key)
        o = o.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
        return self.o_proj(o)


# ------------------------------------------------------------------ MoE


class ExpertBank(nn.Module):
    """All routed experts of one block: gate_up_proj [E, 2I, H] (gate rows first) and
    down_proj [E, H, I]. Either float parameters or, after attach_quantized, packed W4A8
    codebook banks (rotated basis, int8 activations)."""

    def __init__(self, cfg):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.hidden = cfg.hidden_size
        self.inter = cfg.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.inter, self.hidden), requires_grad=False)
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden, self.inter), requires_grad=False)
        self.quantized = False
        self.rot_gu = self.rot_down = 0
        self.shared = None
        self._synced = None
        self.tap = None

    def attach_quantized(self, gate_up, down, codebook: torch.Tensor, rot_gu: int, rot_down: int):
        """gate_up / down: (codes int8 [E, N, K/2], group scales fp8 or uint8 [E, N, K/16],
        channel scales fp32 [E, N])."""
        self.gate_up_proj = None
        self.down_proj = None
        for name, (q, s, ch) in (("gu", gate_up), ("dn", down)):
            self.register_buffer(f"{name}_q", q.contiguous(), persistent=False)
            self.register_buffer(f"{name}_s", s.contiguous().view(torch.uint8), persistent=False)
            self.register_buffer(f"{name}_ch", ch.float().reshape(q.shape[0], q.shape[1]).contiguous(), persistent=False)
        self.register_buffer("codebook", codebook.float().reshape(-1).contiguous(), persistent=False)
        self.rot_gu, self.rot_down = int(rot_gu), int(rot_down)
        self.quantized = True

    def attach_shared(self, gate_proj, up_proj, down_proj) -> bool:
        """Append the block's shared expert as bank entry E (same W4A8 storage), so decode
        runs it as one more slot of the routed-expert kernels. The entry is a copy of the
        three linears' packed weights: sync_shared() refreshes it if they are requantized."""
        mods = (gate_proj, up_proj, down_proj)
        if not self.quantized or self.shared is not None:
            return False
        for m, rot in zip(mods, (self.rot_gu, self.rot_gu, self.rot_down)):
            if not isinstance(getattr(m, "ostris_quantizer", None), ConvRotW4A8Quantizer):
                return False
            if m.cw4_rot_size != rot or m.cw4_group_size != 16 or m.bias is not None:
                return False
            if not torch.equal(m.cw4_codebook.view(torch.float32), self.codebook):
                return False
        if gate_proj.out_features != self.inter or up_proj.out_features != self.inter:
            return False
        for name in ("gu_q", "gu_s", "gu_ch", "dn_q", "dn_s", "dn_ch"):
            t = getattr(self, name)
            setattr(self, name, torch.cat([t, torch.zeros_like(t[:1])], dim=0))
        self.shared = mods
        self.sync_shared()
        return True

    def _shared_versions(self):
        return tuple(t._version for m in self.shared for t in (m.cw4_qdata, m.cw4_srel, m.cw4_scales))

    def shared_current(self) -> bool:
        return self.shared is not None and self._synced == self._shared_versions()

    @torch.no_grad()
    def sync_shared(self):
        if self.shared is None or self.shared_current():
            return
        gp, up, dn = self.shared
        e = self.num_experts
        self.gu_q[e].copy_(torch.cat([gp.cw4_qdata, up.cw4_qdata], dim=0))
        self.gu_s[e].copy_(torch.cat([gp.cw4_srel, up.cw4_srel], dim=0))
        self.gu_ch[e].copy_(torch.cat([gp.cw4_scales.view(torch.float32), up.cw4_scales.view(torch.float32)], dim=0))
        self.dn_q[e].copy_(dn.cw4_qdata)
        self.dn_s[e].copy_(dn.cw4_srel)
        self.dn_ch[e].copy_(dn.cw4_scales.view(torch.float32))
        self._synced = self._shared_versions()

    def expert_weights(self, e: int):
        """Float (gate_up [2I, H], down [H, I]) of one expert in the original basis."""
        if not self.quantized:
            return self.gate_up_proj[e], self.down_proj[e]
        gu = rotate(bank_dequant(self.gu_q, self.gu_s, self.gu_ch, self.codebook, e), self.rot_gu)
        dn = rotate(bank_dequant(self.dn_q, self.dn_s, self.dn_ch, self.codebook, e), self.rot_down)
        return gu, dn

    def forward(self, x: torch.Tensor, idx: torch.Tensor, wt: torch.Tensor, act=None) -> torch.Tensor:
        """x [R, H], idx / wt [R, S]. act: the rows' rotated int8 activations (decode)."""
        if not self.quantized:
            return self._forward_float(x, idx, wt)
        gu = (self.gu_q, self.gu_s, self.gu_ch)
        dn = (self.dn_q, self.dn_s, self.dn_ch)
        if act is not None:
            return expert_decode(act[0], act[1], idx, wt, gu, dn, self.codebook, self.rot_down, x.dtype)
        if self.shared is not None:
            n = self.num_experts
            gu, dn = tuple(t[:n] for t in gu), tuple(t[:n] for t in dn)
        slots = idx.shape[1]
        flat = idx.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        token = torch.div(order, slots, rounding_mode="floor")
        offs = F.pad(torch.bincount(flat, minlength=self.num_experts).cumsum(0), (1, 0)).to(torch.int32)
        xs = rotate(x, self.rot_gu).index_select(0, token)
        h = grouped_w4a8_linear(xs, *gu, self.codebook, offs)
        h = rotate(swiglu(h[:, : self.inter], h[:, self.inter :]), self.rot_down)
        if self.tap is not None:
            # calibration: rows sorted by expert (gate_up inputs, down inputs, bounds, route weights)
            self.tap(xs, h, offs, wt.reshape(-1)[order])
        y = grouped_w4a8_linear(h, *dn, self.codebook, offs)
        # back to [R, S] order and a fixed-order sum (index_add_ is not deterministic)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
        y = y.index_select(0, inv).view(x.shape[0], slots, -1)
        return (y * wt.unsqueeze(-1).to(y.dtype)).sum(dim=1)

    def _forward_float(self, x, idx, wt):
        if x.shape[0] <= FLOAT_GATHER_ROWS:
            # decode: gather the routed experts (no host sync, CUDA-graph safe)
            sel = idx.long()
            h = torch.matmul(self.gate_up_proj[sel].to(x.dtype), x[:, None, :, None]).squeeze(-1)
            h = F.silu(h[..., : self.inter]) * h[..., self.inter :]
            y = torch.matmul(self.down_proj[sel].to(x.dtype), h.unsqueeze(-1)).squeeze(-1)
            return (y * wt.unsqueeze(-1).to(y.dtype)).sum(dim=1)
        # prefill / training: rows sorted by expert, one slice per expert (a single host
        # sync for the slice bounds), then back to [R, S] for a fixed-order sum
        slots = idx.shape[1]
        flat = idx.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        bounds = F.pad(torch.bincount(flat, minlength=self.num_experts).cumsum(0), (1, 0)).tolist()
        xs = x.index_select(0, torch.div(order, slots, rounding_mode="floor"))
        parts = []
        for e in range(self.num_experts):
            lo, hi = bounds[e], bounds[e + 1]
            if lo == hi:
                continue
            h = F.linear(xs[lo:hi], self.gate_up_proj[e].to(x.dtype))
            parts.append(F.linear(F.silu(h[:, : self.inter]) * h[:, self.inter :], self.down_proj[e].to(x.dtype)))
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
        y = torch.cat(parts, dim=0).index_select(0, inv).view(x.shape[0], slots, -1)
        return (y * wt.unsqueeze(-1).to(y.dtype)).sum(dim=1)


class SharedExpert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.shared_expert_intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.shared_expert_intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.shared_expert_intermediate_size, cfg.hidden_size, bias=False)


class SparseMoeBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.gate = Weight(cfg.num_experts, cfg.hidden_size)
        self.experts = ExpertBank(cfg)
        self.shared_expert = SharedExpert(cfg)
        self.shared_expert_gate = Weight(1, cfg.hidden_size)

    def _routing(self, x: torch.Tensor):
        """(expert ids [R, k], route weights [R, k], shared gate [R, 1], and on the decode
        kernel path the (ids, weights) with the shared expert as slot k). One GEMM (or one
        kernel) for the router logits and the shared-expert gate."""
        w = getattr(self, "_route_weight", None)
        if w is None or w.device != x.device or w.dtype != x.dtype:
            w = torch.cat([self.gate.weight, self.shared_expert_gate.weight], dim=0).to(x.dtype).contiguous()
            self._route_weight = w
        k = self.top_k
        if route_ok(x, w):
            idx, wt = route(x, w, k, self.norm_topk_prob)
            return idx[:, :k], wt[:, :k], wt[:, k:].to(x.dtype), (idx, wt)
        logits = F.linear(x, w)
        e = self.gate.weight.shape[0]
        idx, wt = router_topk(logits[:, :e], k, self.norm_topk_prob)
        return idx, wt, torch.sigmoid(logits[:, e:]), None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        idx, wt, shared_gate, slots = self._routing(x)
        se = self.shared_expert
        gp, up = se.gate_proj, se.up_proj
        bank = self.experts
        if bank.quantized and expert_decode_ok(x, x.shape[0]):
            if (
                FUSE_SHARED_EXPERT and slots is not None and bank.shared_current()
                and module_is_plain(gp) and module_is_plain(up) and module_is_plain(se.down_proj)
            ):
                # routed + shared experts in the two bank kernels
                act = _w4a8_act_quant_op(rotate(x, bank.rot_gu), 127)
                return bank(x, slots[0], slots[1], act=act).reshape(shape)
            q = getattr(gp, "ostris_quantizer", None)
            if (
                isinstance(q, ConvRotW4A8Quantizer)
                and isinstance(getattr(up, "ostris_quantizer", None), ConvRotW4A8Quantizer)
                and gp.cw4_rot_size == bank.rot_gu == up.cw4_rot_size
                and module_hooks_only(gp) and module_hooks_only(up)
                and q.gemv_ok(gp, x)
            ):
                # one rotate + int8 quant of the block input feeds the shared and routed experts
                act = q.prepare_act(gp, x)
                g = q.gemv_prepared(gp, *act, x.shape, x.dtype)
                u = q.gemv_prepared(up, *act, x.shape, x.dtype)
                if gp._forward_hooks:
                    g = apply_forward_hooks(gp, x, g)
                if up._forward_hooks:
                    u = apply_forward_hooks(up, x, u)
            else:
                act = _w4a8_act_quant_op(rotate(x, bank.rot_gu), 127)
                g, u = gp(x), up(x)
            routed = bank(x, idx, wt, act=act)
        else:
            g, u = w4a8_grouped_linear((gp, up), x)
            routed = bank(x, idx, wt)
        out = routed + shared_gate * se.down_proj(swiglu(g, u))
        return out.reshape(shape)


# ------------------------------------------------------------------ PLE


class NGramEmbedding(nn.Module):
    """Hashed n-gram embedding. Per token, each n-gram order (2..n) hashes the token and
    its predecessors into heads_per_ngram tables (prime sizes, one flat table with head
    offsets); the rows are concatenated. A predecessor beyond an EOS reads as EOS."""

    def __init__(self, cfg, embedding_dim: int, rows: int):
        super().__init__()
        self.ngram_size = cfg.ngram_size
        self.heads_per_ngram = cfg.heads_per_ngram
        heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        self.eos = cfg.eos_token_id
        self.register_buffer("layer_multipliers", torch.zeros(cfg.ngram_size, dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.ones(heads, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.zeros(heads, dtype=torch.long))
        self.ngram_embedding = nn.Embedding(rows, embedding_dim // heads)
        self.quantized = False
        # decode rows supplied by the generator [B, M, D] (table kept off the model device)
        self.feed: Optional[torch.Tensor] = None
        self._consts = {}

    def attach_quantized(self, q: torch.Tensor, scale: torch.Tensor):
        """int8 rows [N, D] with a per-row fp scale [N]. Plain attributes, not buffers:
        the table may live on another device than the model."""
        self.ngram_embedding = None
        self.table_q = q
        self.table_scale = scale.reshape(-1)
        self.quantized = True

    def hash_ids(self, hist: torch.Tensor) -> torch.Tensor:
        """hist [B, n-1 + T] (context then tokens) -> table rows [B, T, heads]."""
        n = self.ngram_size
        t = hist.shape[1] - (n - 1)
        shifted = [hist[:, n - 1 :]]
        broken = torch.zeros_like(shifted[0], dtype=torch.bool)
        for shift in range(1, n):
            if shift > 1:
                broken = broken | (shifted[-1] == self.eos)
            tok = hist[:, n - 1 - shift : n - 1 - shift + t]
            shifted.append(torch.where(broken, torch.full_like(tok, self.eos), tok))
        consts = self._consts.get(hist.device)
        if consts is None:
            consts = tuple(t.to(hist.device) for t in (self.layer_multipliers, self.ngram_heads_vocab_sizes, self.ngram_heads_offsets))
            self._consts[hist.device] = consts
        mult, head_sizes, head_offsets = consts
        mixed = shifted[0] * mult[0]
        blocks = []
        for order in range(2, n + 1):
            mixed = torch.bitwise_xor(mixed, shifted[order - 1] * mult[order - 1])
            a = (order - 2) * self.heads_per_ngram
            sizes = head_sizes[a : a + self.heads_per_ngram]
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes) + head_offsets[a : a + self.heads_per_ngram])
        return torch.cat(blocks, dim=-1)

    @property
    def table(self) -> torch.Tensor:
        return self.table_q if self.quantized else self.ngram_embedding.weight

    def lookup(self, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if not self.quantized:
            w = self.ngram_embedding.weight
            return F.embedding(ids.to(w.device), w).to(device=ids.device, dtype=dtype).flatten(-2)
        dev = self.table_q.device
        rows = ids.to(dev)
        out = F.embedding(rows, self.table_q).to(device=ids.device, dtype=dtype)
        scale = self.table_scale[rows].to(device=ids.device, dtype=dtype)
        return (out * scale.unsqueeze(-1)).flatten(-2)

    def forward(self, tokens: torch.Tensor, dtype: torch.dtype, cache: Optional[Qwen4LayerCache] = None, ctx: Optional[DecodeCtx] = None):
        n = self.ngram_size
        if ctx is not None and self.feed is not None:
            return self.feed[:, : tokens.shape[1]]
        if ctx is None:
            prev = torch.full((tokens.shape[0], n - 1), self.eos, device=tokens.device, dtype=torch.long)
        else:
            prev = cache.ple_ctx
        hist = torch.cat([prev, tokens.long()], dim=1)
        if cache is not None:
            if ctx is None or ctx.commit:
                cache.ple_ctx.copy_(hist[:, -(n - 1) :])
            else:
                cache.ple_spec = (hist, None)
        return self.lookup(self.hash_ids(hist), dtype)


class PLELayer(nn.Module):
    """Per-layer n-gram embedding injected into every hyper stream: one value and one key
    per stream from the n-gram embedding, each stream gates the value by its key . normed
    stream, then a dilated causal depthwise conv adds local context."""

    def __init__(self, cfg, rows: int):
        super().__init__()
        self.hidden = cfg.hidden_size
        self.hc = cfg.hc_count
        wide = self.hidden * self.hc
        self.ple_embedding = NGramEmbedding(cfg, cfg.ple_embed_dim, rows)
        self.kernel = cfg.ple_conv_kernel_size
        self.dilation = cfg.ngram_size
        self.state_len = (self.kernel - 1) * self.dilation
        self.key_proj = nn.Linear(cfg.ple_embed_dim, wide, bias=False)
        self.value_proj = nn.Linear(cfg.ple_embed_dim, self.hidden, bias=False)
        self.norm_key = GroupRMSNorm(wide, self.hc, eps=cfg.rms_norm_eps)
        self.norm_query = GroupRMSNorm(wide, self.hc, eps=cfg.rms_norm_eps)
        self.norm_conv = GroupRMSNorm(wide, self.hc, eps=cfg.rms_norm_eps)
        self.conv1d = nn.Conv1d(wide, wide, kernel_size=self.kernel, groups=wide, dilation=self.dilation, bias=False)

    def _conv(self, x: torch.Tensor, cache: Optional[Qwen4LayerCache], ctx: Optional[DecodeCtx]) -> torch.Tensor:
        t = x.shape[1]
        xt = x.transpose(1, 2)
        w = self.conv1d.weight.to(x.dtype)
        if ctx is None:
            if cache is not None:
                cache.ple_conv.copy_(F.pad(xt, (max(self.state_len - t, 0), 0))[:, :, -self.state_len :])
            out = F.conv1d(xt, w, None, padding=self.state_len, dilation=self.dilation, groups=xt.shape[1])[:, :, :t]
            return F.silu(out).transpose(1, 2)
        full = torch.cat([cache.ple_conv, xt], dim=-1)
        out = full[:, :, 0:t] * w[:, 0, 0].view(1, -1, 1)
        for j in range(1, self.kernel):
            out = out + full[:, :, j * self.dilation : j * self.dilation + t] * w[:, 0, j].view(1, -1, 1)
        if ctx.commit:
            cache.ple_conv.copy_(full[:, :, -self.state_len :])
        else:
            cache.ple_spec = (cache.ple_spec[0] if cache.ple_spec is not None else None, full)
        return F.silu(out).transpose(1, 2)

    def forward(self, h: torch.Tensor, tokens: torch.Tensor, cache: Optional[Qwen4LayerCache] = None, ctx: Optional[DecodeCtx] = None):
        emb = self.ple_embedding(tokens, h.dtype, cache, ctx)
        key, value = w4a8_grouped_linear((self.key_proj, self.value_proj), emb)
        key = self.norm_key(key).unflatten(-1, (self.hc, self.hidden))
        query = self.norm_query(h).unflatten(-1, (self.hc, self.hidden))
        gate = (key.float() * query.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate).to(value.dtype) * value.unsqueeze(-2)).flatten(-2)
        return gated + self._conv(self.norm_conv(gated), cache, ctx)

    def commit_speculative(self, cache: Qwen4LayerCache, accepted: torch.Tensor):
        hist, full = cache.ple_spec
        first = accepted.view(1) + 1
        if hist is not None:
            cache.ple_ctx.copy_(hist.index_select(1, first + torch.arange(cache.ple_ctx.shape[1], device=hist.device)))
        cache.ple_conv.copy_(full.index_select(-1, first + torch.arange(self.state_len, device=full.device)))
        cache.ple_spec = None


# ------------------------------------------------------------------ layer / text model


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_idx: int, layer_type: Optional[str] = None, ple_rows: int = 0, use_indexer: bool = True):
        super().__init__()
        self.layer_type = layer_type or cfg.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(cfg, layer_idx)
        else:
            self.self_attn = Qwen4Attention(cfg, layer_idx, use_indexer=use_indexer)
        self.mlp = SparseMoeBlock(cfg)
        self.ple = PLELayer(cfg, ple_rows) if ple_rows > 0 else None
        self.attn_hyper_connection = GatedResidual(cfg)
        self.mlp_hyper_connection = GatedResidual(cfg)

    def forward(self, h, py, pinj, cos, sin, cache=None, ctx=None, start: int = 0, tokens=None):
        """h: hyper stream [B, T, hc * H]. (py, pinj): the previous block's output and
        injection weights, not yet written to the stream; the write is fused into this
        layer's first norm. Returns (h, y, inj) the same way."""
        pending = (py, pinj) if py is not None else None
        if self.ple is not None:
            if pending is not None:
                h = apply_pending(h, pending)
                pending = None
            h = h + self.ple(h, tokens, cache, ctx)
        h, x, inj = self.attn_hyper_connection.read(h, pending)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, cache, ctx)
        else:
            x = self.self_attn(x, cos, sin, cache, ctx, start)
        h, x, inj2 = self.mlp_hyper_connection.read(h, (x, inj))
        return h, self.mlp(x), inj2


def ple_rows_for(cfg, layer_idx: int) -> int:
    """Padded row count of a PLE layer's n-gram table (0: no PLE on this layer)."""
    if (layer_idx + 1) not in cfg.ple_layer_ids:
        return 0
    rows = getattr(cfg, "ple_rows", None)
    if rows:
        return int(rows[cfg.ple_layer_ids.index(layer_idx + 1)])
    raise ValueError("config needs ple_rows (the n-gram table row count per PLE layer, read from the checkpoint)")


class Qwen4TextModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([
            Qwen4DecoderLayer(cfg, i, ple_rows=ple_rows_for(cfg, i)) for i in range(cfg.num_hidden_layers)
        ])
        self.hyper_connection_mixer = GatedResidual(cfg, use_combine=False)
        rp = cfg.rope_parameters
        self.rotary = InterleavedMRope(
            int(cfg.head_dim * rp.get("partial_rotary_factor", 1.0)), rp["rope_theta"], rp.get("mrope_section", [11, 11, 10])
        )
        self.gradient_checkpointing = False

    def forward(self, inputs_embeds, cos, sin, tokens=None, cache: Optional[Qwen4Cache] = None, ctx: Optional[DecodeCtx] = None, start: int = 0):
        """Returns (hidden [B, T, H] fed to lm_head, hyper stream [B, T, hc * H] before the
        final mix: what the MTP head conditions on)."""
        h = inputs_embeds.repeat(1, 1, self.config.hc_count)
        py = pinj = None
        for i, layer in enumerate(self.layers):
            lc = cache.layers[i] if cache is not None else None
            if self.gradient_checkpointing and torch.is_grad_enabled():
                h, py, pinj = torch.utils.checkpoint.checkpoint(layer, h, py, pinj, cos, sin, lc, ctx, start, tokens, use_reentrant=False)
            else:
                h, py, pinj = layer(h, py, pinj, cos, sin, lc, ctx, start, tokens)
        h, out, _ = self.hyper_connection_mixer.read(h, (py, pinj))
        return out, h

    def commit_speculative(self, cache: Qwen4Cache, keep: torch.Tensor, accepted: torch.Tensor):
        for i, layer in enumerate(self.layers):
            if layer.ple is not None:
                layer.ple.commit_speculative(cache.layers[i], accepted)
            if layer.layer_type == "linear_attention":
                layer.linear_attn.commit_speculative(cache.layers[i], keep, accepted)


class Qwen4MTP(nn.Module):
    """Draft head. Input per position p: fc_embedding(norm(embed(token_p))) broadcast over
    the streams + fc_hidden(norm(hyper stream of position p-1)) per stream, through one
    attention block with its own KV cache, then its own final mix -> the shared lm_head.
    A chained draft conditions on this head's own pre-mix stream."""

    def __init__(self, cfg):
        super().__init__()
        self.hc = cfg.hc_count
        self.hidden = cfg.hidden_size
        self.fc_embedding = Weight(cfg.hidden_size, cfg.hidden_size)
        self.fc_hidden = Weight(cfg.hidden_size, cfg.hidden_size)
        self.pre_fc_norm_embedding = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(cfg.hc_count * cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = nn.ModuleList([Qwen4DecoderLayer(cfg, 0, layer_type="full_attention", use_indexer=False)])
        self.hyper_connection_mixer = GatedResidual(cfg, use_combine=False)

    def forward(self, embeds, hyper, cos, sin, cache: Qwen4LayerCache, ctx: Optional[DecodeCtx] = None, start: int = 0):
        e = self.fc_embedding(self.pre_fc_norm_embedding(embeds))
        hh = self.fc_hidden(self.pre_fc_norm_hidden(hyper).unflatten(-1, (self.hc, self.hidden)))
        x = (e.unsqueeze(-2) + hh).flatten(-2)
        h, py, pinj = self.layers[0](x, None, None, cos, sin, cache, ctx, start)
        h, out, _ = self.hyper_connection_mixer.read(h, (py, pinj))
        return out, h


class Qwen4Inner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.visual = Qwen3_5VisionModel._from_config(config.vision_config)
        self.language_model = Qwen4TextModel(config.text_config)


class Qwen4ForConditionalGeneration(nn.Module):
    def __init__(self, config, with_mtp: bool = True):
        super().__init__()
        self.config = config
        self.model = Qwen4Inner(config)
        tc = config.text_config
        self.lm_head = nn.Linear(tc.hidden_size, tc.vocab_size, bias=False)
        self.mtp = Qwen4MTP(tc) if with_mtp else None
        self.generator: Optional["Qwen4Generator"] = None

    @property
    def text_config(self):
        return self.config.text_config

    @property
    def device(self):
        return self.model.language_model.hyper_connection_mixer.hc_norm.weight.device

    @property
    def dtype(self):
        return self.model.language_model.hyper_connection_mixer.hc_norm.weight.dtype

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    # same vision tower, placeholder layout and 3-axis positions as Qwen3.5
    get_image_features = Qwen38ForConditionalGeneration.get_image_features
    get_rope_index = Qwen38ForConditionalGeneration.get_rope_index

    def forward_hidden(self, inputs_embeds, position_ids, input_ids, cache: Optional[Qwen4Cache] = None):
        """Hidden states [B, T, H] for a full sequence (prefill or training). input_ids
        [B, T]: the token ids (media placeholders included) the n-gram embedding hashes."""
        lm = self.model.language_model
        cos, sin = lm.rotary(position_ids, inputs_embeds.dtype)
        return lm(inputs_embeds, cos, sin, tokens=input_ids, cache=cache)[0]

    def enable_gradient_checkpointing(self):
        self.model.language_model.gradient_checkpointing = True


# ------------------------------------------------------------------ generation


class Qwen4Generator(Qwen38Generator):
    """Qwen38Generator's loop (static caches, CUDA-graph steps, MTP speculative decode)
    on the Qwen4 stack: the step also carries the token ids (n-gram embedding) and the
    draft head conditions on the pre-mix hyper stream.

    An n-gram table kept off the model device (CPU RAM on a small GPU) cannot be read
    inside a captured graph: the generator then looks the rows up between graph launches
    and feeds them through NGramEmbedding.feed (one host sync per step; an MTP step
    becomes a draft graph and a verify graph)."""

    def __init__(self, model: Qwen4ForConditionalGeneration, use_cuda_graph: bool = True):
        self.model = model
        self.cfg = model.text_config
        self.use_cuda_graph = use_cuda_graph
        self.cache: Optional[Qwen4Cache] = None
        self.mtp_cache: Optional[Qwen4Cache] = None
        self.max_len = 0
        self.graphs = {}
        self.dtype = model.dtype
        self.device = model.device
        self.rope_table = None
        self.last_stats = {}
        cfg = self.cfg
        self.full_len = cfg.indexer_budget + cfg.indexer_compress_ratio - 1
        self.tables = [m for m in model.modules() if isinstance(m, NGramEmbedding)]
        self.banks = [m for m in model.modules() if isinstance(m, ExpertBank)]

    @property
    def host_tables(self) -> bool:
        return any(t.table.device != self.device for t in self.tables)

    def _ensure(self, max_len: int, batch: int = 1):
        if self.cache is not None and self.max_len >= max_len and self.cache.batch == batch:
            return
        self.graphs = {}
        self.max_len = max_len
        cfg = self.cfg
        self.cache = Qwen4Cache(cfg, batch, max_len, self.device, self.dtype, indexer=max_len > self.full_len)
        if self.model.mtp is not None:
            self.mtp_cache = Qwen4Cache(
                cfg, batch, max_len, self.device, self.dtype, layer_types=["full_attention"], with_linear=False, ple=False,
            )
        self.rope_table = self.model.model.language_model.rotary.table(max_len + 64, self.dtype)
        self.rope_delta = torch.zeros(1, dtype=torch.long, device=self.device)
        self.nt_buf = torch.zeros(batch, 1, dtype=torch.long, device=self.device)
        self.h_buf = torch.zeros(batch, 1, cfg.hc_count * cfg.hidden_size, dtype=self.dtype, device=self.device)
        self.out_buf = torch.zeros(1 + 16, dtype=torch.long, device=self.device)
        self.draft_buf = torch.zeros(batch, 16, dtype=torch.long, device=self.device)
        # host-fed n-gram rows: fixed storage, the decode graphs keep its address
        self.feed_bufs = [
            torch.zeros(batch, 17, t.table.shape[1] * t.ngram_heads_offsets.shape[0], dtype=self.dtype, device=self.device)
            for t in self.tables
        ]

    # ---------------- step bodies (graph-capturable: no host syncs)

    def _plain_step(self):
        cache = self.cache
        pos = cache.pos
        ctx = DecodeCtx(pos_idx=pos, qpos=pos, cos=None, sin=None, commit=True)
        ctx.cos, ctx.sin = self._cos_sin(pos)
        hidden, hyper = self.model.model.language_model(
            self._embed(self.nt_buf), ctx.cos, ctx.sin, tokens=self.nt_buf, cache=cache, ctx=ctx
        )
        nt = self._lm_head_argmax(hidden[:, -1:])
        self.out_buf[0].fill_(0)
        self.out_buf[1].copy_(nt.view(-1)[0])
        self.nt_buf.copy_(nt)
        self.h_buf.copy_(hyper[:, -1:])
        pos.add_(1)

    def _mtp_draft(self, depth: int):
        """depth chained drafts from the last token and its stream -> draft_buf[:, :depth]."""
        model, mtp_cache = self.model, self.mtp_cache
        pos = self.cache.pos
        tok_in, hid_in = self.nt_buf, self.h_buf
        for k in range(depth):
            p = pos + k
            ctx = DecodeCtx(pos_idx=p, qpos=p, cos=None, sin=None, min_key=1)
            ctx.cos, ctx.sin = self._cos_sin(p)
            out, hid_in = model.mtp(self._embed(tok_in), hid_in, ctx.cos, ctx.sin, mtp_cache.layers[0], ctx)
            tok_in = self._lm_head_argmax(out)
            self.draft_buf[:, k : k + 1].copy_(tok_in)

    def _mtp_verify(self, depth: int):
        """Main model over [last token, drafts]; commits the accepted prefix."""
        model, cache, mtp_cache = self.model, self.cache, self.mtp_cache
        lm = model.model.language_model
        pos = cache.pos
        ar = torch.arange(depth + 1, device=self.device)
        drafts = self.draft_buf[:, :depth]
        tokens = torch.cat([self.nt_buf, drafts], dim=1)  # [B, D+1]
        positions = pos + ar
        ctx = DecodeCtx(pos_idx=positions, qpos=positions, cos=None, sin=None, commit=False)
        ctx.cos, ctx.sin = self._cos_sin(positions)
        embeds = self._embed(tokens)
        hidden, hyper = lm(embeds, ctx.cos, ctx.sin, tokens=tokens, cache=cache, ctx=ctx)
        pred = self._lm_head_argmax(hidden)  # [B, D+1]
        match = (pred[:, :depth] == drafts).long()
        accepted = match.cumprod(dim=1).sum(dim=1)[0]  # scalar in [0, D]
        keep = (ar <= accepted).long()
        lm.commit_speculative(cache, keep, accepted)
        # refresh the draft cache from the verified streams: pair (token_p, stream_{p-1})
        prev_hyper = torch.cat([self.h_buf, hyper[:, :depth]], dim=1)
        rctx = DecodeCtx(pos_idx=positions, qpos=positions, cos=ctx.cos, sin=ctx.sin, min_key=1)
        model.mtp(embeds, prev_hyper, rctx.cos, rctx.sin, mtp_cache.layers[0], rctx)
        drafts_ext = torch.cat([drafts, pred[:, -1:]], dim=1)[0]
        committed = torch.where(ar < accepted, drafts_ext, pred[0])
        self.out_buf[0].copy_(accepted)
        self.out_buf[1 : depth + 2].copy_(committed)
        a_idx = accepted.view(1, 1)
        self.nt_buf.copy_(pred.gather(1, a_idx))
        self.h_buf.copy_(hyper.gather(1, a_idx.view(1, 1, 1).expand(1, 1, hyper.shape[-1])))
        pos.add_(accepted + 1)

    def _mtp_step(self, depth: int):
        self._mtp_draft(depth)
        self._mtp_verify(depth)

    # ---------------- graphs

    def _capture(self, name: tuple, fn):
        """fn itself (eager) or a replay of its CUDA graph (two alternating instances, as
        in Qwen38Generator._get_step)."""
        if not self.use_cuda_graph:
            return fn
        key = name + (self._adapter_signature(),)
        if key not in self.graphs:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            saved = self._snapshot_state()
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn()
                    self._restore_state(saved)
            torch.cuda.current_stream().wait_stream(s)
            graphs = []
            for _ in range(2):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                self._restore_state(saved)
                graphs.append(g)
            self.graphs[key] = graphs
        graphs = self.graphs[key]
        state = {"i": 0}

        def replay():
            graphs[state["i"]].replay()
            state["i"] ^= 1

        return replay

    def _get_step(self, depth: int):
        if depth > 0:
            return self._capture(("mtp", depth), lambda: self._mtp_step(depth))
        return self._capture(("plain",), self._plain_step)

    def _snapshot_state(self):
        c = self.cache
        snap = {"pos": c.pos.clone(), "nt": self.nt_buf.clone(), "h": self.h_buf.clone(), "layers": []}
        for lc in c.layers:
            snap["layers"].append(tuple(t.clone() if t is not None else None for t in (lc.conv, lc.rec, lc.ple_conv, lc.ple_ctx)))
        snap["mtp_pos"] = self.mtp_cache.pos.clone() if self.mtp_cache is not None else None
        return snap

    def _restore_state(self, snap):
        c = self.cache
        c.pos.copy_(snap["pos"])
        self.nt_buf.copy_(snap["nt"])
        self.h_buf.copy_(snap["h"])
        for lc, saved in zip(c.layers, snap["layers"]):
            for t, s in zip((lc.conv, lc.rec, lc.ple_conv, lc.ple_ctx), saved):
                if s is not None:
                    t.copy_(s)
        if self.mtp_cache is not None and snap["mtp_pos"] is not None:
            self.mtp_cache.pos.copy_(snap["mtp_pos"])

    # ---------------- prefill + loop

    @torch.no_grad()
    def generate(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        rope_delta: int,
        max_new_tokens: int,
        eos_ids,
        mtp_depth: int = 0,
        progress=None,
    ) -> List[int]:
        """inputs_embeds [1, T, H] (media already scattered in), input_ids [1, T],
        position_ids [3, 1, T]. Returns the generated token ids (eos included)."""
        model = self.model
        b, t, _ = inputs_embeds.shape
        if b != 1:
            raise ValueError("Qwen4Generator decodes one sequence at a time")
        if mtp_depth > 0 and model.mtp is None:
            mtp_depth = 0
        need = t + max_new_tokens + mtp_depth + 2
        if self.cache is None or self.max_len < need:
            # 2048 keeps the sparse-attention indexer out of the decode graph (every key
            # is selected below indexer_budget + 3 tokens); longer budgets grow in 1024s
            self._ensure(2048 if need <= 2048 else -(-need // 1024) * 1024)
        cache, mtp_cache = self.cache, self.mtp_cache
        cache.reset()
        if mtp_cache is not None:
            mtp_cache.reset()
        self.rope_delta.fill_(rope_delta)
        eos = set(int(e) for e in eos_ids)
        host = self.host_tables
        for table in self.tables:
            table.feed = None
        for bank in self.banks:
            bank.sync_shared()

        lm = model.model.language_model
        cos, sin = lm.rotary(position_ids, inputs_embeds.dtype)
        hidden, hyper = lm(inputs_embeds, cos, sin, tokens=input_ids, cache=cache)
        nt = self._lm_head_argmax(hidden[:, -1:])
        cache.pos.fill_(t)
        if mtp_depth > 0:
            # draft cache over the prompt: slot p = (input_p, stream_{p-1}), p = 1..T-1
            model.mtp(inputs_embeds[:, 1:], hyper[:, :-1], cos[:, 1:], sin[:, 1:], mtp_cache.layers[0], None, start=1)
        self.nt_buf.copy_(nt)
        self.h_buf.copy_(hyper[:, -1:])
        del hidden, hyper
        out = [int(nt.item())]
        if out[-1] in eos:
            return out
        if host:
            try:
                return self._loop_host(out, input_ids, max_new_tokens, eos, mtp_depth, progress)
            finally:
                for table in self.tables:
                    table.feed = None
        return self._loop(out, max_new_tokens, eos, mtp_depth, progress)

    def _loop(self, out, max_new_tokens, eos, mtp_depth, progress):
        """Pipelined exactly like Qwen38Generator.generate: step k+1 is queued before
        step k's result is read."""
        step = self._get_step(mtp_depth)
        n_steps = 0
        n_accepted = 0
        host = [torch.empty_like(self.out_buf, device="cpu", pin_memory=True) for _ in range(2)]
        events = [torch.cuda.Event(), torch.cuda.Event()]
        slot = 0
        step()
        host[slot].copy_(self.out_buf, non_blocking=True)
        events[slot].record()
        done = False
        while not done:
            nxt = slot ^ 1
            step()
            host[nxt].copy_(self.out_buf, non_blocking=True)
            events[nxt].record()
            events[slot].synchronize()
            res = host[slot].tolist()
            n_steps += 1
            if mtp_depth > 0:
                a = res[0]
                n_accepted += a
                new = res[1 : a + 2]
            else:
                new = res[1:2]
            for tok in new:
                out.append(tok)
                if tok in eos or len(out) >= max_new_tokens:
                    done = True
                    break
            if progress is not None:
                progress(len(out))
            slot = nxt
        torch.cuda.current_stream().synchronize()
        self.last_stats = {"steps": n_steps, "tokens": len(out), "accepted_drafts": n_accepted}
        return out

    def _loop_host(self, out, input_ids, max_new_tokens, eos, mtp_depth, progress):
        """Decode with the n-gram rows looked up on the host between graph launches."""
        tables = self.tables
        n = self.cfg.ngram_size
        hist = [self.cfg.eos_token_id] * (n - 1) + input_ids[0].tolist()
        for table, buf in zip(tables, self.feed_bufs):
            table.feed = buf

        def feed(tokens):
            for table in tables:
                dev = table.table.device
                ids = table.hash_ids(torch.tensor([hist[-(n - 1) :] + tokens], dtype=torch.long, device=dev))
                table.feed[:, : len(tokens)].copy_(table.lookup(ids, self.dtype))

        if mtp_depth > 0:
            draft = self._capture(("mtp_draft", mtp_depth), lambda: self._mtp_draft(mtp_depth))
            verify = self._capture(("mtp_verify", mtp_depth), lambda: self._mtp_verify(mtp_depth))
        else:
            step = self._capture(("plain_host",), self._plain_step)
        n_steps = 0
        n_accepted = 0
        nt = out[-1]
        done = False
        while not done:
            if mtp_depth > 0:
                draft()
                feed([nt] + self.draft_buf[0, :mtp_depth].tolist())
                verify()
                res = self.out_buf.tolist()
                a = res[0]
                n_accepted += a
                new = res[1 : a + 2]
            else:
                feed([nt])
                step()
                new = self.out_buf.tolist()[1:2]
            n_steps += 1
            # inputs consumed by this step: the last token and the accepted drafts
            hist.extend([nt] + new[:-1])
            nt = new[-1]
            for tok in new:
                out.append(tok)
                if tok in eos or len(out) >= max_new_tokens:
                    done = True
                    break
            if progress is not None:
                progress(len(out))
        self.last_stats = {"steps": n_steps, "tokens": len(out), "accepted_drafts": n_accepted}
        return out
