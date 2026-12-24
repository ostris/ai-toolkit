"""Muse Glimmer 1.5 (30B VLM) built for throughput.

Parameter names mirror the HF checkpoint (model.language_model.*, model.vision_tower.*,
model.vision_adapter.*, model.vision_projection, lm_head) and ComfyUI's bundled drafter
(dflash.*), so the ComfyUI / HF files load 1:1 and LoRA keys stay standard.

Text stack: sandwich-normed gated attention (32 query heads on 2 key/value heads) and
SwiGLU. Three of every four layers see a 2048 token sliding window with RoPE, the fourth
sees everything and has no position encoding. Positions are plain token indices, media
included, so a token's cache slot is its position.

Decode: static KV caches with a device-side position, so a step is a fixed graph that
CUDA-graph replays. With the DFlash2 drafter a step drafts D tokens in one pass, verifies
D+1 in one pass and keeps the verified prefix. The windowed layers mask the full-length
cache instead of using a ring, so dropping rejected tokens is only moving the position.

DFlash2 drafter math adapted from DFlash, Copyright (c) 2026 Z Lab (MIT License), after
ComfyUI's comfy/text_encoders/dflash.py. Vision tower after transformers' muse_glimmer
(Apache 2.0) with the 1.5 changes: row-major position embeddings, pooled video frames.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from toolkit.util.convrot_w4a8_quant import w4a8_grouped_linear

from .muse_glimmer_kernels import sandwich_norm
from .qwen38_kernels import add_rmsnorm, rmsnorm, swiglu
from .qwen38_model import Qwen38Generator, rotate_half


@dataclass
class MuseTextConfig:
    hidden_size: int = 6656
    intermediate_size: int = 19968
    vocab_size: int = 202048
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    sliding_window: int = 2048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    rope_theta: float = 500000.0
    pad_token_id: int = 200018


@dataclass
class MuseVisionConfig:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 50
    num_attention_heads: int = 16
    patch_size: int = 14
    temporal_patch_size: int = 2
    merge_size: int = 2
    pos_grid: int = 32
    rope_theta: float = 10000.0
    projector_hidden_size: int = 4096
    # video frames are averaged over pool x pool patches (video_compression_ratio 4)
    video_pool: int = 2


@dataclass
class DFlashConfig:
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 19968
    sliding_window: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: tuple = (1, 13, 25, 37, 49)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16


# ------------------------------------------------------------------ norms / rope


class CenteredRMSNorm(nn.Module):
    """RMSNorm scaled by (1 + weight), fp32 math."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        return rmsnorm(x, self.weight, self.eps, add_one=True)


class ScaledRMSNorm(nn.Module):
    """RMSNorm scaled by weight, fp32 math."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return rmsnorm(x, self.weight, self.eps, add_one=False)


def unit_rms(x: torch.Tensor, eps: float, scale: float = 1.0) -> torch.Tensor:
    """Weightless RMSNorm, then a constant scale."""
    xf = x.float()
    out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)
    return out * scale if scale != 1.0 else out


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float):
    """positions [T] -> cos, sin [T, head_dim], fp32."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    freqs = positions.float()[:, None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """x [B, H, T, D], cos / sin [T, D]."""
    return (x * cos + rotate_half(x) * sin).to(x.dtype)


# ------------------------------------------------------------------ caches


class KVCache:
    def __init__(self, batch, heads, max_len, head_dim, device, dtype):
        self.k = torch.zeros(batch, heads, max_len, head_dim, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)

    def write(self, slots: torch.Tensor, k, v):
        self.k.index_copy_(2, slots, k)
        self.v.index_copy_(2, slots, v)


@dataclass
class DecodeCtx:
    """Where the M new tokens of a decode step live, shared by every layer."""

    slots: torch.Tensor  # [M] int64 device
    blocked_full: torch.Tensor  # [M, L] cache slots a query must not see
    blocked_window: torch.Tensor


def cached_attention(q, k, v, blocked, scale: float):
    """GQA attention of M queries on a whole static cache. q [B, Hq, M, D], k / v
    [B, Hk, L, D], blocked [M, L]. Scores in fp32 straight from the bf16 GEMM."""
    b, hq, m, d = q.shape
    hk, length = k.shape[1], k.shape[2]
    g = hq // hk
    qg = q.reshape(b * hk, g * m, d)
    kt = k.reshape(b * hk, length, d).transpose(-1, -2)
    # only CUDA accumulates a bf16 product into an fp32 output
    scores = torch.bmm(qg, kt, out_dtype=torch.float32) if q.is_cuda else torch.bmm(qg.float(), kt.float())
    scores = scores.view(b * hk, g, m, length) * scale
    probs = scores.masked_fill_(blocked, float("-inf")).softmax(dim=-1).to(q.dtype)
    out = torch.bmm(probs.view(b * hk, g * m, length), v.reshape(b * hk, length, d))
    return out.view(b, hq, m, d)


# ------------------------------------------------------------------ text stack


class MuseAttention(nn.Module):
    def __init__(self, cfg: MuseTextConfig, layer_idx: int):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.scaling = cfg.head_dim**-0.5
        self.eps = cfg.rms_norm_eps
        self.qk_scale = cfg.qk_scale_factor
        # every 4th layer attends to everything and has no RoPE
        self.window = cfg.sliding_window if layer_idx % 4 != 3 else None
        inner = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, inner, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.gate_proj = nn.Linear(cfg.hidden_size, inner, bias=False)
        self.o_proj = nn.Linear(inner, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, cache: Optional[KVCache] = None, ctx: Optional[DecodeCtx] = None, window_mask=None):
        b, t, _ = x.shape
        q, k, v, gate = w4a8_grouped_linear((self.q_proj, self.k_proj, self.v_proj, self.gate_proj), x)
        q = unit_rms(q.view(b, t, self.num_heads, self.head_dim), self.eps, self.qk_scale).transpose(1, 2)
        k = unit_rms(k.view(b, t, self.num_kv_heads, self.head_dim), self.eps).transpose(1, 2)
        v = v.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.window is not None:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if ctx is None:
            if cache is not None:
                cache.k[:, :, :t].copy_(k)
                cache.v[:, :, :t].copy_(v)
            mask = window_mask if self.window is not None else None
            o = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=True, scale=self.scaling
            )
        else:
            cache.write(ctx.slots, k, v)
            blocked = ctx.blocked_full if self.window is None else ctx.blocked_window
            o = cached_attention(q, cache.k, cache.v, blocked, self.scaling)
        o = o.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
        return self.o_proj(o)


class MuseMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        gate, up = w4a8_grouped_linear((self.gate_proj, self.up_proj), x)
        return self.down_proj(swiglu(gate, up))


class MuseDecoderLayer(nn.Module):
    def __init__(self, cfg: MuseTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = MuseAttention(cfg, layer_idx)
        self.mlp = MuseMLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = CenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(cfg.hidden_size, cfg.post_norm_eps)
        self.pre_feedforward_layernorm = CenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_feedforward_layernorm = CenteredRMSNorm(cfg.hidden_size, cfg.post_norm_eps)

    def forward(self, h, cos, sin, cache=None, ctx=None, window_mask=None):
        x = self.self_attn(self.input_layernorm(h), cos, sin, cache, ctx, window_mask)
        h, x = sandwich_norm(h, x, self.post_attention_layernorm, self.pre_feedforward_layernorm)
        return h + self.post_feedforward_layernorm(self.mlp(x))


class MuseGlimmerTextModel(nn.Module):
    def __init__(self, cfg: MuseTextConfig):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([MuseDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = ScaledRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.gradient_checkpointing = False

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return unit_rms(self.embed_tokens(ids).to(self.norm.weight.dtype), self.config.rms_norm_eps)

    def forward(self, h, cos, sin, caches: Optional[List[KVCache]] = None, ctx: Optional[DecodeCtx] = None, taps=()):
        """Post-norm hidden states, and the outputs of the `taps` layers joined on the
        channel dim (None without taps)."""
        t = h.shape[1]
        window_mask = None
        if ctx is None and t > self.config.sliding_window:
            pos = torch.arange(t, device=h.device)
            behind = pos[:, None] - pos[None, :]
            window_mask = (behind >= 0) & (behind < self.config.sliding_window)
        tapped = []
        for i, layer in enumerate(self.layers):
            cache = caches[i] if caches is not None else None
            if self.gradient_checkpointing and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(layer, h, cos, sin, cache, ctx, window_mask, use_reentrant=False)
            else:
                h = layer(h, cos, sin, cache, ctx, window_mask)
            if i in taps:
                tapped.append(h)
        return self.norm(h), torch.cat(tapped, dim=-1) if tapped else None


# ------------------------------------------------------------------ DFlash2 drafter


class DynamicConv(nn.Module):
    """Causal grouped conv around a sublayer, its kernels a learned base plus a per token part."""

    def __init__(self, cfg: DFlashConfig, hidden: int):
        super().__init__()
        self.group = cfg.conv_group_size
        self.taps = cfg.conv_kernel_size
        self.base_kernel = nn.Parameter(torch.zeros(2, self.taps, hidden))
        self.kernel_projection = nn.Linear(hidden, 2 * self.taps * hidden // self.group, bias=False)

    def convolve(self, x, dynamic, side: int):
        blocks = x.unflatten(-1, (-1, self.group))
        base = self.base_kernel[side].unflatten(-1, (-1, self.group))
        out = 0
        for back in range(self.taps):
            values = blocks if back == 0 else F.pad(blocks[:, :-back], (0, 0, 0, 0, back, 0))
            out = out + (base[back] + dynamic[:, :, back, :, None]) * values
        return out.flatten(-2)

    def prepare(self, x):
        kernels = self.kernel_projection(x).unflatten(-1, (2, self.taps, -1))
        return self.convolve(x, kernels[:, :, 0], 0), kernels[:, :, 1]


class DraftAttention(nn.Module):
    def __init__(self, cfg: DFlashConfig, hidden: int):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(hidden, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, hidden, bias=False)
        self.q_norm = ScaledRMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = ScaledRMSNorm(self.head_dim, cfg.rms_norm_eps)

    def key_value(self, k, v, cos, sin):
        b, t = k.shape[:2]
        k = self.k_norm(k.view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        return apply_rope(k, cos, sin), v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, cos, sin, cache: KVCache, blocked):
        b, t, _ = x.shape
        q, k, v = w4a8_grouped_linear((self.q_proj, self.k_proj, self.v_proj), x)
        q = apply_rope(self.q_norm(q.view(b, t, self.heads, self.head_dim)).transpose(1, 2), cos, sin)
        k, v = self.key_value(k, v, cos, sin)
        k, v = torch.cat([cache.k, k], dim=2), torch.cat([cache.v, v], dim=2)
        o = cached_attention(q, k, v, blocked, self.head_dim**-0.5)
        return self.o_proj(o.transpose(1, 2).reshape(b, t, -1))


class DraftLayer(nn.Module):
    def __init__(self, cfg: DFlashConfig, hidden: int):
        super().__init__()
        self.self_attn = DraftAttention(cfg, hidden)
        self.mlp = MuseMLP(hidden, cfg.intermediate_size)
        self.input_layernorm = ScaledRMSNorm(hidden, cfg.rms_norm_eps)
        self.post_attention_layernorm = ScaledRMSNorm(hidden, cfg.rms_norm_eps)
        self.attention_conv = DynamicConv(cfg, hidden)
        self.mlp_conv = DynamicConv(cfg, hidden)

    def forward(self, h, cos, sin, cache, blocked):
        x, kernel = self.attention_conv.prepare(self.input_layernorm(h))
        x = self.attention_conv.convolve(self.self_attn(x, cos, sin, cache, blocked), kernel, 1)
        norm = self.post_attention_layernorm
        h, x = add_rmsnorm(h, x, norm.weight, norm.eps, add_one=False)
        x, kernel = self.mlp_conv.prepare(x)
        return h + self.mlp_conv.convolve(self.mlp(x), kernel, 1)


class CandidateSelector(nn.Module):
    """Picks one of the top k tokens per position, each conditioned on the one before."""

    def __init__(self, cfg: DFlashConfig, hidden: int, vocab: int):
        super().__init__()
        self.top_k = cfg.selector_top_k
        self.hidden_projection = nn.Linear(hidden, cfg.selector_rank, bias=False)
        self.predecessor_codebook = nn.Embedding(vocab, cfg.selector_rank)
        self.successor_codebook = nn.Embedding(vocab, cfg.selector_rank)

    def forward(self, hidden, logits, anchor):
        """hidden [1, D, H], logits [1, D, V], anchor [1, 1] -> tokens [1, D]."""
        unary, candidates = logits.topk(self.top_k, dim=-1, sorted=False)
        hidden = self.hidden_projection(hidden)
        successor = self.successor_codebook(candidates)  # [1, D, k, rank]
        previous = anchor[:, 0]
        path = []
        for i in range(hidden.shape[1]):
            query = self.predecessor_codebook(previous) * hidden[:, i]
            scores = unary[:, i] + torch.bmm(successor[:, i], query[:, :, None])[..., 0]
            previous = candidates[:, i].gather(-1, scores.argmax(-1, keepdim=True))[:, 0]
            path.append(previous)
        return torch.stack(path, dim=1)


class DFlashDrafter(nn.Module):
    def __init__(self, cfg: DFlashConfig, hidden: int, vocab: int):
        super().__init__()
        self.config = cfg
        self.fc = nn.Linear(hidden * len(cfg.target_layer_ids), hidden, bias=False)
        self.hidden_norm = ScaledRMSNorm(hidden, cfg.rms_norm_eps)
        self.layers = nn.ModuleList([DraftLayer(cfg, hidden) for _ in range(cfg.num_hidden_layers)])
        self.norm = ScaledRMSNorm(hidden, cfg.rms_norm_eps)
        self.candidate_selector = CandidateSelector(cfg, hidden, vocab)

    def write_context(self, features, slots, cos, sin, caches: List[KVCache]):
        """Keys and values of verified tokens from the target's tapped layers [1, T, 5H]."""
        x = self.hidden_norm(self.fc(features))
        projections = [p for layer in self.layers for p in (layer.self_attn.k_proj, layer.self_attn.v_proj)]
        outs = w4a8_grouped_linear(projections, x)
        for i, layer in enumerate(self.layers):
            caches[i].write(slots, *layer.self_attn.key_value(outs[2 * i], outs[2 * i + 1], cos, sin))

    def forward(self, block, cos, sin, caches: List[KVCache], blocked):
        for layer, cache in zip(self.layers, caches):
            block = layer(block, cos, sin, cache, blocked)
        return self.norm(block)


# ------------------------------------------------------------------ vision


class VisionAttention(nn.Module):
    def __init__(self, cfg: MuseVisionConfig):
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)

    def forward(self, x, cos, sin, windows=None):
        """x [frames, N, C]. windows: (start, count, size) runs of equal windows, or None
        for attention over the whole frame."""
        f, n, c = x.shape
        q, k, v = (p(x).view(f, n, self.heads, -1) for p in (self.q_proj, self.k_proj, self.v_proj))
        cos, sin = cos[None, :, None], sin[None, :, None]
        q = (q.float() * cos + rotate_half(q.float()) * sin).to(v.dtype)
        k = (k.float() * cos + rotate_half(k.float()) * sin).to(v.dtype)
        outs = []
        for start, count, size in windows or [(0, 1, n)]:
            part = [
                t[:, start : start + count * size].reshape(f * count, size, self.heads, -1).transpose(1, 2) for t in (q, k, v)
            ]
            outs.append(F.scaled_dot_product_attention(*part).transpose(1, 2).reshape(f, count * size, c))
        return self.proj(torch.cat(outs, dim=1) if len(outs) > 1 else outs[0])


class VisionMLP(nn.Module):
    def __init__(self, cfg: MuseVisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class VisionLayer(nn.Module):
    def __init__(self, cfg: MuseVisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=1e-5)
        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=1e-5)
        self.attn = VisionAttention(cfg)
        self.mlp = VisionMLP(cfg)

    def forward(self, x, cos, sin, windows=None):
        x = x + self.attn(self.norm1(x), cos, sin, windows)
        return x + self.mlp(self.norm2(x))


class VisionPatchEmbedder(nn.Module):
    def __init__(self, cfg: MuseVisionConfig):
        super().__init__()
        self.patch_embedding = nn.Linear(cfg.temporal_patch_size * 3 * cfg.patch_size**2, cfg.hidden_size, bias=False)
        self.position_embedding_table = nn.Embedding(cfg.pos_grid**2, cfg.hidden_size)


class MuseVisionTower(nn.Module):
    # patches per forward: long videos run in chunks of whole frames
    MAX_PATCHES = 16384

    def __init__(self, cfg: MuseVisionConfig):
        super().__init__()
        self.config = cfg
        self.patch_embedder = VisionPatchEmbedder(cfg)
        self.ln_pre = nn.LayerNorm(cfg.hidden_size, eps=1e-5)
        self.layers = nn.ModuleList([VisionLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.ln_post = nn.LayerNorm(cfg.hidden_size, eps=1e-5)

    def _positions(self, h: int, w: int, device):
        """Bilinear resample of the learned position grid to h x w: [h * w, C]."""
        side = self.config.pos_grid
        table = self.patch_embedder.position_embedding_table.weight.float().view(1, side, side, -1).permute(0, 3, 1, 2)
        y = (torch.arange(h, device=device).float() + 0.5) / h * 2 - 1
        x = (torch.arange(w, device=device).float() + 0.5) / w * 2 - 1
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        out = F.grid_sample(table, torch.stack([xx, yy], dim=-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)
        return out[0].flatten(1).t()

    def _rope(self, h: int, w: int, device):
        """2D rope over the whole head dim, width half first, positions from 1."""
        cfg = self.config
        half = cfg.hidden_size // cfg.num_attention_heads // 2
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, 2, device=device).float() / half))
        rows = torch.arange(1, h + 1, device=device).repeat_interleave(w).float()
        cols = torch.arange(1, w + 1, device=device).repeat(h).float()
        freqs = torch.cat([cols[:, None] * inv_freq, rows[:, None] * inv_freq], dim=-1)
        freqs = torch.cat([freqs, freqs], dim=-1)
        return freqs.cos(), freqs.sin()

    def _windows(self, h: int, w: int, device):
        """Patch order that puts pos_grid x pos_grid windows next to each other, equal
        sizes in a row, and the (start, count, size) runs."""
        side = self.config.pos_grid
        grid = torch.arange(h * w, device=device).view(h, w)
        by_size = {}
        for y in range(0, h, side):
            for x in range(0, w, side):
                win = grid[y : y + side, x : x + side].reshape(-1)
                by_size.setdefault(win.numel(), []).append(win)
        order, runs, start = [], [], 0
        for size, wins in by_size.items():
            order += wins
            runs.append((start, len(wins), size))
            start += size * len(wins)
        return torch.cat(order), runs

    def forward(self, patches, grid, pool: int = 1):
        """patches [t * h * w, patch pixels], grid (t, h, w). Returns merged features
        [t * (h / pool / merge) * (w / pool / merge), C * merge^2]."""
        cfg = self.config
        t, h, w = grid
        dev, dtype = patches.device, self.ln_pre.weight.dtype
        pos = self._positions(h, w, dev)
        order, runs = self._windows(h, w, dev)
        inverse = torch.argsort(order)
        cos, sin = self._rope(h, w, dev)
        cos, sin = cos[order], sin[order]
        frames = patches.view(t, h * w, -1)
        step = max(1, self.MAX_PATCHES // (h * w))
        last = len(self.layers) - 1
        m = cfg.merge_size
        outs = []
        for i in range(0, t, step):
            x = self.patch_embedder.patch_embedding(frames[i : i + step].to(dtype))
            x = self.ln_pre(x + pos.to(dtype))[:, order]
            for n, layer in enumerate(self.layers):
                x = layer(x, cos, sin, None if n % 4 == 3 or n == last else runs)
            x = self.ln_post(x[:, inverse])
            f, ph, pw = x.shape[0], h // pool, w // pool
            if pool > 1:
                x = x.view(f, ph, pool, pw, pool, -1).float().mean(dim=(2, 4)).to(dtype)
            x = x.reshape(f, ph // m, m, pw // m, m, -1)
            # each merge x merge block becomes one token, channels outermost
            outs.append(x.permute(0, 1, 3, 5, 2, 4).reshape(-1, cfg.hidden_size * m * m))
        return torch.cat(outs)


class VisionAdapter(nn.Module):
    def __init__(self, cfg: MuseVisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size * cfg.merge_size**2, cfg.projector_hidden_size, bias=False)
        self.fc2 = nn.Linear(cfg.projector_hidden_size, cfg.projector_hidden_size, bias=False)

    def forward(self, x):
        return F.gelu(self.fc2(F.gelu(self.fc1(x))))


# ------------------------------------------------------------------ top


class MuseGlimmerInner(nn.Module):
    def __init__(self, text: MuseTextConfig, vision: MuseVisionConfig):
        super().__init__()
        self.vision_tower = MuseVisionTower(vision)
        self.vision_adapter = VisionAdapter(vision)
        self.vision_projection = nn.Linear(vision.projector_hidden_size, text.hidden_size, bias=False)
        self.language_model = MuseGlimmerTextModel(text)


class MuseGlimmerForConditionalGeneration(nn.Module):
    def __init__(self, text: MuseTextConfig, vision: MuseVisionConfig, dflash: Optional[DFlashConfig] = None):
        super().__init__()
        self.text_config = text
        self.model = MuseGlimmerInner(text, vision)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.dflash = DFlashDrafter(dflash, text.hidden_size, text.vocab_size) if dflash is not None else None
        self.generator: Optional["MuseGlimmerGenerator"] = None

    @property
    def device(self):
        return self.model.language_model.norm.weight.device

    @torch.no_grad()
    def get_media_features(self, patches: torch.Tensor, grid, video: bool = False) -> torch.Tensor:
        """Embeddings [N, H] of one image or video, in placeholder order."""
        inner = self.model
        pool = inner.vision_tower.config.video_pool if video else 1
        x = inner.vision_projection(inner.vision_adapter(inner.vision_tower(patches, grid, pool)))
        return unit_rms(x, self.text_config.rms_norm_eps)

    def sequence_embeds(self, ids: torch.Tensor, media: Optional[torch.Tensor], placeholder: Optional[int]) -> torch.Tensor:
        """ids [T] -> embeddings [1, T, H] with the media features on the placeholder tokens."""
        emb = self.model.language_model.embed(ids[None])
        if media is not None:
            mask = ids == placeholder
            n = int(mask.sum())
            if n != media.shape[0]:
                raise ValueError(f"media placeholder count {n} != media embeddings {media.shape[0]}")
            emb = emb.masked_scatter(mask[None, :, None].expand_as(emb), media.to(emb.dtype))
        return emb

    def raw_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """lm_head in fp32, before the output scale and soft cap. The values reach the
        hundreds, where bf16 only resolves steps of 0.5 to 1: false ties."""
        if hasattr(self.lm_head, "ostris_quantizer"):
            return self.lm_head(hidden.float())
        return self.lm_head(hidden).float()

    def forward_hidden(self, embeds: torch.Tensor, caches=None, taps=()):
        """(post-norm hidden states [B, T, H], tapped layers) of a full sequence."""
        cfg = self.text_config
        pos = torch.arange(embeds.shape[1], device=embeds.device)
        cos, sin = rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta)
        return self.model.language_model(embeds, cos, sin, caches, taps=taps)

    def enable_gradient_checkpointing(self):
        self.model.language_model.gradient_checkpointing = True


# ------------------------------------------------------------------ generation


class MuseGlimmerGenerator(Qwen38Generator):
    """Greedy generation: static caches, CUDA-graph decode steps, DFlash2 drafts. The
    graph capture, replay and adapter keying are the parent's. The logits' output scale
    and tanh soft cap are monotonic, so the argmax skips them."""

    def __init__(self, model: MuseGlimmerForConditionalGeneration, use_cuda_graph: bool = True):
        super().__init__(model, use_cuda_graph=use_cuda_graph and model.device.type == "cuda")
        self.drafter = model.dflash
        self.taps = tuple(self.drafter.config.target_layer_ids) if self.drafter is not None else ()

    def _ensure(self, max_len: int, batch: int = 1):
        if self.cache is not None and self.max_len >= max_len:
            return
        cfg, dev, dtype = self.cfg, self.device, self.dtype
        self.graphs = {}
        self.cache = self.draft_cache = None
        self.max_len = max_len
        self.cache = [
            KVCache(1, cfg.num_key_value_heads, max_len, cfg.head_dim, dev, dtype) for _ in range(cfg.num_hidden_layers)
        ]
        if self.drafter is not None:
            d = self.drafter.config
            self.draft_cache = [
                KVCache(1, d.num_key_value_heads, max_len, d.head_dim, dev, dtype) for _ in range(d.num_hidden_layers)
            ]
            self.feat_buf = torch.zeros(1, d.block_size, cfg.hidden_size * len(self.taps), device=dev, dtype=dtype)
        self.keys = torch.arange(max_len, device=dev)
        # the drafter shares the target's rope (same head dim and theta)
        self.rope_table = rope_cos_sin(self.keys, cfg.head_dim, cfg.rope_theta)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        # slot of the first token whose features are in feat_buf
        self.feat_pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.nt_buf = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.out_buf = torch.zeros(1 + 16, dtype=torch.long, device=dev)

    def _rope_at(self, slots):
        cos, sin = self.rope_table
        return cos.index_select(0, slots), sin.index_select(0, slots)

    def _target(self, tokens, slots, taps=()):
        behind = slots[:, None] - self.keys  # how far each cache slot lies behind each query
        future = behind < 0
        ctx = DecodeCtx(slots, future, future | (behind >= self.cfg.sliding_window))
        lm = self.model.model.language_model
        return lm(lm.embed(tokens), *self._rope_at(slots), self.cache, ctx, taps)

    def _lm_head_argmax(self, hidden):
        return self.model.raw_logits(hidden).argmax(dim=-1)

    # ---------------- step bodies (graph-capturable: no host syncs)

    def _plain_step(self):
        hidden, _ = self._target(self.nt_buf, self.pos)
        nt = self._lm_head_argmax(hidden)
        self.out_buf[1].copy_(nt[0, 0])
        self.nt_buf.copy_(nt)
        self.pos.add_(1)

    def _draft(self, slots):
        """D tokens after the last committed one. slots [D + 1]: where they would go."""
        d, cfg = self.drafter, self.drafter.config
        rows = slots.shape[0]
        # the last verify pass left features for all its rows; the slots of rejected ones
        # are at or past pos, so they are masked here and rewritten next step
        feat_slots = self.feat_pos + self.keys[:rows]
        d.write_context(self.feat_buf[:, :rows], feat_slots, *self._rope_at(feat_slots), self.draft_cache)
        block = torch.cat([self.nt_buf, self.nt_buf.new_full((1, rows - 1), cfg.mask_token_id)], dim=1)
        behind = slots[:, None] - self.keys
        blocked = (self.keys >= self.pos) | (behind >= cfg.sliding_window)
        blocked = torch.cat([blocked, blocked.new_zeros(rows, rows)], dim=1)  # the block sees all of itself
        # the drafter was trained on the token embeddings without the target's embedding norm
        embeds = self.model.model.language_model.embed_tokens(block).to(self.dtype)
        hidden = d(embeds, *self._rope_at(slots), self.draft_cache, blocked)[:, 1:]
        return d.candidate_selector(hidden, self.model.raw_logits(hidden), self.nt_buf)

    def _mtp_step(self, depth: int):
        ar = self.keys[: depth + 1]
        slots = self.pos + ar
        drafts = self._draft(slots)
        hidden, feats = self._target(torch.cat([self.nt_buf, drafts], dim=1), slots, self.taps)
        pred = self._lm_head_argmax(hidden)  # [1, D + 1]
        accepted = (pred[:, :depth] == drafts).long().cumprod(dim=1).sum(dim=1)  # [1]
        self.feat_buf[:, : depth + 1].copy_(feats)
        self.feat_pos.copy_(self.pos)
        self.out_buf[0].copy_(accepted[0])
        # accepted drafts equal the predictions, so the committed tokens are pred[: accepted + 1]
        self.out_buf[1 : depth + 2].copy_(pred[0])
        self.nt_buf.copy_(pred.gather(1, accepted[None]))
        self.pos.add_(accepted + 1)

    def _snapshot_state(self):
        # cache writes are at or past pos: masked and rewritten, nothing to save
        state = [self.pos, self.nt_buf]
        if self.drafter is not None:
            state += [self.feat_pos, self.feat_buf]
        return [(t, t.clone()) for t in state]

    def _restore_state(self, snap):
        for t, saved in snap:
            t.copy_(saved)

    # ---------------- prefill + loop

    @torch.no_grad()
    def generate(self, inputs_embeds, max_new_tokens: int, eos_ids, draft_depth: int = 0) -> List[int]:
        """inputs_embeds [1, T, H] with the media in place. Returns the generated token
        ids (eos included)."""
        t = inputs_embeds.shape[1]
        depth = min(draft_depth, self.drafter.config.block_size - 1) if self.drafter is not None else 0
        # two steps can be in flight past the last kept token
        need = t + max_new_tokens + 2 * (depth + 1)
        if self.cache is None or self.max_len < need:
            # round up so a slightly longer prompt does not rebuild caches and graphs
            self._ensure(-(-max(need, 2048) // 1024) * 1024)
        eos = set(int(e) for e in eos_ids)
        model = self.model

        hidden, feats = model.forward_hidden(inputs_embeds, self.cache, self.taps if depth > 0 else ())
        nt = self._lm_head_argmax(hidden[:, -1:])
        out = [int(nt.item())]
        self.last_stats = {"steps": 0, "tokens": 1, "accepted_drafts": 0}
        if out[-1] in eos or max_new_tokens <= 1:
            return out
        self.pos.fill_(t)
        self.nt_buf.copy_(nt)
        if depth > 0:
            first = max(0, t - self.drafter.config.sliding_window)
            slots = self.keys[first:t]
            self.drafter.write_context(feats[:, first:], slots, *self._rope_at(slots), self.draft_cache)
            # the first step rewrites the prompt's last rows with the same values
            rows = min(depth + 1, t)
            self.feat_buf[:, :rows].copy_(feats[:, -rows:])
            self.feat_pos.fill_(t - rows)
        del hidden, feats
        step = self._get_step(depth)

        # step k + 1 is queued before step k's result is read, so the host bookkeeping
        # overlaps the GPU; the extra step after the stop condition is discarded
        cuda = self.device.type == "cuda"
        host = [torch.empty_like(self.out_buf, device="cpu", pin_memory=cuda) for _ in range(2)]
        events = [torch.cuda.Event() if cuda else None for _ in range(2)]

        def launch(slot):
            step()
            host[slot].copy_(self.out_buf, non_blocking=cuda)
            if cuda:
                events[slot].record()

        steps = kept = slot = 0
        launch(slot)
        while out[-1] not in eos and len(out) < max_new_tokens:
            launch(slot ^ 1)
            if cuda:
                events[slot].synchronize()
            res = host[slot].tolist()
            accepted = res[0] if depth > 0 else 0
            steps += 1
            kept += accepted
            for tok in res[1 : accepted + 2]:
                out.append(tok)
                if tok in eos or len(out) >= max_new_tokens:
                    break
            slot ^= 1
        if cuda:
            torch.cuda.current_stream().synchronize()
        self.last_stats = {"steps": steps, "tokens": len(out), "accepted_drafts": kept}
        return out
