"""SenseNova-U1.6-8B-MoT (NEO-unify) as two toolkit modules.

One checkpoint holds a Qwen3-8B with a full second copy of every layer
(``*_mot_gen``). Split exactly like ComfyUI's loader:

- ``SenseNovaPrefixEncoder``: the understanding weights. Runs the prompt and
  the reference images once (causal text, bidirectional inside each reference)
  and returns every layer's post-norm, post-RoPE keys / values.
- ``SenseNovaTransformer``: the generation weights. Pixel tokens (32x32 px,
  16 px conv + GELU + 2D RoPE + 2x2 conv) attend to that prefix plus each other
  (no mask), a pixel-shuffle conv head returns the clean image (x0).

Key layouts are ComfyUI's (``diffusion_model.*`` / ``text_encoders.*`` minus
those prefixes), so LoRA keys line up with ComfyUI.

Positions are 3-axis (t, h, w): head_dim 128 = t half (64, theta 5e6) + h
quarter + w quarter (32 each, theta 1e4), each half with its own q/k RMSNorm.
Text tokens sit at h = w = 0 (identity rotation there).
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from toolkit.models.v2._mixin import OstrisModelMixin


PAD_ID = 151643


@dataclass
class SenseNovaParams:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_layers: int = 42
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    vision_dim: int = 1024
    patch_size: int = 16
    merge_size: int = 2
    vocab_size: int = 151936
    rope_theta: float = 5000000.0
    rope_theta_hw: float = 10000.0
    rope_theta_vision: float = 10000.0
    eps: float = 1e-6
    # noise std = sqrt(tokens / 64) * noise_scale, capped; also fed to the model / cap
    noise_base_tokens: int = 64
    noise_scale: float = 1.0
    noise_scale_max: float = 16.0
    t_eps: float = 0.02

    @property
    def token_px(self) -> int:
        return self.patch_size * self.merge_size


def params_from_state_dict(state_dict, layer_prefix: str, vision_key: str):
    """Shapes only (int8 linears keep their (out, in) shape)."""
    n_layers = 1 + max(
        int(k[len(layer_prefix) :].split(".")[0])
        for k in state_dict
        if k.startswith(layer_prefix)
    )
    p = f"{layer_prefix}0."
    head_dim = 2 * state_dict[f"{p}self_attn.q_norm.weight"].shape[0]
    q_out, hidden = state_dict[f"{p}self_attn.q_proj.weight"].shape
    vision = state_dict[vision_key]
    return SenseNovaParams(
        hidden_size=hidden,
        intermediate_size=state_dict[f"{p}mlp.gate_proj.weight"].shape[0],
        num_layers=n_layers,
        num_heads=q_out // head_dim,
        num_kv_heads=state_dict[f"{p}self_attn.k_proj.weight"].shape[0] // head_dim,
        head_dim=head_dim,
        vision_dim=vision.shape[0],
        patch_size=vision.shape[-1],
    )


def resolution_noise_scale(height: int, width: int, p: SenseNovaParams) -> float:
    tokens = math.ceil(height / p.token_px) * math.ceil(width / p.token_px)
    scale = math.sqrt(tokens / p.noise_base_tokens) * p.noise_scale
    return min(scale, p.noise_scale_max)


# ---------------------------------------------------------------------------
# shared pieces
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


def _rope_cos_sin(positions: torch.Tensor, dim: int, theta: float):
    """positions (B, L) -> fp32 cos / sin (B, 1, L, dim), rotate-half layout."""
    freqs = theta ** (
        -torch.arange(0, dim, 2, dtype=torch.float32, device=positions.device) / dim
    )
    angles = positions.float().unsqueeze(-1) * freqs
    emb = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    return emb.cos(), emb.sin()


def make_rope(indexes: torch.Tensor, p: SenseNovaParams, dtype):
    """indexes (3, B, L) of (t, h, w) -> (cos, signed sin, partner index) over
    the whole head: t on the first half, h / w on the quarters, rotate-half
    inside each part, so one gather + multiply-add applies all three."""
    hd = p.head_dim
    cos, sin, perm, offset = [], [], [], 0
    for pos, dim, theta in (
        (indexes[0], hd // 2, p.rope_theta),
        (indexes[1], hd // 4, p.rope_theta_hw),
        (indexes[2], hd // 4, p.rope_theta_hw),
    ):
        c, s = _rope_cos_sin(pos, dim, theta)
        half = dim // 2
        cos.append(c)
        sin.append(torch.cat((-s[..., :half], s[..., half:]), dim=-1))
        perm.append(offset + (torch.arange(dim, device=pos.device) + half) % dim)
        offset += dim
    return (
        torch.cat(cos, dim=-1).to(dtype),
        torch.cat(sin, dim=-1).to(dtype),
        torch.cat(perm),
    )


def _apply_rope(x, rope):
    cos, sin, perm = rope
    return x * cos + x.index_select(-1, perm) * sin


def _attention(q, k, v, mask=None, is_causal=False):
    """SDPA. Masked calls expand the kv heads: the memory-efficient kernel takes
    masks but not enable_gqa (that combination falls back to the math kernel)."""
    if mask is not None and k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=is_causal, enable_gqa=True
    )


class Attention(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.p = p
        h, hd = p.hidden_size, p.head_dim
        self.q_proj = nn.Linear(h, p.num_heads * hd, bias=False)
        self.k_proj = nn.Linear(h, p.num_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(h, p.num_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(p.num_heads * hd, h, bias=False)
        self.q_norm = RMSNorm(hd // 2, p.eps)
        self.q_norm_hw = RMSNorm(hd // 2, p.eps)
        self.k_norm = RMSNorm(hd // 2, p.eps)
        self.k_norm_hw = RMSNorm(hd // 2, p.eps)

    def _qk(self, x, proj, norm_t, norm_hw, heads, rope):
        # RMSNorm per half head (t / hw), each with its own weight
        b, n, _ = x.shape
        half = self.p.head_dim // 2
        y = proj(x).view(b, n, heads, 2, half)
        y = F.rms_norm(y, (half,), eps=self.p.eps)
        weight = torch.stack((norm_t.weight, norm_hw.weight)).to(y.dtype)
        y = (y * weight).view(b, n, heads, 2 * half).transpose(1, 2)
        return _apply_rope(y, rope)

    def project(self, x, rope):
        """-> q (B, H, L, D), k / v (B, KV, L, D)."""
        b, n, _ = x.shape
        p = self.p
        q = self._qk(x, self.q_proj, self.q_norm, self.q_norm_hw, p.num_heads, rope)
        k = self._qk(x, self.k_proj, self.k_norm, self.k_norm_hw, p.num_kv_heads, rope)
        v = self.v_proj(x).view(b, n, p.num_kv_heads, p.head_dim).transpose(1, 2)
        return q, k, v

    def out(self, attn):
        b, _, n, _ = attn.shape
        return self.o_proj(attn.transpose(1, 2).reshape(b, n, -1))


def _w8a16_linear(module: nn.Linear, x):
    """The checkpoint's ``full_precision_matrix_mult`` layers: int8 weight,
    unquantized activations (W8A16), like ComfyUI runs them."""
    quantizer = getattr(module, "ostris_quantizer", None)
    if quantizer is None or not hasattr(module, "cr8_qdata"):
        return module(x)
    from toolkit.util.convrot_quant import rotate

    weight = quantizer._dequantize_rotated(module, x.dtype)
    return F.linear(rotate(x, quantizer._rot(module)), weight, module.bias)


class MLP(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.gate_proj = nn.Linear(p.hidden_size, p.intermediate_size, bias=False)
        self.up_proj = nn.Linear(p.hidden_size, p.intermediate_size, bias=False)
        self.down_proj = nn.Linear(p.intermediate_size, p.hidden_size, bias=False)
        self.down_w8a16 = False

    def forward(self, x):
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        if self.down_w8a16:
            return _w8a16_linear(self.down_proj, h)
        return self.down_proj(h)


class DecoderLayer(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.self_attn = Attention(p)
        self.mlp = MLP(p)
        self.input_layernorm = RMSNorm(p.hidden_size, p.eps)
        self.post_attention_layernorm = RMSNorm(p.hidden_size, p.eps)

    def forward_prefix(self, x, rope, mask):
        """Causal / block-causal self attention. Returns (x, k, v)."""
        q, k, v = self.self_attn.project(self.input_layernorm(x), rope)
        attn = _attention(q, k, v, mask, is_causal=mask is None)
        x = x + self.self_attn.out(attn)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, k, v

    def forward(self, x, rope, prefix_k, prefix_v, key_mask):
        """Generation: image tokens attend to [prefix | image], no causality.
        The module forward so block compile (torch.compile per layer) applies."""
        q, k, v = self.self_attn.project(self.input_layernorm(x), rope)
        k = torch.cat((prefix_k.to(k.dtype), k), dim=2)
        v = torch.cat((prefix_v.to(v.dtype), v), dim=2)
        attn = _attention(q, k, v, key_mask)
        x = x + self.self_attn.out(attn)
        return x + self.mlp(self.post_attention_layernorm(x))


class VisionEmbeddings(nn.Module):
    """16 px conv + GELU, 2D RoPE on the patch features (x on the first half
    of the channels, y on the second, interleaved pairs), 2x2 conv to the LLM
    width. Images are (B, 3, H, W) with H, W multiples of 32."""

    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.p = p
        self.patch_embedding = nn.Conv2d(
            3, p.vision_dim, kernel_size=p.patch_size, stride=p.patch_size
        )
        self.dense_embedding = nn.Conv2d(
            p.vision_dim, p.hidden_size, kernel_size=p.merge_size, stride=p.merge_size
        )

    def _rope_2d(self, feats):
        b, c, h, w = feats.shape
        half = c // 2
        freqs = 1.0 / (
            self.p.rope_theta_vision
            ** (torch.arange(0, half, 2, device=feats.device, dtype=torch.float32) / half)
        )
        x = feats.float()

        def rotate(part, pos):
            # part (B, half, h, w), pos (h, w) -> interleaved-pair rotation
            ang = pos.float()[None, None] * freqs[None, :, None, None]
            cos, sin = ang.cos(), ang.sin()
            a, b2 = part[:, 0::2], part[:, 1::2]
            out = torch.empty_like(part)
            out[:, 0::2] = a * cos - b2 * sin
            out[:, 1::2] = a * sin + b2 * cos
            return out

        ys = torch.arange(h, device=feats.device)[:, None].expand(h, w)
        xs = torch.arange(w, device=feats.device)[None, :].expand(h, w)
        x = torch.cat((rotate(x[:, :half], xs), rotate(x[:, half:], ys)), dim=1)
        return x.to(feats.dtype)

    def forward(self, image):
        feats = F.gelu(self.patch_embedding(image.to(self.patch_embedding.weight.dtype)))
        feats = self._rope_2d(feats)
        return self.dense_embedding(feats).flatten(2).transpose(1, 2)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat((args.cos(), args.sin()), dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class ConvDecoder(nn.Module):
    """(B, 4096, H/32, W/32) -> (B, 3, H, W): shuffle 2, conv, GELU, shuffle 2,
    conv, shuffle 8."""

    def __init__(self, p: SenseNovaParams, hidden: int = 1024):
        super().__init__()
        self.conv1 = nn.Conv2d(p.hidden_size // 4, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden // 4, 3 * (p.token_px // 4) ** 2, 3, padding=1)
        self.shuffle_last = p.token_px // 4

    def forward(self, x):
        x = F.gelu(self.conv1(F.pixel_shuffle(x, 2)))
        return F.pixel_shuffle(self.conv2(F.pixel_shuffle(x, 2)), self.shuffle_last)


# ---------------------------------------------------------------------------
# prefix (understanding weights)
# ---------------------------------------------------------------------------


@dataclass
class SenseNovaPrefix:
    """Per-layer keys / values of a batch of prefixes, right-padded to one
    length (lengths = real tokens per item). key_mask (B, 1, 1, L) bool is None
    when nothing is padded; time (B,) is the t position of the generated image."""

    keys: List[torch.Tensor]
    values: List[torch.Tensor]
    time: torch.Tensor
    lengths: List[int]

    def key_mask(self, image_len: int) -> Optional[torch.Tensor]:
        # cached per image length: no host -> device copy inside a CUDA graph capture
        cache = self.__dict__.setdefault("_key_masks", {})
        if image_len not in cache:
            full = self.keys[0].shape[2]
            mask = None
            if any(n != full for n in self.lengths):
                device = self.keys[0].device
                lengths = torch.tensor(self.lengths, device=device)
                prefix_ok = torch.arange(full, device=device)[None] < lengths[:, None]
                image_ok = torch.ones(
                    len(self.lengths), image_len, dtype=torch.bool, device=device
                )
                mask = torch.cat((prefix_ok, image_ok), dim=1)[:, None, None]
            cache[image_len] = mask
        return cache[image_len]

    def repeat(self, n: int) -> "SenseNovaPrefix":
        if n == 1:
            return self
        return SenseNovaPrefix(
            [k.repeat_interleave(n, 0) for k in self.keys],
            [v.repeat_interleave(n, 0) for v in self.values],
            self.time.repeat_interleave(n),
            [x for x in self.lengths for _ in range(n)],
        )


class _LanguageBackbone(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.embed_tokens = nn.Embedding(p.vocab_size, p.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(p) for _ in range(p.num_layers))
        self.norm = RMSNorm(p.hidden_size, p.eps)


class _LanguageModel(nn.Module):
    def __init__(self, p: SenseNovaParams):
        super().__init__()
        self.model = _LanguageBackbone(p)


class SenseNovaPrefixEncoder(nn.Module, OstrisModelMixin):
    """ComfyUI ``text_encoders.*`` layout: ``vision_model.{patch,dense}_embedding``
    + ``language_model.model.*`` (no lm_head: never needed for images)."""

    @classmethod
    def aitk_config_from_state_dict(cls, state_dict):
        p = params_from_state_dict(
            state_dict, "language_model.model.layers.", "vision_model.patch_embedding.weight"
        )
        p.vocab_size = state_dict["language_model.model.embed_tokens.weight"].shape[0]
        return p

    @classmethod
    def get_transformer_block_names(cls):
        return ["language_model.model.layers"]

    @classmethod
    def get_quantization_exclude_modules(cls):
        return ["vision_model*"]

    def __init__(self, params: Optional[SenseNovaParams] = None):
        super().__init__()
        self.params = params or SenseNovaParams()
        self.vision_model = VisionEmbeddings(self.params)
        self.language_model = _LanguageModel(self.params)

    @property
    def device(self):
        return self.language_model.model.norm.weight.device

    @property
    def dtype(self):
        return self.language_model.model.norm.weight.dtype

    def mark_w8a16(self, layer_prefixes):
        """Layers whose comfy marker asked for full precision matmuls."""
        for prefix in layer_prefixes:
            if prefix.endswith(".mlp.down_proj"):
                self.get_submodule(prefix[: -len(".down_proj")]).down_w8a16 = True

    @torch.no_grad()
    def encode(
        self,
        items: List[Tuple],  # (ids (L,), indexes (3, L), mask (L, L) | None, slots (L,) | None, refs)
        dtype: torch.dtype,
        device: Optional[torch.device] = None,
    ) -> SenseNovaPrefix:
        """One pass for a batch of prefixes, right-padded; the padding is
        masked as keys here and in the generation pass (SenseNovaPrefix.lengths).
        mask None = plain causal; refs are (1, 3, h, w) ImageNet-normalized."""
        device = device if device is not None else self.device
        lm = self.language_model.model
        lengths = [int(item[0].shape[0]) for item in items]
        batch, full = len(items), max(lengths)

        ids = torch.full((batch, full), PAD_ID, dtype=torch.long)
        indexes = torch.zeros(3, batch, full, dtype=torch.long)
        for b, (item_ids, item_idx, *_rest) in enumerate(items):
            ids[b, : lengths[b]] = item_ids
            indexes[:, b, : lengths[b]] = item_idx
        # the table may stay on cpu under offloading
        x = lm.embed_tokens(ids.to(lm.embed_tokens.weight.device)).to(device, dtype)
        for b, (_ids, _idx, _mask, slots, refs) in enumerate(items):
            if refs:
                embeds = torch.cat(
                    [self.vision_model(r.to(device, dtype)) for r in refs], dim=1
                ).to(dtype)
                x[b, : lengths[b]][slots.to(device)] = embeds[0]

        attn_mask = None
        if batch > 1 or items[0][2] is not None:
            attn_mask = torch.full((batch, 1, full, full), float("-inf"))
            for b, (_ids, _idx, mask, *_rest) in enumerate(items):
                n = lengths[b]
                if mask is None:
                    mask = torch.full((n, n), float("-inf")).triu_(1)
                attn_mask[b, 0, :n, :n] = mask
                # padded query rows read the real keys (no all -inf rows)
                attn_mask[b, 0, n:, :n] = 0
            attn_mask = attn_mask.to(device, dtype)

        rope = make_rope(indexes.to(device), self.params, dtype)
        keys, values = [], []
        for layer in lm.layers:
            x, k, v = layer.forward_prefix(x, rope, attn_mask)
            keys.append(k)
            values.append(v)
        time = torch.stack([item[1][0].max() + 1 for item in items]).to(device)
        return SenseNovaPrefix(keys, values, time, lengths)


# ---------------------------------------------------------------------------
# generation (MoT generation weights)
# ---------------------------------------------------------------------------


class SenseNovaTransformer(nn.Module, OstrisModelMixin):
    """ComfyUI ``diffusion_model.*`` layout. forward(noisy pixels, t, prefix)
    -> x0 pixels. t is denoising progress in [0, 1] (1 = clean)."""

    @classmethod
    def aitk_config_from_state_dict(cls, state_dict):
        return params_from_state_dict(
            state_dict, "layers.", "patch_embed.patch_embedding.weight"
        )

    @classmethod
    def get_transformer_block_names(cls):
        return ["layers"]

    @classmethod
    def get_quantization_exclude_modules(cls):
        # what the comfy int8 file keeps in bf16
        return ["patch_embed*", "timestep_embedder*", "noise_scale_embedder*", "head*"]

    def __init__(self, params: Optional[SenseNovaParams] = None):
        super().__init__()
        p = params or SenseNovaParams()
        self.params = p
        self.layers = nn.ModuleList(DecoderLayer(p) for _ in range(p.num_layers))
        self.norm = RMSNorm(p.hidden_size, p.eps)
        self.patch_embed = VisionEmbeddings(p)
        self.timestep_embedder = TimestepEmbedder(p.hidden_size)
        self.noise_scale_embedder = TimestepEmbedder(p.hidden_size)
        self.head = ConvDecoder(p)
        self.gradient_checkpointing = False

    @property
    def device(self):
        return self.norm.weight.device

    @property
    def dtype(self):
        return self.norm.weight.dtype

    def enable_gradient_checkpointing(self, enable: bool = True):
        self.gradient_checkpointing = enable

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False

    def forward(self, x: torch.Tensor, t: torch.Tensor, prefix: SenseNovaPrefix):
        p = self.params
        batch, _, height, width = x.shape
        if height % p.token_px or width % p.token_px:
            raise ValueError(f"image size must be a multiple of {p.token_px}, got {height}x{width}")
        th, tw = height // p.token_px, width // p.token_px
        n = th * tw
        dtype = self.dtype
        device = self.device
        if prefix.keys[0].shape[0] != batch:
            if batch % prefix.keys[0].shape[0]:
                raise ValueError("batch must be a multiple of the prefix batch")
            prefix = prefix.repeat(batch // prefix.keys[0].shape[0])

        t = t.to(device, torch.float32).reshape(-1).expand(batch)
        img = self.patch_embed(x.to(device, dtype))
        scale = resolution_noise_scale(height, width, p) / p.noise_scale_max
        temb = self.timestep_embedder(t) + self.noise_scale_embedder(torch.full_like(t, scale))
        img = img + temb[:, None].to(img.dtype)

        pos = torch.arange(n, device=device)
        indexes = torch.stack(
            (
                prefix.time.to(device)[:, None].expand(batch, n),
                (pos // tw)[None].expand(batch, n),
                (pos % tw)[None].expand(batch, n),
            )
        )
        rope = make_rope(indexes, p, img.dtype)
        key_mask = prefix.key_mask(n)

        for i, layer in enumerate(self.layers):
            args = (img, rope, prefix.keys[i], prefix.values[i], key_mask)
            if self.gradient_checkpointing and torch.is_grad_enabled():
                img = checkpoint(layer, *args, use_reentrant=False)
            else:
                img = layer(*args)

        img = self.norm(img)
        img = img.transpose(1, 2).reshape(batch, p.hidden_size, th, tw)
        return self.head(img)
