"""The image tokenizer inside an Ostris MGIT checkpoint (tokenizer_di.*, ostris_tokenizer_di16_v1):
images <-> FSQ code indices on the latent of a frozen taesd autoencoder, which the checkpoint
carries too (tae.*). Frozen, fp32. Every structural value is read from tensor shapes.

  image (B, 3, H, W) in [-1, 1] -> tae.encoder -> latent -> fold patch x patch -> TokenEncoder -> FSQ
      -> indices (B, h, w, groups): `groups` codes per code position
  indices -> level embedding -> TokenDecoder -> unfold -> latent -> tae.decoder -> image
"""

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

HEAD_DIM = 64
ROPE_THETA = 10000.0
NORM_EPS = 1e-6
TAE_DOWN = 8
FSQ_EPS = 1e-3


@dataclass
class LatentDIConfig:
    latent_channels: int
    patch: int
    levels: Tuple[int, ...]  # of ONE code
    groups: int  # codes per code position
    enc_width: int
    enc_depth: int
    dec_width: int
    dec_depth: int
    mlp_ratio: int

    @property
    def token_dim(self) -> int:
        return self.latent_channels * self.patch**2

    @property
    def spatial_compression(self) -> int:
        return TAE_DOWN * self.patch

    @property
    def codebook_size(self) -> int:
        return math.prod(self.levels)


def _depth(state: Dict[str, torch.Tensor], prefix: str) -> int:
    return len({k[len(prefix) :].split(".")[0] for k in state if k.startswith(prefix)})


def config_from_state(state: Dict[str, torch.Tensor]) -> LatentDIConfig:
    enc_width, token_dim = state["encoder.proj_in.weight"].shape
    dec_width = state["decoder.proj_out.weight"].shape[1]
    latent_channels = state["tae.decoder.1.weight"].shape[1]
    all_levels = [int(v) for v in state["quantizer._levels"].tolist()]
    groups = int((state["quantizer._basis"] == 1).sum())  # the basis restarts at 1 on every group
    return LatentDIConfig(
        latent_channels=latent_channels,
        patch=math.isqrt(token_dim // latent_channels),
        levels=tuple(all_levels[: len(all_levels) // groups]),
        groups=groups,
        enc_width=enc_width,
        enc_depth=_depth(state, "encoder.blocks."),
        dec_width=dec_width,
        dec_depth=_depth(state, "decoder.blocks."),
        mlp_ratio=state["decoder.blocks.0.fc1.weight"].shape[0] // dec_width,
    )


# ----------------------------------------------------------------------
# taesd autoencoder (madebyollin/taesd layout)
# ----------------------------------------------------------------------
def _conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class _Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class _TAEBlock(nn.Module):
    def __init__(self, n_in, n_out, use_midblock_gn=False):
        super().__init__()
        self.conv = nn.Sequential(_conv(n_in, n_out), nn.ReLU(), _conv(n_out, n_out), nn.ReLU(), _conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.fuse = nn.ReLU()
        self.pool = None
        if use_midblock_gn:
            n_gn = n_in * 4
            self.pool = nn.Sequential(
                nn.Conv2d(n_in, n_gn, 1, bias=False), nn.GroupNorm(4, n_gn), nn.ReLU(inplace=True), nn.Conv2d(n_gn, n_in, 1, bias=False)
            )

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return self.fuse(self.conv(x) + self.skip(x))


def _tae_encoder(latent_channels, gn):
    B = _TAEBlock
    return nn.Sequential(
        _conv(3, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64), B(64, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64), B(64, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64, gn), B(64, 64, gn), B(64, 64, gn),
        _conv(64, latent_channels),
    )


def _tae_decoder(latent_channels, gn):
    B = _TAEBlock
    return nn.Sequential(
        _Clamp(), _conv(latent_channels, 64), nn.ReLU(),
        B(64, 64, gn), B(64, 64, gn), B(64, 64, gn), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), B(64, 64), B(64, 64), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), B(64, 64), B(64, 64), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), _conv(64, 3),
    )


class TAE(nn.Module):
    """Images in [-1, 1] here; taesd's own convention is [0, 1]."""

    def __init__(self, latent_channels: int, use_midblock_gn: bool):
        super().__init__()
        self.encoder = _tae_encoder(latent_channels, use_midblock_gn)
        self.decoder = _tae_decoder(latent_channels, use_midblock_gn)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(((images + 1) / 2).contiguous(memory_format=torch.channels_last))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return (self.decoder(latents.contiguous(memory_format=torch.channels_last)) * 2 - 1).clamp(-1, 1)


# ----------------------------------------------------------------------
# token transformer
# ----------------------------------------------------------------------
def rope_2d(h: int, w: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    quarter = HEAD_DIM // 4
    freqs = 1.0 / (ROPE_THETA ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    ys = torch.arange(h, device=device, dtype=torch.float32).repeat_interleave(w)
    xs = torch.arange(w, device=device, dtype=torch.float32).repeat(h)
    angles = torch.cat([ys[:, None] * freqs, xs[:, None] * freqs], dim=-1)
    return angles.cos(), angles.sin()


def _rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = t[..., 0::2], t[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2).to(t.dtype)


class Block(nn.Module):
    def __init__(self, width: int, mlp_ratio: int):
        super().__init__()
        self.heads = width // HEAD_DIM
        self.norm1 = nn.RMSNorm(width, eps=NORM_EPS)
        self.qkv = nn.Linear(width, width * 3)
        self.q_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.k_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.RMSNorm(width, eps=NORM_EPS)
        self.fc1 = nn.Linear(width, width * mlp_ratio)
        self.fc2 = nn.Linear(width * mlp_ratio, width)

    def forward(self, x, cos, sin):
        b, n, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(_rotate(self.q_norm(q), cos, sin), _rotate(self.k_norm(k), cos, sin), v)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, width))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class TokenEncoder(nn.Module):
    def __init__(self, cfg: LatentDIConfig):
        super().__init__()
        self.proj_in = nn.Linear(cfg.token_dim, cfg.enc_width)
        self.blocks = nn.ModuleList([Block(cfg.enc_width, cfg.mlp_ratio) for _ in range(cfg.enc_depth)])
        self.norm_out = nn.RMSNorm(cfg.enc_width, eps=NORM_EPS)
        self.proj_out = nn.Linear(cfg.enc_width, len(cfg.levels) * cfg.groups)

    def forward(self, tokens, cos, sin):
        x = self.proj_in(tokens)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.proj_out(self.norm_out(x))


class TokenDecoder(nn.Module):
    def __init__(self, cfg: LatentDIConfig):
        super().__init__()
        self.level_embed = nn.Embedding(sum(cfg.levels) * cfg.groups, cfg.dec_width)
        self.blocks = nn.ModuleList([Block(cfg.dec_width, cfg.mlp_ratio) for _ in range(cfg.dec_depth)])
        self.norm_out = nn.RMSNorm(cfg.dec_width, eps=NORM_EPS)
        self.proj_out = nn.Linear(cfg.dec_width, cfg.token_dim)

    def forward(self, x, cos, sin):
        """x (B, N, dec_width): per position the sum of its digits' level_embed rows -> (B, N, token_dim)."""
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.proj_out(self.norm_out(x))


class FSQuantizer(nn.Module):
    """Each of the D dims is bounded by tanh and rounded to one of levels[d] values; a code's index is
    the mixed-radix number of its digits (first digit least significant). The levels repeat `groups`
    times and every repeat is a code with its own index."""

    def __init__(self, levels, groups: int):
        super().__init__()
        self.groups = int(groups)
        lv = torch.tensor(list(levels), dtype=torch.int32)
        basis = torch.cumprod(torch.cat([torch.ones(1, dtype=torch.int32), lv[:-1]]), 0).to(torch.int32)
        self.register_buffer("_levels", lv.repeat(self.groups))
        self.register_buffer("_basis", basis.repeat(self.groups))

    def digits(self, z: torch.Tensor) -> torch.Tensor:
        """z (..., D) unquantized -> level indices (..., D)."""
        levels = self._levels.float()
        half_l = (levels - 1) * (1 + FSQ_EPS) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        bounded = torch.tanh(z.float() + torch.atanh(offset / half_l)) * half_l - offset
        return (bounded.round() + (self._levels // 2).float()).round().long()

    def to_indices(self, digits: torch.Tensor) -> torch.Tensor:
        """digits (..., D) -> indices (..., groups)."""
        return (digits * self._basis.long()).unflatten(-1, (self.groups, -1)).sum(-1)

    def to_digits(self, indices: torch.Tensor) -> torch.Tensor:
        """indices (..., groups) -> digits (..., D)."""
        indices = indices.long().repeat_interleave(self._levels.numel() // self.groups, dim=-1)
        return torch.div(indices, self._basis.long(), rounding_mode="floor") % self._levels.long()


class LatentDI(nn.Module):
    def __init__(self, cfg: LatentDIConfig, tae_midblock_gn: bool = False):
        super().__init__()
        self.cfg = cfg
        self.tae = TAE(cfg.latent_channels, tae_midblock_gn)
        self.encoder = TokenEncoder(cfg)
        self.quantizer = FSQuantizer(cfg.levels, cfg.groups)
        self.decoder = TokenDecoder(cfg)
        self.register_buffer("attn_window", torch.zeros((), dtype=torch.long))  # a checkpoint key: always 0 here

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [-1, 1] -> code indices (B, H/s, W/s, groups)."""
        latent = self.tae.encode(images)
        p = self.cfg.patch
        h, w = latent.shape[2] // p, latent.shape[3] // p
        tokens = F.pixel_unshuffle(latent, p).flatten(2).transpose(1, 2)
        z = self.encoder(tokens, *rope_2d(h, w, latent.device))
        return self.quantizer.to_indices(self.quantizer.digits(z)).unflatten(1, (h, w))

    def _digit_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """code indices (B, h, w, groups) -> (B, h * w, D): the level_embed row of every digit"""
        levels = self.quantizer._levels.long()
        return self.quantizer.to_digits(indices.flatten(1, 2)) + (torch.cumsum(levels, 0) - levels)

    def _decode_embeds(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """x (B, h * w, dec_width): per position the sum of its digits' level_embed rows -> images"""
        tokens = self.decoder(x, *rope_2d(h, w, x.device))
        return self.tae.decode(F.pixel_shuffle(tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w), self.cfg.patch))

    @torch.no_grad()
    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        """code indices (B, h, w, groups) -> images (B, 3, H, W) in [-1, 1]."""
        return self._decode_embeds(self.decoder.level_embed(self._digit_rows(indices)).sum(-2), indices.shape[1], indices.shape[2])

    @torch.no_grad()
    def digit_weights(self, indices: torch.Tensor) -> torch.Tensor:
        """code indices (B, h, w, groups) -> (B, h * w, level_embed rows): 1.0 on the rows decode
        embeds, a cell's sum(levels) rows side by side in the order of indices.flatten(1)."""
        digits = self._digit_rows(indices)
        rows = self.decoder.level_embed.weight.shape[0]
        return torch.zeros((*digits.shape[:2], rows), device=digits.device).scatter_(-1, digits, 1.0)

    def decode_weights(self, weights: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """decode with a gradient: weights (B, h * w, level_embed rows) as digit_weights gives them
        -> images (B, 3, H, W) in [-1, 1]. The same image as decode when the weights are one-hot."""
        embed = self.decoder.level_embed.weight
        return self._decode_embeds(weights.to(embed.dtype) @ embed, h, w)


def load_latent_di(path: str, device, prefix: str) -> LatentDI:
    """The tokenizer inside an Ostris MGIT checkpoint (its `prefix` keys) -> frozen, fp32, on device
    (weights streamed to it)."""
    with safe_open(path, framework="pt", device=str(device)) as f:
        state = {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    if not state:
        raise ValueError(f"not an Ostris MGIT checkpoint: {path} has no image tokenizer in it (no {prefix}* tensors)")
    if int(state.get("attn_window", 0)) != 0:
        raise ValueError(f"the image tokenizer in {path} uses windowed attention ({int(state['attn_window'])}), which this arch does not run")
    state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    state.setdefault("attn_window", torch.zeros((), dtype=torch.long, device=state["decoder.proj_out.weight"].device))
    midblock_gn = any(k.startswith("tae.") and ".pool." in k for k in state)
    with torch.device("meta"):
        model = LatentDI(config_from_state(state), midblock_gn)
    model.load_state_dict(state, assign=True, strict=True)
    model.tae.to(memory_format=torch.channels_last)
    return model.eval().requires_grad_(False)
