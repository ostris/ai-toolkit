"""Ostris MGIT transformer: 36 Qwen3 blocks as a masked-decode writer of code cells.

The image is a grid of code cells: h x w code positions with `groups` codes each. An image token
holds side x side positions. Every structural value is read from tensor shapes.

  in    every cell is its code's digits (one learned vector per FSQ level per digit, summed) or,
        when not decided yet, one learned "masked" vector; the cells of a token are summed into the
        token (``code_in``, a Linear over the token's multi-hot digit / masked features).
  out   the final normed state -> ``code_proj`` -> one state per cell -> ``code_head`` -> logits
        over the whole codebook.

Text never depends on the image (causal text, image tokens see everything), so there are two ways
to run it, the same function:
  forward_joint   [text, image] as one sequence: training (one block compile)
  encode_text  +  forward_image   the text alone -> every block's text keys / values, then the
                  image tokens over them: sampling, where the text is computed once per prompt

Precision: the linears and the attention run in the weight dtype. The residual stream, the norms
and the rope rotation are always fp32.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.utils.checkpoint import checkpoint

from toolkit.models.v2._mixin import OstrisModelMixin

ROPE_THETA = 5000000.0
MROPE_SECTION = (24, 20, 20)
NORM_EPS = 1e-6
PATCH_PX = 32  # px per image token side
IMAGE_POS = 4096  # rope offset of the image grid on all three axes
VISION_PREFIX = "model.visual."  # the Qwen3-VL vision tower: carried from load to save, run by vision.py
IMAGE_PAD_ID = 151655  # <|image_pad|>: the prompt tokens a vision tower image replaces
TOKENIZER_PREFIX = "tokenizer_di."  # the latent_di tokenizer inside the checkpoint
# keys of a checkpoint this model has no module for
SKIPPED_PREFIXES = (VISION_PREFIX, TOKENIZER_PREFIX, "lm_head.", "model.x_embedder.", "model.t_embedder1.", "model.final_layer2.", "model.repa_head.")


def read_state(path: str, device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    """The transformer's tensors, streamed straight to device; floats cast to dtype."""
    state = {}
    OstrisModelMixin._readahead(path)
    with safe_open(path, "pt", device=str(device)) as f:
        for key in f.keys():
            if key.startswith(SKIPPED_PREFIXES):
                continue
            value = f.get_tensor(key)
            state[key] = value.to(dtype) if value.is_floating_point() else value
    return state


def read_vision(path: str) -> Dict[str, torch.Tensor]:
    """The checkpoint's vision tower, every tensor under its model.visual. key: cpu, bf16 (how the
    saves store it). Empty when the checkpoint has none."""
    state = {}
    with safe_open(path, "pt") as f:
        for key in f.keys():
            if key.startswith(VISION_PREFIX):
                value = f.get_tensor(key)
                state[key] = value.to(torch.bfloat16) if value.is_floating_point() else value
    return state


def cells_to_tokens(x: torch.Tensor, side: int) -> torch.Tensor:
    """(B, h, w, F) per code position -> (B, h/side * w/side, side^2 * F): the positions of each token, row major."""
    b, h, w, f = x.shape
    x = x.view(b, h // side, side, w // side, side, f).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, (h // side) * (w // side), side * side * f)


def tokens_to_cells(x: torch.Tensor, height: int, width: int, side: int) -> torch.Tensor:
    """(B, height * width, side^2 * F) per token -> (B, height * side * width * side, F) per code position, raster order."""
    b = x.shape[0]
    x = x.view(b, height, width, side, side, -1).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, height * side * width * side, -1)


def mrope(pos: torch.Tensor, head_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """pos (3, B, N): (t, h, w) per token -> fp32 cos, sin (B, 1, N, head_dim), Qwen3-VL's
    interleaved 3 axis rope."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, head_dim, 2, device=pos.device, dtype=torch.float32) / head_dim))
    freqs = pos.float().unsqueeze(-1) * inv_freq  # (3, B, N, head_dim / 2)
    mixed = freqs[0].clone()
    for axis in (1, 2):
        index = slice(axis, MROPE_SECTION[axis] * 3, 3)
        mixed[..., index] = freqs[axis][..., index]
    angles = torch.cat((mixed, mixed), -1).unsqueeze(1)
    return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        return (x * self.weight.float()).to(out_dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.kv_groups = heads // kv_heads
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int, hidden: int):
        super().__init__()
        self.self_attn = Attention(dim, heads, kv_heads, head_dim)
        self.mlp = MLP(dim, hidden)
        self.input_layernorm = RMSNorm(dim)
        self.post_attention_layernorm = RMSNorm(dim)

    def forward(self, x, cos, sin, mask, ctx_k=None, ctx_v=None):
        """x (B, N, dim) fp32 stream; cos / sin (B, 1, N, head_dim) fp32; mask bool, broadcastable
        to (B, heads, N, T + N), True = may attend; ctx_k / ctx_v (B, kv_heads, T, head_dim) keys /
        values put before the tokens' own, or None (T = 0; its own compile on purpose)
        -> (x, this block's own keys, values (B, kv_heads, N, head_dim) in the weight dtype)."""
        attn, mlp = self.self_attn, self.mlp
        dtype = self.input_layernorm.weight.dtype
        y = self.input_layernorm(x, dtype)
        shape = (y.shape[0], y.shape[1], -1, attn.head_dim)
        q = _rotate(attn.q_norm(attn.q_proj(y).view(shape), torch.float32).transpose(1, 2), cos, sin).to(dtype)
        k = _rotate(attn.k_norm(attn.k_proj(y).view(shape), torch.float32).transpose(1, 2), cos, sin).to(dtype)
        v = attn.v_proj(y).view(shape).transpose(1, 2)
        keys, values = (k, v) if ctx_k is None else (torch.cat((ctx_k, k), 2), torch.cat((ctx_v, v), 2))
        keys = keys.repeat_interleave(attn.kv_groups, 1)
        values = values.repeat_interleave(attn.kv_groups, 1)
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        x = x + attn.o_proj(out.transpose(1, 2).flatten(2)).float()
        y = self.post_attention_layernorm(x, dtype)
        x = x + mlp.down_proj(F.silu(mlp.gate_proj(y)) * mlp.up_proj(y)).float()
        return x, k, v


class LanguageModel(nn.Module):
    def __init__(self, vocab: int, dim: int, depth: int, heads: int, kv_heads: int, head_dim: int, hidden: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([Block(dim, heads, kv_heads, head_dim, hidden) for _ in range(depth)])
        self.norm = RMSNorm(dim)


class MGITCore(nn.Module):
    def __init__(self, shapes: Dict[str, Tuple[int, ...]]):
        super().__init__()
        lm = "language_model."
        vocab, dim = shapes[lm + "embed_tokens.weight"]
        depth = 1 + max(int(k.split(".")[2]) for k in shapes if k.startswith(lm + "layers."))
        head_dim = shapes[lm + "layers.0.self_attn.q_norm.weight"][0]
        heads = shapes[lm + "layers.0.self_attn.q_proj.weight"][0] // head_dim
        kv_heads = shapes[lm + "layers.0.self_attn.k_proj.weight"][0] // head_dim
        hidden = shapes[lm + "layers.0.mlp.gate_proj.weight"][0]
        self.language_model = LanguageModel(vocab, dim, depth, heads, kv_heads, head_dim, hidden)
        self.head_dim = head_dim
        self.code_in = nn.Linear(shapes["code_in.weight"][1], dim)
        self.code_proj = nn.Linear(dim, shapes["code_proj.weight"][0])
        self.code_head = nn.Linear(shapes["code_head.weight"][1], shapes["code_head.weight"][0], bias=False)
        self.register_buffer("code_levels", torch.zeros(shapes["code_levels"][0], dtype=torch.long))
        self.register_buffer("code_groups", torch.ones((), dtype=torch.long))


class MGITTransformer(nn.Module, OstrisModelMixin):
    def __init__(self, shapes: Dict[str, Tuple[int, ...]]):
        super().__init__()
        self.model = MGITCore(shapes)
        self.gradient_checkpointing = False

    @classmethod
    def from_state(cls, state: Dict[str, torch.Tensor]) -> "MGITTransformer":
        """state: read_state's tensors (already on their device, in their dtype)."""
        if "model.code_in.weight" not in state:
            raise ValueError("not an Ostris MGIT checkpoint: it has no code layers (model.code_in / code_proj / code_head)")
        shapes = {k[len("model.") :]: tuple(v.shape) for k, v in state.items()}
        with torch.device("meta"):
            model = cls(shapes)
        model.load_state_dict(state, assign=True, strict=True)
        return model

    @classmethod
    def get_transformer_block_names(cls) -> Optional[List[str]]:
        return ["model.language_model.layers"]

    @classmethod
    def get_quantization_exclude_modules(cls) -> Optional[List[str]]:
        return ["*code_in", "*code_proj", "*code_head"]

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    @property
    def device(self) -> torch.device:
        return self.model.language_model.norm.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.language_model.norm.weight.dtype

    @property
    def code_groups(self) -> int:
        """codes per code position"""
        return int(self.model.code_groups)

    @property
    def code_side(self) -> int:
        """code positions per image token side"""
        cells = self.model.code_in.in_features // (int(self.model.code_levels.sum()) + 1)
        return math.isqrt(cells // self.code_groups)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def _run(self, x, cos, sin, mask, ctx_k=None, ctx_v=None, keep: bool = False):
        keys, values = [], []
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        for index, layer in enumerate(self.model.language_model.layers):
            args = (x, cos, sin, mask) if ctx_k is None else (x, cos, sin, mask, ctx_k[index], ctx_v[index])
            x, k, v = checkpoint(layer, *args, use_reentrant=False) if use_ckpt else layer(*args)
            if keep:
                keys.append(k)
                values.append(v)
        return x, keys, values

    def text_inputs(self, input_ids: torch.Tensor, vision=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """input_ids (B, T) -> (the prompt tokens entering the stack (B, T, dim) fp32, their rope
        positions (3, B, T): counting up on all three axes). vision: (tokens (B, grid_h * grid_w, dim),
        grid_h, grid_w) from the vision tower, the same grid in every row: they replace the prompt's
        <|image_pad|> tokens, and the positions are Qwen3-VL's: the image at (start, start + row,
        start + col), start = its first token's index, the text after it going on from
        start + max(grid_h, grid_w). Or a list of (rows (k,) long, tokens (k, grid_h * grid_w, dim),
        grid_h, grid_w): the batch rows that have an image, grouped by grid; the other rows are text alone."""
        batch, length = input_ids.shape
        device = input_ids.device
        x = self.model.language_model.embed_tokens(input_ids).float()
        pos = torch.arange(length, device=device).repeat(3, 1).unsqueeze(1)
        if vision is None:
            return x, pos.expand(3, batch, -1)
        groups = [(torch.arange(batch, device=device), *vision)] if isinstance(vision, tuple) else vision
        pos = pos.repeat(1, batch, 1)
        spots = input_ids == IMAGE_PAD_ID
        placed = torch.zeros_like(spots)
        for rows, tokens, grid_h, grid_w in groups:
            count = grid_h * grid_w
            start = int(spots[rows[0]].float().argmax())
            block = torch.zeros(length, dtype=torch.bool, device=device)
            block[start : start + count] = True
            if tokens.shape[1] != count or not bool((spots[rows] == block).all()):
                raise ValueError(f"the prompt needs one run of {count} <|image_pad|> tokens per row for a {grid_h} x {grid_w} vision grid")
            placed[rows] = block
            x = x.index_put((rows[:, None], torch.arange(start, start + count, device=device)[None]), tokens.to(x.dtype))
            row = torch.arange(grid_h, device=device).repeat_interleave(grid_w)
            col = torch.arange(grid_w, device=device).repeat(grid_h)
            pos[:, rows, start : start + count] = (start + torch.stack((torch.zeros_like(row), row, col)))[:, None]
            pos[:, rows, start + count :] = start + max(grid_h, grid_w) + torch.arange(length - start - count, device=device)
        if not bool((spots == placed).all()):
            raise ValueError("a prompt row has <|image_pad|> tokens and no vision tokens for them")
        return x, pos

    def encode_text(self, input_ids: torch.Tensor, valid: Optional[torch.Tensor] = None, vision=None) -> dict:
        """input_ids (B, T), RIGHT padded; valid (B, T) bool, None = no padding. Causal, so padding
        after a prompt never reaches it. vision: text_inputs'. -> {"k", "v": per block (B, kv_heads, T,
        head_dim), "valid"}: all the image pass needs of the text, independent of the image."""
        batch, length = input_ids.shape
        x, pos = self.text_inputs(input_ids, vision)
        cos, sin = mrope(pos, self.model.head_dim)
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril().view(1, 1, length, length)
        _, keys, values = self._run(x, cos, sin, causal, keep=True)
        if valid is None:
            valid = torch.ones(batch, length, dtype=torch.bool, device=x.device)
        return {"k": keys, "v": values, "valid": valid}

    @staticmethod
    def image_positions(batch: int, height: int, width: int, device) -> torch.Tensor:
        """(3, B, height * width): (t, h, w) = (IMAGE_POS, IMAGE_POS + row, IMAGE_POS + col)."""
        rows = torch.arange(height, device=device).repeat_interleave(width)
        cols = torch.arange(width, device=device).repeat(height)
        pos = torch.stack((torch.zeros_like(rows), rows, cols)) + IMAGE_POS
        return pos.unsqueeze(1).expand(3, batch, -1)

    def cell_features(self, indices: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        """indices (...) code ids, known (...) bool -> (..., sum(levels) + 1) fp32: one 1 per digit of a
        known cell, or the last feature alone on a masked one."""
        levels = self.model.code_levels
        basis = torch.cumprod(torch.cat((levels.new_ones(1), levels[:-1])), 0)
        digits = torch.div(indices.unsqueeze(-1), basis, rounding_mode="floor") % levels
        offset = torch.cumsum(levels, 0) - levels
        hot = torch.zeros(*indices.shape, int(levels.sum()) + 1, device=indices.device)
        hot.scatter_(-1, digits + offset, 1.0)
        hot = hot * known.unsqueeze(-1)
        hot[..., -1] = (~known).float()
        return hot

    def code_logits(self, states: torch.Tensor) -> torch.Tensor:
        return self.model.code_head(states.to(self.dtype)).float()

    def forward_image(self, indices: torch.Tensor, known: torch.Tensor, text: dict) -> torch.Tensor:
        """indices (B, h, w, groups) code ids on the code grid; known the same shape, bool: decided
        cells (the ids of the rest are ignored); text: encode_text's result -> (B, cells, head_dim)
        per cell in the order of indices.flatten(1), the state code_logits reads."""
        x, height, width = self._embed_cells(indices, known)
        cos, sin = mrope(self.image_positions(x.shape[0], height, width, x.device), self.model.head_dim)
        image_valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        mask = torch.cat((text["valid"], image_valid), 1)[:, None, None, :]
        x, _, _ = self._run(x.float(), cos, sin, mask, text["k"], text["v"])
        return self._cell_states(self.model.language_model.norm(x, self.dtype), height, width)

    def forward_joint(self, indices: torch.Tensor, known: torch.Tensor, input_ids: torch.Tensor, valid: Optional[torch.Tensor] = None, vision=None) -> torch.Tensor:
        """forward_image(indices, known, encode_text(input_ids, valid, vision)) with the text and the
        image tokens as one sequence: the block runs once per layer, with one set of inputs."""
        batch, length = input_ids.shape
        device = input_ids.device
        x, height, width = self._embed_cells(indices, known)
        tokens = x.shape[1]
        text, text_pos = self.text_inputs(input_ids, vision)
        x = torch.cat((text, x.float()), 1)
        cos, sin = mrope(torch.cat((text_pos, self.image_positions(batch, height, width, device)), 2), self.model.head_dim)
        if valid is None:
            valid = torch.ones(batch, length, dtype=torch.bool, device=device)
        total = length + tokens
        # text rows: causal over the text (padding included, so no row is empty); image rows: the valid text + the image
        mask = torch.zeros(batch, 1, total, total, dtype=torch.bool, device=device)
        mask[:, :, :length, :length] = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        mask[:, :, length:, :length] = valid[:, None, None, :]
        mask[:, :, length:, length:] = True
        x, _, _ = self._run(x, cos, sin, mask)
        return self._cell_states(self.model.language_model.norm(x[:, length:], self.dtype), height, width)

    def _embed_cells(self, indices: torch.Tensor, known: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """-> the image tokens entering the stack (B, height * width, dim), height, width"""
        side = self.code_side
        features = self.cell_features(indices, known).flatten(-2)  # a position's codes side by side
        x = self.model.code_in(cells_to_tokens(features, side).to(self.dtype))
        return x, indices.shape[1] // side, indices.shape[2] // side

    def _cell_states(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """the final normed image tokens -> (B, cells, head_dim) per cell"""
        cells = tokens_to_cells(self.model.code_proj(x), height, width, self.code_side)
        return cells.reshape(x.shape[0], -1, self.model.code_head.in_features)
