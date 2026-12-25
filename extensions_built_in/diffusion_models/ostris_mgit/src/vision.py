"""The checkpoint's Qwen3-VL vision tower, for image prompts: the image at about VISION_PX x VISION_PX
px of area (aspect kept, sides multiples of 32) -> one token of the stack's width per 32 px, which
goes into the prompt at its <|image_pad|> tokens (transformer.py text_inputs). The model is
transformers' Qwen3VLVisionModel built from the checkpoint's model.visual.* tensors; its deepstack
mergers are loaded and not used. Frozen, bf16.
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

VISION_PREFIX = "model.visual."
VISION_PX = 384  # an image prompt goes into the tower at about this size
VISION_HEADS = 16  # every Qwen3-VL size; no tensor shape gives it


def vision_size(height: int, width: int) -> Tuple[int, int]:
    """an image's size -> (height, width) it goes into the tower at"""
    ratio = width / height
    w = math.sqrt(VISION_PX * VISION_PX * ratio)
    return max(32, int(w / ratio / 32) * 32), max(32, int(w / 32) * 32)


def patchify(images: torch.Tensor, patch: int, frames: int, merge: int) -> torch.Tensor:
    """(B, 3, H, W) -> (B * H/patch * W/patch, 3 * frames * patch * patch): the image repeated over the
    temporal patch, the patches of each merge x merge group together, groups row major (the Qwen
    image processor's order)."""
    b, c, h, w = images.shape
    gh, gw = h // patch, w // patch
    x = images[:, None].expand(-1, frames, -1, -1, -1)
    x = x.reshape(b, frames, c, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(b * gh * gw, c * frames * patch * patch)


class VisionTower:
    """Outside the module tree, like the tokenizer: never trained or quantized."""

    def __init__(self, state: Dict[str, torch.Tensor], device):
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel, Qwen3VLVisionRotaryEmbedding

        state = {key[len(VISION_PREFIX) :]: value for key, value in state.items()}
        positions, hidden = state["pos_embed.weight"].shape
        patch = state["patch_embed.proj.weight"].shape  # (hidden, channels, frames, patch, patch)
        mergers = len({key.split(".")[1] for key in state if key.startswith("deepstack_merger_list.")})
        config = Qwen3VLVisionConfig(
            depth=1 + max(int(key.split(".")[1]) for key in state if key.startswith("blocks.")),
            hidden_size=hidden,
            intermediate_size=state["blocks.0.mlp.linear_fc1.weight"].shape[0],
            num_heads=VISION_HEADS,
            in_channels=patch[1],
            patch_size=patch[-1],
            temporal_patch_size=patch[2],
            spatial_merge_size=math.isqrt(state["merger.linear_fc1.weight"].shape[1] // hidden),
            out_hidden_size=state["merger.linear_fc2.weight"].shape[0],
            num_position_embeddings=positions,
            # which blocks feed the deepstack mergers is in no tensor shape; their output is not used
            deepstack_visual_indexes=tuple(range(mergers)),
        )
        with torch.device("meta"):
            model = Qwen3VLVisionModel(config)
        model.load_state_dict({key: value.to(device, torch.bfloat16) for key, value in state.items()}, assign=True, strict=True)
        # not in the state: still on the meta device
        model.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(hidden // VISION_HEADS // 2).to(device)
        self.model = model.eval().requires_grad_(False)
        self.config = config
        self.device = device

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """images (B, 3, H, W) in [0, 1] -> (tokens (B, grid_h * grid_w, out_hidden_size) fp32 row
        major, grid_h, grid_w)."""
        cfg = self.config
        height, width = vision_size(images.shape[2], images.shape[3])
        x = images.to(self.device, torch.float32)
        if x.shape[2:] != (height, width):
            x = F.interpolate(x, size=(height, width), mode="bicubic", antialias=True).clamp(0, 1)
        x = (x - 0.5) / 0.5
        cell = cfg.patch_size * cfg.spatial_merge_size
        grid_h, grid_w = height // cell, width // cell
        grid = torch.tensor([[1, height // cfg.patch_size, width // cfg.patch_size]] * x.shape[0], dtype=torch.long, device=self.device)
        out = self.model(patchify(x, cfg.patch_size, cfg.temporal_patch_size, cfg.spatial_merge_size), grid).pooler_output
        return out.float().view(x.shape[0], grid_h * grid_w, -1), grid_h, grid_w
