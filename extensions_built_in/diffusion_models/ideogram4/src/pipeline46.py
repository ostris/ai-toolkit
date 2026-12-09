"""Reference-image helpers and the sampler for Ideogram 4.6.

Ideogram 4.6 is the Ideogram 4 backbone plus reference images: each reference is
VAE-encoded, normalized with the same latent statistics as the output latents,
and grouped into 4x4 latent patches (one token per 32x32 pixels) that join the
packed sequence between the text and the output image tokens. Sampling is
CFG-free by default (the released model is a 12-step distillation).
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from diffusers.utils.torch_utils import randn_tensor

from .pipeline import (
    get_ideogram4_sigmas,
    pad_text_features,
    predict_velocity,
    unpatchify_latents,
)

# reference tokens are 4x4 latent patches: 32 pixels a side
REFERENCE_PATCH_SIZE = 4
REFERENCE_PIXELS = 32
MAX_REFERENCE_TOKENS = 20480

# V4_6_TURBO_12 preset
DEFAULT_SCHEDULE_MU = 1.25
DEFAULT_SCHEDULE_STD = 2.25
DEFAULT_SCHEDULE_ALPHA = 0.25


def prepare_reference_image(
    image: torch.Tensor, budget_pixels: int, match: bool
) -> torch.Tensor:
    """Put a ``(1, C, H, W)`` reference in [0, 1] on the 32 px reference grid.

    ``match`` scales it to ``budget_pixels`` of area (its own aspect kept);
    otherwise it is only shrunk when larger than the budget.
    """
    height, width = image.shape[-2:]
    scale = math.sqrt(budget_pixels / float(height * width))
    if not match:
        scale = min(1.0, scale)
    new_height = max(REFERENCE_PIXELS, int(height * scale) // REFERENCE_PIXELS * REFERENCE_PIXELS)
    new_width = max(REFERENCE_PIXELS, int(width * scale) // REFERENCE_PIXELS * REFERENCE_PIXELS)
    if (new_height, new_width) == (height, width):
        return image
    image = F.interpolate(
        image.float(),
        size=(new_height, new_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    return image.clamp(0.0, 1.0)


def patchify_reference_latents(
    latents: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Normalized ``(1, 128, gh, gw)`` output-layout latents -> reference tokens.

    Returns ``(grid_h * grid_w, 512)`` tokens with (patch row, patch col,
    channel) packed channel-fastest, plus the ``(grid_h, grid_w)`` token grid.
    """
    z = unpatchify_latents(latents)  # (1, ae_ch, H8, W8), still normalized
    _, ae_ch, latent_h, latent_w = z.shape
    p = REFERENCE_PATCH_SIZE
    grid_h, grid_w = latent_h // p, latent_w // p
    z = z.view(1, ae_ch, grid_h, p, grid_w, p)
    z = z.permute(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, p * p * ae_ch)
    return z, (grid_h, grid_w)


class Ideogram46Pipeline:
    """Flow-matching sampler for Ideogram 4.6 previews / generation."""

    def __init__(self, model):
        # ``model`` is the Ideogram46Model, reused for its encode/decode helpers.
        self.model = model

    @property
    def device(self):
        return self.model.device_torch

    def to(self, *args, **kwargs):
        return self

    @torch.no_grad()
    def __call__(
        self,
        conditional_embeds,
        unconditional_embeds,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 12,
        guidance_scale: float = 1.0,
        latents: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        ref_tokens: Optional[List[Optional[torch.Tensor]]] = None,
        ref_grids: Optional[List[List[tuple[int, int]]]] = None,
        **kwargs,
    ) -> List[Image.Image]:
        model = self.model
        device = model.device_torch
        dtype = model.torch_dtype
        transformer = model.transformer
        model_kwargs = model.model_config.model_kwargs

        sigmas = get_ideogram4_sigmas(
            num_inference_steps,
            width,
            height,
            mu=float(model_kwargs.get("ideogram_schedule_mu", DEFAULT_SCHEDULE_MU)),
            std=float(model_kwargs.get("ideogram_schedule_std", DEFAULT_SCHEDULE_STD)),
            alpha=float(
                model_kwargs.get("ideogram_schedule_alpha", DEFAULT_SCHEDULE_ALPHA)
            ),
            device=device,
        )

        pixels_per_token = model.vae_scale_factor * model.patch_size
        gh = height // pixels_per_token
        gw = width // pixels_per_token

        if latents is None:
            latents = randn_tensor(
                (1, transformer.config.in_channels, gh, gw),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
        latents = latents.to(device, dtype=torch.float32) * sigmas[0]

        has_refs = ref_tokens is not None and any(
            r is not None and r.shape[0] > 0 for r in ref_tokens
        )
        cond_feats, cond_mask = pad_text_features(
            model.text_features_for_references(conditional_embeds, ref_tokens),
            device,
            dtype,
        )
        # The released model samples without guidance. A LoRA trained with
        # caption dropout can use it: the extra pass swaps in the negative
        # prompt and keeps the references.
        do_cfg = guidance_scale > 1.0
        if do_cfg:
            uncond_feats, uncond_mask = pad_text_features(
                model.text_features_for_references(unconditional_embeds, ref_tokens),
                device,
                dtype,
            )
        refs = dict(ref_tokens=ref_tokens, ref_grids=ref_grids) if has_refs else {}

        for sigma, sigma_next in zip(sigmas[:-1], sigmas[1:]):
            t01 = sigma.expand(latents.shape[0])
            v = predict_velocity(
                transformer, latents.to(dtype), t01, cond_feats, cond_mask, **refs
            )
            if do_cfg:
                v_uncond = predict_velocity(
                    transformer, latents.to(dtype), t01, uncond_feats, uncond_mask, **refs
                )
                v = v_uncond + guidance_scale * (v - v_uncond)
            latents = latents + v.to(torch.float32) * (sigma_next - sigma)

        images = model.decode_latents(latents, device=device, dtype=dtype)
        images = images.float().clamp(-1.0, 1.0)
        images = ((images + 1.0) * 127.5).round().to(torch.uint8)
        images = images.permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(arr) for arr in images]
