"""Feature loss through SigLIP 2 NaFlex base: the recipe of toolkit's DiffusionFeatureExtractor4 (one
bilinear resize down to at most MAX_PATCHES patches, the penultimate layer's patch features, MSE), on
a predicted image against the real one. The gradient goes back through the encoder to the prediction.
One difference: the patches are laid out the way SigLIP's own processor lays them out."""

import math

import torch
import torch.nn.functional as F

SIGLIP_REPO = "google/siglip2-base-patch16-naflex"
MAX_PATCHES = 1024  # 512 x 512 px for a square image


def _target_hw(h: int, w: int, patch: int, max_patches: int, eps: float = 1e-5):
    """NaFlex's size: the largest scale of (h, w), snapped up to the patch, within max_patches."""

    def _snap(x, s):
        x = math.ceil((x * s) / patch) * patch
        return max(patch, int(x))

    lo, hi = eps / 10, 1.0
    while hi - lo >= eps:
        mid = (lo + hi) / 2
        th, tw = _snap(h, mid), _snap(w, mid)
        if (th // patch) * (tw // patch) <= max_patches:
            lo = mid
        else:
            hi = mid
    return _snap(h, lo), _snap(w, lo)


class SiglipFeatureLoss:
    """Not an nn.Module: the encoder is never trained, saved or quantized."""

    def __init__(self, device, dtype=torch.bfloat16):
        from transformers import Siglip2VisionModel

        self.encoder = Siglip2VisionModel.from_pretrained(SIGLIP_REPO, ignore_mismatched_sizes=True).to(device, dtype=dtype)
        self.encoder.eval().requires_grad_(False)
        self.patch = int(self.encoder.config.patch_size)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [-1, 1], which is SigLIP's own normalization (mean 0.5, std 0.5) -> the
        penultimate layer's patch features (B, patches, dim)."""
        param = next(self.encoder.parameters())
        images = images.to(param.device, param.dtype).clamp(-1.0, 1.0)
        h, w = _target_hw(images.shape[2], images.shape[3], self.patch, MAX_PATCHES)
        images = F.interpolate(images, size=(h, w), mode="bilinear", align_corners=False)
        # a patch is flattened (row, col, channel), as SigLIP's processor does it: F.unfold's (channel, row, col) is not that
        patches = images.unfold(2, self.patch, self.patch).unfold(3, self.patch, self.patch).permute(0, 2, 3, 4, 5, 1).flatten(3).flatten(1, 2)
        batch, count = patches.shape[:2]
        out = self.encoder(
            pixel_values=patches,
            pixel_attention_mask=torch.ones(batch, count, dtype=torch.long, device=patches.device),
            spatial_shapes=torch.tensor([[h // self.patch, w // self.patch]], dtype=torch.int32, device=patches.device).repeat(batch, 1),
            output_hidden_states=True,
        )
        return out["hidden_states"][-2]

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            want = self.features(target)
        return F.mse_loss(self.features(pred).float(), want.float())
