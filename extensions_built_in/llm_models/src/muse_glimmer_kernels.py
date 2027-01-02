"""Fused Triton kernel for the Muse Glimmer decode path. Inference only: falls back to the
eager formulation under autograd and where the fused kernels do not run."""

import torch

from .qwen38_kernels import fused_ok

_kernel = None


def _get():
    global _kernel
    if _kernel is not None:
        return _kernel
    import triton
    import triton.language as tl

    @triton.jit
    def sandwich_norm_kernel(h_ptr, x_ptr, w1_ptr, w2_ptr, hout_ptr, y_ptr, D, eps1, eps2, BLOCK: tl.constexpr):
        # one row per program: h_new = h + rmsnorm(x) * (1 + w1), y = rmsnorm(h_new) * (1 + w2),
        # rounded to the storage dtype wherever the separate ops would be
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
        x = x * (1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps1)) * w1
        x = x.to(hout_ptr.dtype.element_ty).to(tl.float32)
        h = tl.load(h_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        hn = (h + x).to(hout_ptr.dtype.element_ty)
        tl.store(hout_ptr + row * D + offs, hn, mask=mask)
        hf = hn.to(tl.float32)
        w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
        y = hf * (1.0 / tl.sqrt(tl.sum(hf * hf, axis=0) / D + eps2)) * w2
        tl.store(y_ptr + row * D + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    _kernel = sandwich_norm_kernel
    return _kernel


@torch.library.custom_op("ostris::muse_sandwich_norm", mutates_args=())
def _sandwich_norm_op(
    h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, eps1: float, eps2: float
) -> list[torch.Tensor]:
    d = h.shape[-1]
    h2 = h.reshape(-1, d).contiguous()
    x2 = x.reshape(-1, d).contiguous()
    hout, y = torch.empty_like(h2), torch.empty_like(h2)
    _get()[(h2.shape[0],)](h2, x2, w1, w2, hout, y, d, eps1, eps2, BLOCK=1 << (d - 1).bit_length(), num_warps=8)
    return [hout.view(h.shape), y.view(h.shape)]


@_sandwich_norm_op.register_fake
def _sandwich_norm_fake(h, x, w1, w2, eps1, eps2):
    return [torch.empty_like(h), torch.empty_like(h)]


def sandwich_norm(h: torch.Tensor, x: torch.Tensor, post_norm, pre_norm):
    """(h + post_norm(x), pre_norm(h + post_norm(x))) for two CenteredRMSNorm modules."""
    if fused_ok(h) and h.shape[-1] <= 16384 and h.dtype == x.dtype:
        return tuple(_sandwich_norm_op(h, x, post_norm.weight, pre_norm.weight, post_norm.eps, pre_norm.eps))
    h = h + post_norm(x)
    return h, pre_norm(h)
