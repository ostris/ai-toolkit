"""Fused Triton kernels for the Qwen4 text stack. Every op has an eager formulation
that is the definition (training, CPU, no triton); the kernels are the no-grad GPU
fast path of the same math.

  hc_norm      pending residual injection + per-branch RMSNorm + block inject weights
  hc_mix       sigmoid(gate) * normed, mean over the hyper-connection branches
  router_topk  softmax over the expert logits, top-k, renormalize
  router_*     decode router: logits GEMV, then selection with the shared gate as a slot
  expert_*     W4A8 codebook expert bank: grouped GEMM by expert (prefill / training)
               and per-(token, slot) GEMV (decode)
"""

from typing import Optional

import torch
import torch.nn.functional as F

from toolkit.util.convrot_quant import _import_triton, _triton_available, quantize_int8_rows_fused
from toolkit.util.convrot_w4a8_quant import W4A8_SAT, _w4a8_act_quant_op, unpack_w4a8_eager

_kernels = None


def _get():
    global _kernels
    if _kernels is not None:
        return _kernels
    triton, tl, libdevice = _import_triton()

    if torch.version.hip is None:

        @triton.jit
        def _sat_s8(v):
            return tl.inline_asm_elementwise(
                "cvt.rni.sat.s8.f32 $0, $1;", "=r,r", [v], dtype=tl.int32, is_pure=True, pack=1
            )

    else:

        @triton.jit
        def _sat_s8(v):
            # no PTX on ROCm: the same rounding and saturation in two steps
            return tl.clamp(libdevice.rint(v), -128.0, 127.0).to(tl.int32)

    @triton.jit
    def _grid(v, SAT: tl.constexpr):
        # codebook level * group scale -> int8 grid value (int32)
        if SAT:
            return _sat_s8(v)
        else:
            return tl.clamp(libdevice.rint(v), -127.0, 127.0).to(tl.int32)

    @triton.jit
    def hc_norm_kernel(
        h_ptr, y_ptr, pinj_ptr, w_ptr, iw_ptr, hout_ptr, n_ptr, inj_ptr,
        eps,
        D: tl.constexpr, HC: tl.constexpr, HAS_PENDING: tl.constexpr, HAS_INJECT: tl.constexpr,
    ):
        # one token per program. h [R, HC*D] hyper stream; optional pending block output
        # y [R, D] with injection weights pinj [R, HC] is added first (h_new written to
        # hout). normed = per-branch rmsnorm(h_new) * (1 + w). inj = 2 * sigmoid(
        # (normed . iw[j]) / HC) for the HC rows of the block inject weight.
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        if HAS_PENDING:
            y = tl.load(y_ptr + row * D + offs).to(tl.float32)
        dots = tl.zeros((HC,), tl.float32)
        jj = tl.arange(0, HC)
        for b in tl.static_range(HC):
            h = tl.load(h_ptr + row * HC * D + b * D + offs).to(tl.float32)
            if HAS_PENDING:
                pj = tl.load(pinj_ptr + row * HC + b).to(tl.float32)
                h = (h + y * pj).to(hout_ptr.dtype.element_ty)
                tl.store(hout_ptr + row * HC * D + b * D + offs, h)
                h = h.to(tl.float32)
            var = tl.sum(h * h, axis=0) / D
            w = tl.load(w_ptr + b * D + offs).to(tl.float32) + 1.0
            n = (h * (1.0 / tl.sqrt(var + eps)) * w).to(n_ptr.dtype.element_ty)
            tl.store(n_ptr + row * HC * D + b * D + offs, n)
            if HAS_INJECT:
                nf = n.to(tl.float32)
                iw = tl.load(iw_ptr + jj[:, None] * (HC * D) + b * D + offs[None, :]).to(tl.float32)
                dots += tl.sum(iw * nf[None, :], axis=1)
        if HAS_INJECT:
            d = (dots.to(inj_ptr.dtype.element_ty).to(tl.float32)) / HC
            tl.store(inj_ptr + row * HC + jj, (2.0 * tl.sigmoid(d)).to(inj_ptr.dtype.element_ty))

    @triton.jit
    def hc_mix_kernel(g_ptr, n_ptr, o_ptr, D: tl.constexpr, HC: tl.constexpr, BLOCK: tl.constexpr):
        # out[row, c] = mean_b sigmoid(g[row, b, c]) * n[row, b, c]
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), tl.float32)
        for b in tl.static_range(HC):
            g = tl.load(g_ptr + row * HC * D + b * D + offs).to(tl.float32)
            n = tl.load(n_ptr + row * HC * D + b * D + offs).to(tl.float32)
            acc += (tl.sigmoid(g).to(n_ptr.dtype.element_ty).to(tl.float32) * n).to(n_ptr.dtype.element_ty).to(tl.float32)
        tl.store(o_ptr + row * D + offs, (acc / HC).to(o_ptr.dtype.element_ty))

    @triton.jit
    def router_topk_kernel(l_ptr, idx_ptr, wt_ptr, E: tl.constexpr, TOPK: tl.constexpr, NORM: tl.constexpr):
        # logits [R, E] -> top-k expert ids (int32) and softmax probabilities,
        # renormalized over the selection. Ties resolve to the lowest index (torch.topk).
        row = tl.program_id(0)
        offs = tl.arange(0, E)
        l = tl.load(l_ptr + row * E + offs).to(tl.float32)
        p = tl.exp(l - tl.max(l, axis=0))
        p = p / tl.sum(p, axis=0)
        total = 0.0
        work = p
        for j in tl.static_range(TOPK):
            best = tl.max(work, axis=0)
            pos = tl.min(tl.where(work == best, offs, E), axis=0)
            tl.store(idx_ptr + row * TOPK + j, pos)
            tl.store(wt_ptr + row * TOPK + j, best)
            total += best
            work = tl.where(offs == pos, -1.0, work)
        if NORM:
            j2 = tl.arange(0, TOPK)
            w = tl.load(wt_ptr + row * TOPK + j2)
            tl.store(wt_ptr + row * TOPK + j2, w / total)

    @triton.jit
    def router_logits_kernel(
        x_ptr, w_ptr, l_ptr, H, NROWS,
        BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        # decode router logits: program (token, row tile) of W [NROWS, H] x, accumulated in
        # fp32 and rounded to the activation dtype, as the linear it replaces
        row = tl.program_id(0)
        offs_e = tl.program_id(1) * BLOCK_E + tl.arange(0, BLOCK_E)
        mask_e = offs_e < NROWS
        acc = tl.zeros((BLOCK_E,), tl.float32)
        for k0 in range(0, H, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(x_ptr + row * H + offs_k).to(tl.float32)
            w = tl.load(w_ptr + offs_e[:, None] * H + offs_k[None, :], mask=mask_e[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        tl.store(l_ptr + row * NROWS + offs_e, acc.to(x_ptr.dtype.element_ty).to(tl.float32), mask=mask_e)

    @triton.jit
    def router_select_kernel(l_ptr, idx_ptr, wt_ptr, E: tl.constexpr, TOPK: tl.constexpr, NORM: tl.constexpr):
        # logits fp32 [R, E + 1] -> slots 0..TOPK-1: softmax over the E experts, top-k
        # (+ renorm); slot TOPK = (E, sigmoid(logit E)), the shared expert's gate
        row = tl.program_id(0)
        offs = tl.arange(0, E)
        S: tl.constexpr = TOPK + 1
        l = tl.load(l_ptr + row * (E + 1) + offs)
        p = tl.exp(l - tl.max(l, axis=0))
        p = p / tl.sum(p, axis=0)
        total = 0.0
        work = p
        for j in tl.static_range(TOPK):
            best = tl.max(work, axis=0)
            pos = tl.min(tl.where(work == best, offs, E), axis=0)
            tl.store(idx_ptr + row * S + j, pos)
            tl.store(wt_ptr + row * S + j, best)
            total += best
            work = tl.where(offs == pos, -1.0, work)
        if NORM:
            j2 = tl.arange(0, TOPK)
            wsel = tl.load(wt_ptr + row * S + j2)
            tl.store(wt_ptr + row * S + j2, wsel / total)
        tl.store(idx_ptr + row * S + TOPK, E)
        tl.store(wt_ptr + row * S + TOPK, tl.sigmoid(tl.load(l_ptr + row * (E + 1) + E)))

    @triton.jit
    def grouped_w4a8_kernel(
        xq_ptr, xs_ptr, q_ptr, s_ptr, cb_ptr, ws_ptr, offs_ptr, y_ptr,
        K: tl.constexpr, N: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SAT: tl.constexpr,
    ):
        # rows sorted by expert; program (expert, N tile) runs that expert's row range
        # against its decoded int8-grid weight tile. xq int8 [R, K] rotated activations,
        # xs fp32 [R] row scales, bank codes [E, N, K/2], group scales [E, N, K/16] fp8,
        # channel scales [E, N] fp32.
        e = tl.program_id(0)
        nb = tl.program_id(1)
        start = tl.load(offs_ptr + e)
        end = tl.load(offs_ptr + e + 1)
        if start == end:
            return
        KH: tl.constexpr = K // 2
        G: tl.constexpr = K // 16
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        e64 = e.to(tl.int64)
        base_q = q_ptr + e64 * (N * KH)
        base_s = s_ptr + e64 * (N * G)
        ws = tl.load(ws_ptr + e64 * N + offs_n, mask=n_mask, other=0.0)
        offs_kh = tl.arange(0, BLOCK_K // 2)
        for m0 in range(start, end, BLOCK_M):
            offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
            m_mask = offs_m < end
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k0 in range(0, K, BLOCK_K):
                bcol = k0 // 2 + offs_kh
                byte = tl.load(base_q + offs_n[:, None] * KH + bcol[None, :], mask=n_mask[:, None], other=0).to(tl.int32) & 0xFF
                s_u8 = tl.load(base_s + offs_n[:, None] * G + (bcol // 8)[None, :], mask=n_mask[:, None], other=0)
                s = s_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                ql = _grid(tl.load(cb_ptr + (byte & 0xF)) * s, SAT).to(tl.bfloat16)
                qh = _grid(tl.load(cb_ptr + ((byte >> 4) & 0xF)) * s, SAT).to(tl.bfloat16)
                xe = tl.load(xq_ptr + offs_m[:, None] * K + (2 * bcol)[None, :], mask=m_mask[:, None], other=0).to(tl.bfloat16)
                xo = tl.load(xq_ptr + offs_m[:, None] * K + (2 * bcol + 1)[None, :], mask=m_mask[:, None], other=0).to(tl.bfloat16)
                acc = tl.dot(xe, tl.trans(ql), acc)
                acc = tl.dot(xo, tl.trans(qh), acc)
            xs = tl.load(xs_ptr + offs_m, mask=m_mask, other=0.0)
            out = acc * xs[:, None] * ws[None, :]
            tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], out.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def grouped_w4a8_t_kernel(
        gy_ptr, q_ptr, s_ptr, cb_ptr, ws_ptr, offs_ptr, gx_ptr,
        K: tl.constexpr, N: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SAT: tl.constexpr,
    ):
        # backward of grouped_w4a8 wrt the (rotated) activations, straight through the
        # activation quantization: gx[m, k] = sum_n gy[m, n] * ws[n] * w8[e, n, k]
        e = tl.program_id(0)
        kb = tl.program_id(1)
        start = tl.load(offs_ptr + e)
        end = tl.load(offs_ptr + e + 1)
        if start == end:
            return
        KH: tl.constexpr = K // 2
        G: tl.constexpr = K // 16
        e64 = e.to(tl.int64)
        base_q = q_ptr + e64 * (N * KH)
        base_s = s_ptr + e64 * (N * G)
        bcol = kb * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
        for m0 in range(start, end, BLOCK_M):
            offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
            m_mask = offs_m < end
            acc_e = tl.zeros((BLOCK_M, BLOCK_K // 2), dtype=tl.float32)
            acc_o = tl.zeros((BLOCK_M, BLOCK_K // 2), dtype=tl.float32)
            for n0 in range(0, N, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                byte = tl.load(base_q + offs_n[:, None] * KH + bcol[None, :]).to(tl.int32) & 0xFF
                s_u8 = tl.load(base_s + offs_n[:, None] * G + (bcol // 8)[None, :])
                s = s_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                ql = _grid(tl.load(cb_ptr + (byte & 0xF)) * s, SAT).to(tl.bfloat16)
                qh = _grid(tl.load(cb_ptr + ((byte >> 4) & 0xF)) * s, SAT).to(tl.bfloat16)
                ws = tl.load(ws_ptr + e64 * N + offs_n)
                gy = tl.load(gy_ptr + offs_m[:, None] * N + offs_n[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
                gy = (gy * ws[None, :]).to(tl.bfloat16)
                acc_e = tl.dot(gy, ql, acc_e)
                acc_o = tl.dot(gy, qh, acc_o)
            tl.store(gx_ptr + offs_m[:, None] * K + (2 * bcol)[None, :], acc_e.to(gx_ptr.dtype.element_ty), mask=m_mask[:, None])
            tl.store(gx_ptr + offs_m[:, None] * K + (2 * bcol + 1)[None, :], acc_o.to(gx_ptr.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit
    def expert_gu_kernel(
        xq_ptr, xs_ptr, idx_ptr, q_ptr, s_ptr, cb_ptr, ws_ptr, o_ptr,
        K: tl.constexpr, I: tl.constexpr, S: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SAT: tl.constexpr,
    ):
        # decode: one (token, slot) pair x hidden tile per program. silu(gate) * up of the
        # pair's expert from the packed gate_up bank [E, 2I, K/2] (gate rows first), int32
        # multiply-accumulate against the token's int8 activation row. out [pairs, I].
        pair = tl.program_id(0)
        nb = tl.program_id(1)
        row = pair // S
        e = tl.load(idx_ptr + pair).to(tl.int64)
        KH: tl.constexpr = K // 2
        G: tl.constexpr = K // 16
        N: tl.constexpr = 2 * I
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < I
        base_q = q_ptr + e * (N * KH)
        base_s = s_ptr + e * (N * G)
        acc_g = tl.zeros((BLOCK_N, BLOCK_K // 2), tl.int32)
        acc_u = tl.zeros((BLOCK_N, BLOCK_K // 2), tl.int32)
        for k0 in range(0, K, BLOCK_K):
            bcol = k0 // 2 + tl.arange(0, BLOCK_K // 2)
            xe = tl.load(xq_ptr + row * K + 2 * bcol).to(tl.int32)
            xo = tl.load(xq_ptr + row * K + 2 * bcol + 1).to(tl.int32)
            byte = tl.load(base_q + offs_n[:, None] * KH + bcol[None, :], mask=mask_n[:, None], other=0).to(tl.int32) & 0xFF
            s = tl.load(base_s + offs_n[:, None] * G + (bcol // 8)[None, :], mask=mask_n[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            acc_g += _grid(tl.load(cb_ptr + (byte & 0xF)) * s, SAT) * xe[None, :] + _grid(tl.load(cb_ptr + ((byte >> 4) & 0xF)) * s, SAT) * xo[None, :]
            byte = tl.load(base_q + (offs_n + I)[:, None] * KH + bcol[None, :], mask=mask_n[:, None], other=0).to(tl.int32) & 0xFF
            s = tl.load(base_s + (offs_n + I)[:, None] * G + (bcol // 8)[None, :], mask=mask_n[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            acc_u += _grid(tl.load(cb_ptr + (byte & 0xF)) * s, SAT) * xe[None, :] + _grid(tl.load(cb_ptr + ((byte >> 4) & 0xF)) * s, SAT) * xo[None, :]
        xs = tl.load(xs_ptr + row)
        g = tl.sum(acc_g, axis=1).to(tl.float32) * (xs * tl.load(ws_ptr + e * N + offs_n, mask=mask_n, other=0.0))
        u = tl.sum(acc_u, axis=1).to(tl.float32) * (xs * tl.load(ws_ptr + e * N + I + offs_n, mask=mask_n, other=0.0))
        g = g.to(o_ptr.dtype.element_ty).to(tl.float32)
        u = u.to(o_ptr.dtype.element_ty).to(tl.float32)
        tl.store(o_ptr + pair * I + offs_n, (g * tl.sigmoid(g) * u).to(o_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def expert_down_kernel(
        hq_ptr, hs_ptr, idx_ptr, wt_ptr, q_ptr, s_ptr, cb_ptr, ws_ptr, o_ptr,
        K: tl.constexpr, N: tl.constexpr, S: tl.constexpr,
        BLOCK_N: tl.constexpr, SAT: tl.constexpr,
    ):
        # decode: out[token] = sum over its S slots of route_weight * (h_pair W_down[e]^T).
        # hq int8 [pairs, K] rotated expert hidden rows, hs fp32 [pairs] row scales.
        row = tl.program_id(0)
        nb = tl.program_id(1)
        KH: tl.constexpr = K // 2
        G: tl.constexpr = K // 16
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        bcol = tl.arange(0, KH)
        out = tl.zeros((BLOCK_N,), tl.float32)
        for sl in tl.static_range(S):
            pair = row * S + sl
            e = tl.load(idx_ptr + pair).to(tl.int64)
            xe = tl.load(hq_ptr + pair * K + 2 * bcol).to(tl.int32)
            xo = tl.load(hq_ptr + pair * K + 2 * bcol + 1).to(tl.int32)
            byte = tl.load(q_ptr + e * (N * KH) + offs_n[:, None] * KH + bcol[None, :], mask=mask_n[:, None], other=0).to(tl.int32) & 0xFF
            s = tl.load(s_ptr + e * (N * G) + offs_n[:, None] * G + (bcol // 8)[None, :], mask=mask_n[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            acc = _grid(tl.load(cb_ptr + (byte & 0xF)) * s, SAT) * xe[None, :] + _grid(tl.load(cb_ptr + ((byte >> 4) & 0xF)) * s, SAT) * xo[None, :]
            y = tl.sum(acc, axis=1).to(tl.float32) * (tl.load(hs_ptr + pair) * tl.load(ws_ptr + e * N + offs_n, mask=mask_n, other=0.0))
            y = y.to(o_ptr.dtype.element_ty).to(tl.float32) * tl.load(wt_ptr + pair)
            out += y.to(o_ptr.dtype.element_ty).to(tl.float32)
        tl.store(o_ptr + row * N + offs_n, out.to(o_ptr.dtype.element_ty), mask=mask_n)

    _kernels = dict(
        hc_norm=hc_norm_kernel, hc_mix=hc_mix_kernel, router_topk=router_topk_kernel, router_logits=router_logits_kernel, router_select=router_select_kernel,
        grouped=grouped_w4a8_kernel, grouped_t=grouped_w4a8_t_kernel,
        expert_gu=expert_gu_kernel, expert_down=expert_down_kernel,
    )
    return _kernels


def _fast(x: torch.Tensor) -> bool:
    return x.is_cuda and not torch.is_grad_enabled() and _triton_available()


# ------------------------------------------------------------------ hyper connection


def group_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, groups: int) -> torch.Tensor:
    """RMSNorm over each of `groups` equal slices of the last dim, (1 + weight) scale."""
    xf = x.float().unflatten(-1, (groups, -1))
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out.flatten(-2) * (1.0 + weight.float())).type_as(x)


@torch.library.custom_op("ostris::qwen4_hc_norm", mutates_args=())
def _hc_norm_op(
    h: torch.Tensor, y: Optional[torch.Tensor], pinj: Optional[torch.Tensor], weight: torch.Tensor,
    inject_weight: Optional[torch.Tensor], eps: float, hc: int,
) -> list[torch.Tensor]:
    shape = h.shape
    d = shape[-1] // hc
    h2 = h.reshape(-1, shape[-1]).contiguous()
    rows = h2.shape[0]
    has_p = y is not None
    has_i = inject_weight is not None
    # no pending write: the stream is unchanged and the caller keeps its own tensor
    hout = torch.empty_like(h2) if has_p else h2.new_empty(0)
    normed = torch.empty_like(h2)
    inj = torch.empty(rows, hc, device=h.device, dtype=h.dtype)
    _get()["hc_norm"][(rows,)](
        h2, y.reshape(-1, d).contiguous() if has_p else h2, pinj.reshape(-1, hc).contiguous() if has_p else h2,
        weight, inject_weight if has_i else weight, hout if has_p else normed, normed, inj, eps,
        D=d, HC=hc, HAS_PENDING=has_p, HAS_INJECT=has_i, num_warps=8,
    )
    return [hout.view(shape) if has_p else hout, normed.view(shape), inj.view(*shape[:-1], hc)]


@_hc_norm_op.register_fake
def _hc_norm_fake(h, y, pinj, weight, inject_weight, eps, hc):
    hout = torch.empty_like(h) if y is not None else h.new_empty(0)
    return [hout, torch.empty_like(h), torch.empty(*h.shape[:-1], hc, device=h.device, dtype=h.dtype)]


def hc_norm(h, pending, weight, inject_weight, eps: float, hc: int):
    """(h_new, normed, inj). pending = (y [.., D], inj [.., hc]) of the previous block,
    added as h + y[.., None, :] * inj[.., :, None] before the norm. inj is None without
    an inject weight ([hc, hc * D])."""
    d = h.shape[-1] // hc
    if _fast(h) and d & (d - 1) == 0 and d <= 4096 and (pending is None or pending[0].dtype == h.dtype == pending[1].dtype):
        y, pinj = pending if pending is not None else (None, None)
        hn, normed, inj = _hc_norm_op(h, y, pinj, weight, inject_weight, eps, hc)
        return (hn if pending is not None else h), normed, (inj if inject_weight is not None else None)
    if pending is not None:
        y, pinj = pending
        h = h + (y.unsqueeze(-2) * pinj.unsqueeze(-1).to(y.dtype)).flatten(-2)
    normed = group_rmsnorm(h, weight, eps, hc)
    inj = None
    if inject_weight is not None:
        inj = 2 * torch.sigmoid(F.linear(normed, inject_weight.to(normed.dtype)) / hc)
    return h, normed, inj


@torch.library.custom_op("ostris::qwen4_hc_mix", mutates_args=())
def _hc_mix_op(g: torch.Tensor, normed: torch.Tensor, hc: int) -> torch.Tensor:
    shape = g.shape
    d = shape[-1] // hc
    g2 = g.reshape(-1, shape[-1]).contiguous()
    n2 = normed.reshape(-1, shape[-1]).contiguous()
    out = torch.empty(g2.shape[0], d, device=g.device, dtype=normed.dtype)
    block = 1024
    _get()["hc_mix"][(g2.shape[0], d // block)](g2, n2, out, D=d, HC=hc, BLOCK=block, num_warps=4)
    return out.view(*shape[:-1], d)


@_hc_mix_op.register_fake
def _hc_mix_fake(g, normed, hc):
    return torch.empty(*g.shape[:-1], g.shape[-1] // hc, device=g.device, dtype=normed.dtype)


def hc_mix(g: torch.Tensor, normed: torch.Tensor, hc: int) -> torch.Tensor:
    """mean over branches of sigmoid(g) * normed: [.., hc * D] -> [.., D]."""
    if _fast(g) and g.dtype == normed.dtype and (g.shape[-1] // hc) % 1024 == 0:
        return _hc_mix_op(g, normed, hc)
    gate = torch.sigmoid(g).unflatten(-1, (hc, -1))
    return (gate * normed.unflatten(-1, (hc, -1))).mean(dim=-2)


# ------------------------------------------------------------------ router


@torch.library.custom_op("ostris::qwen4_router_topk", mutates_args=())
def _router_topk_op(logits: torch.Tensor, top_k: int, norm: bool) -> list[torch.Tensor]:
    rows, e = logits.shape
    logits = logits.contiguous()
    idx = torch.empty(rows, top_k, device=logits.device, dtype=torch.int32)
    wt = torch.empty(rows, top_k, device=logits.device, dtype=torch.float32)
    _get()["router_topk"][(rows,)](logits, idx, wt, E=e, TOPK=top_k, NORM=norm, num_warps=1)
    return [idx, wt]


@_router_topk_op.register_fake
def _router_topk_fake(logits, top_k, norm):
    rows = logits.shape[0]
    return [torch.empty(rows, top_k, device=logits.device, dtype=torch.int32), torch.empty(rows, top_k, device=logits.device, dtype=torch.float32)]


def router_topk(logits: torch.Tensor, top_k: int, norm: bool):
    """logits [R, E] -> (expert ids [R, k], route weights [R, k] in the logits dtype)."""
    e = logits.shape[-1]
    if _fast(logits) and logits.shape[0] <= 64 and e & (e - 1) == 0:
        idx, wt = _router_topk_op(logits, top_k, norm)
        return idx, wt.to(logits.dtype)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float)
    top, idx = torch.topk(probs, top_k, dim=-1)
    if norm:
        top = top / top.sum(dim=-1, keepdim=True)
    return idx, top.to(logits.dtype)


ROUTE_MAX_ROWS = 8
ROUTE_BLOCK_E = 8
ROUTE_BLOCK_K = 2048
# measured in a CUDA graph: 4 us per call at 8 x 2048 tiles, 8 warps (12 us at 16 x 512, 4 warps)
ROUTE_WARPS = 8


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


@torch.library.custom_op("ostris::qwen4_router", mutates_args=())
def _router_op(x: torch.Tensor, w: torch.Tensor, top_k: int, norm: bool) -> list[torch.Tensor]:
    rows, h = x.shape
    e = w.shape[0] - 1
    idx = torch.empty(rows, top_k + 1, device=x.device, dtype=torch.int32)
    wt = torch.empty(rows, top_k + 1, device=x.device, dtype=torch.float32)
    logits = torch.empty(rows, e + 1, device=x.device, dtype=torch.float32)
    k = _get()
    k["router_logits"][(rows, _cdiv(e + 1, ROUTE_BLOCK_E))](
        x, w, logits, h, e + 1, BLOCK_E=ROUTE_BLOCK_E, BLOCK_K=min(h, ROUTE_BLOCK_K), num_warps=ROUTE_WARPS
    )
    k["router_select"][(rows,)](logits, idx, wt, E=e, TOPK=top_k, NORM=norm, num_warps=1)
    return [idx, wt]


@_router_op.register_fake
def _router_fake(x, w, top_k, norm):
    rows = x.shape[0]
    return [torch.empty(rows, top_k + 1, device=x.device, dtype=torch.int32), torch.empty(rows, top_k + 1, device=x.device, dtype=torch.float32)]


def route_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    e, h = w.shape[0] - 1, w.shape[1]
    return _fast(x) and x.shape[0] <= ROUTE_MAX_ROWS and e & (e - 1) == 0 and h % min(h, ROUTE_BLOCK_K) == 0 and x.dtype == w.dtype


def route(x: torch.Tensor, w: torch.Tensor, top_k: int, norm: bool):
    """Decode router (logits kernel, selection kernel). x [R, H], w [E + 1, H] (router rows then the shared
    gate row) -> (ids int32 [R, k + 1], weights fp32 [R, k + 1]); the last slot is the
    shared expert: id E, weight sigmoid(shared gate)."""
    return _router_op(x.contiguous(), w, top_k, norm)


# ------------------------------------------------------------------ expert bank


def bank_dequant(q: torch.Tensor, srel_u8: torch.Tensor, sch: torch.Tensor, cb: torch.Tensor, e: int) -> torch.Tensor:
    """One expert's weight [N, K] fp32 in the rotated basis (reference path)."""
    w8 = unpack_w4a8_eager(q[e], srel_u8[e].view(torch.float8_e4m3fn), cb, 16)
    return w8.float() * sch[e].float().unsqueeze(1)


def _grouped_eager(xq, xs, q, srel_u8, sch, cb, offs, dtype):
    n = q.shape[1]
    y = torch.zeros(xq.shape[0], n, device=xq.device, dtype=dtype)
    bounds = offs.tolist()
    for e in range(q.shape[0]):
        a, b = bounds[e], bounds[e + 1]
        if a == b:
            continue
        w = bank_dequant(q, srel_u8, sch, cb, e)
        y[a:b] = ((xq[a:b].float() * xs[a:b, None]) @ w.t()).to(dtype)
    return y


def _block_m(rows: int, experts: int) -> int:
    avg = rows / max(experts, 1)
    return 64 if avg >= 40 else (32 if avg >= 20 else 16)


def _grouped_impl(xq, xs, q, srel_u8, sch, cb, offs, dtype):
    e, n, kh = q.shape
    k = kh * 2
    rows = xq.shape[0]
    if not (xq.is_cuda and _triton_available()) or rows == 0:
        return _grouped_eager(xq, xs, q, srel_u8, sch, cb, offs, dtype)
    y = torch.empty(rows, n, device=xq.device, dtype=dtype)
    block_n = 64
    _get()["grouped"][(e, -(-n // block_n))](
        xq, xs, q, srel_u8, cb, sch, offs, y,
        K=k, N=n, BLOCK_M=_block_m(rows, e), BLOCK_N=block_n, BLOCK_K=64, SAT=W4A8_SAT,
        num_warps=4, num_stages=2,
    )
    return y


def _grouped_t_impl(gy, q, srel_u8, sch, cb, offs):
    e, n, kh = q.shape
    k = kh * 2
    rows = gy.shape[0]
    if not (gy.is_cuda and _triton_available()) or rows == 0:
        gx = torch.zeros(rows, k, device=gy.device, dtype=gy.dtype)
        bounds = offs.tolist()
        for i in range(e):
            a, b = bounds[i], bounds[i + 1]
            if a != b:
                gx[a:b] = (gy[a:b].float() @ bank_dequant(q, srel_u8, sch, cb, i)).to(gy.dtype)
        return gx
    gx = torch.empty(rows, k, device=gy.device, dtype=gy.dtype)
    block_k = 128
    _get()["grouped_t"][(e, -(-k // block_k))](
        gy.contiguous(), q, srel_u8, cb, sch, offs, gx,
        K=k, N=n, BLOCK_M=_block_m(rows, e), BLOCK_N=64, BLOCK_K=block_k, SAT=W4A8_SAT,
        num_warps=4, num_stages=2,
    )
    return gx


class _GroupedW4A8(torch.autograd.Function):
    """y[rows of expert e] = quant8(x_rot rows) @ W_e^T, rows sorted by expert. Backward
    is straight through the activation quantization on the dequantized weights."""

    @staticmethod
    def forward(ctx, x_rot, q, srel_u8, sch, cb, offs):
        xq, xs = quantize_int8_rows_fused(x_rot.contiguous(), 127)
        ctx.save_for_backward(q, srel_u8, sch, cb, offs)
        return _grouped_impl(xq.contiguous(), xs.contiguous(), q, srel_u8, sch, cb, offs, x_rot.dtype)

    @staticmethod
    def backward(ctx, gy):
        q, srel_u8, sch, cb, offs = ctx.saved_tensors
        return _grouped_t_impl(gy, q, srel_u8, sch, cb, offs), None, None, None, None, None


def grouped_w4a8_linear(x_rot: torch.Tensor, q, srel_u8, sch, cb, offs) -> torch.Tensor:
    """x_rot [R, K] rotated activations sorted by expert, offs int32 [E + 1] row
    bounds. Returns [R, N] in x_rot's dtype."""
    return _GroupedW4A8.apply(x_rot, q, srel_u8, sch, cb, offs)


@torch.library.custom_op("ostris::qwen4_expert_gu", mutates_args=())
def _expert_gu_op(
    xq: torch.Tensor, xs: torch.Tensor, idx: torch.Tensor, q: torch.Tensor, srel_u8: torch.Tensor,
    sch: torch.Tensor, cb: torch.Tensor, slots: int, out_dtype: str,
) -> torch.Tensor:
    pairs = idx.numel()
    e, n, kh = q.shape
    inter = n // 2
    out = torch.empty(pairs, inter, device=xq.device, dtype=getattr(torch, out_dtype))
    block_n = 8
    _get()["expert_gu"][(pairs, -(-inter // block_n))](
        xq, xs, idx, q, srel_u8, cb, sch, out,
        K=kh * 2, I=inter, S=slots, BLOCK_N=block_n, BLOCK_K=256, SAT=W4A8_SAT, num_warps=4, num_stages=2,
    )
    return out


@_expert_gu_op.register_fake
def _expert_gu_fake(xq, xs, idx, q, srel_u8, sch, cb, slots, out_dtype):
    return torch.empty(idx.numel(), q.shape[1] // 2, device=xq.device, dtype=getattr(torch, out_dtype))


@torch.library.custom_op("ostris::qwen4_expert_down", mutates_args=())
def _expert_down_op(
    hq: torch.Tensor, hs: torch.Tensor, idx: torch.Tensor, wt: torch.Tensor, q: torch.Tensor,
    srel_u8: torch.Tensor, sch: torch.Tensor, cb: torch.Tensor, slots: int, out_dtype: str,
) -> torch.Tensor:
    pairs = idx.numel()
    e, n, kh = q.shape
    rows = pairs // slots
    out = torch.empty(rows, n, device=hq.device, dtype=getattr(torch, out_dtype))
    block_n = 8
    _get()["expert_down"][(rows, -(-n // block_n))](
        hq, hs, idx, wt, q, srel_u8, cb, sch, out,
        K=kh * 2, N=n, S=slots, BLOCK_N=block_n, SAT=W4A8_SAT, num_warps=4, num_stages=2,
    )
    return out


@_expert_down_op.register_fake
def _expert_down_fake(hq, hs, idx, wt, q, srel_u8, sch, cb, slots, out_dtype):
    return torch.empty(idx.numel() // slots, q.shape[1], device=hq.device, dtype=getattr(torch, out_dtype))


def expert_decode_ok(x: torch.Tensor, rows: int) -> bool:
    return _fast(x) and rows <= 8


def expert_decode(xq, xs, idx, wt, gu, down, cb, rot_down: int, dtype: torch.dtype) -> torch.Tensor:
    """Routed experts for a handful of tokens. xq/xs: the tokens' rotated int8 rows
    ([MP, K], [MP]); idx/wt [R, S] expert ids and route weights; gu / down:
    (codes, group scales u8, channel scales fp32). Returns [R, H]."""
    from toolkit.util.convrot_quant import rotate

    slots = idx.shape[1]
    name = str(dtype).split(".")[-1]
    idx_flat = idx.reshape(-1).contiguous()
    h = _expert_gu_op(xq, xs, idx_flat, gu[0], gu[1], gu[2], cb, slots, name)
    hq, hs = _w4a8_act_quant_op(rotate(h, rot_down), 127)
    return _expert_down_op(hq, hs, idx_flat, wt.reshape(-1).float().contiguous(), down[0], down[1], down[2], cb, slots, name)
