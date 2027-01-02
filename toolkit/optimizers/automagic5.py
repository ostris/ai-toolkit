"""
NOTE: This is experimental and under active development; expect breaking changes and bugs. Feedback welcome.
"""

import torch

from toolkit.optimizers.automagic3 import Automagic3

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    try:

        @triton.jit
        def _am5_prep_and_dot_kernel(
            raw_grad_ptr,
            move_i8_ptr,
            move_scale_ptr,
            out_grad_ptr,
            out_stats_ptr,  # [grad_sq_sum, dot, m_sq]
            numel,
            COMPUTE_DOT: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < numel

            g = tl.load(raw_grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            # Plain finite fp32 check avoids float("inf") quirks across Triton versions
            g = tl.where(tl.abs(g) <= 3.4028234663852886e38, g, 0.0)
            tl.store(out_grad_ptr + offs, g, mask=mask)

            g_sq = tl.sum(g * g, axis=0)
            tl.atomic_add(out_stats_ptr + 0, g_sq)

            if COMPUTE_DOT:
                m_scale = tl.load(move_scale_ptr)
                m = (
                    tl.load(move_i8_ptr + offs, mask=mask, other=0).to(tl.float32)
                    * m_scale
                )
                tl.atomic_add(out_stats_ptr + 1, tl.sum(g * m, axis=0))
                tl.atomic_add(out_stats_ptr + 2, tl.sum(m * m, axis=0))

        @triton.jit
        def _am5_scale_left_hh_kernel(
            mat_ptr,
            hu_scaled_ptr,
            proj_col_ptr,
            stats_ptr,  # stats[0] = grad_sq_sum
            rows,
            cols,
            numel_f,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            grad_sq = tl.load(stats_ptr)
            grad_rms = tl.sqrt(grad_sq / numel_f)
            inv_rms = 1.0 / tl.maximum(grad_rms, 1e-30)

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            hu_s = tl.load(hu_scaled_ptr + rm, mask=m_mask, other=0.0)
            pc = tl.load(proj_col_ptr + cn, mask=n_mask, other=0.0)
            x = (x - hu_s[:, None] * pc[None, :]) * inv_rms
            tl.store(mat_ptr + offs, x, mask=mask)

        @triton.jit
        def _am5_right_hh_and_sq_kernel(
            mat_ptr,
            proj_row_ptr,
            hv_scaled_ptr,
            row_sq_ptr,
            col_sq_ptr,
            rows,
            cols,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            pr = tl.load(proj_row_ptr + rm, mask=m_mask, other=0.0)
            hv_s = tl.load(hv_scaled_ptr + cn, mask=n_mask, other=0.0)
            x = x - pr[:, None] * hv_s[None, :]
            tl.store(mat_ptr + offs, x, mask=mask)

            sq = tl.where(mask, x * x, 0.0)
            tl.atomic_add(row_sq_ptr + rm, tl.sum(sq, axis=1), mask=m_mask)
            tl.atomic_add(col_sq_ptr + cn, tl.sum(sq, axis=0), mask=n_mask)

        @triton.jit
        def _am5_adafactor_and_proj_col_kernel(
            mat_ptr,
            r_ptr,
            c_ptr,
            hu_ptr,
            proj_col_ptr,
            rows,
            cols,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            rv = tl.load(r_ptr + rm, mask=m_mask, other=0.0)
            cv = tl.load(c_ptr + cn, mask=n_mask, other=0.0)
            hu = tl.load(hu_ptr + rm, mask=m_mask, other=0.0)
            x = x * rv[:, None] * cv[None, :]
            tl.store(mat_ptr + offs, x, mask=mask)

            pc = tl.sum(tl.where(mask, x * hu[:, None], 0.0), axis=0)
            tl.atomic_add(proj_col_ptr + cn, pc, mask=n_mask)

        @triton.jit
        def _am5_left_hh_and_proj_row_kernel(
            mat_ptr,
            hu_scaled_ptr,
            proj_col_ptr,
            hv_ptr,
            proj_row_ptr,
            rows,
            cols,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            hu_s = tl.load(hu_scaled_ptr + rm, mask=m_mask, other=0.0)
            pc = tl.load(proj_col_ptr + cn, mask=n_mask, other=0.0)
            hv = tl.load(hv_ptr + cn, mask=n_mask, other=0.0)
            x = x - hu_s[:, None] * pc[None, :]
            tl.store(mat_ptr + offs, x, mask=mask)

            pr = tl.sum(tl.where(mask, x * hv[None, :], 0.0), axis=1)
            tl.atomic_add(proj_row_ptr + rm, pr, mask=m_mask)

        @triton.jit
        def _am5_right_hh_and_u_sq_kernel(
            mat_ptr,
            proj_row_ptr,
            hv_scaled_ptr,
            u_sq_ptr,
            rows,
            cols,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            pr = tl.load(proj_row_ptr + rm, mask=m_mask, other=0.0)
            hv_s = tl.load(hv_scaled_ptr + cn, mask=n_mask, other=0.0)
            x = x - pr[:, None] * hv_s[None, :]
            tl.store(mat_ptr + offs, x, mask=mask)

            sq = tl.where(mask, x * x, 0.0)
            tile_sum = tl.sum(tl.sum(sq, axis=1), axis=0)
            tl.atomic_add(u_sq_ptr, tile_sum)

        @triton.jit
        def _am5_weight_and_move_kernel(
            p_ptr,
            rem_ptr,  # bf16 Kahan remainder (int8 or int16); unused when KAHAN_BITS == 0
            upd_ptr,  # in: unnormalized update; out: new_move fp32
            move_i8_ptr,
            move_scale_ptr,
            lr_ptr,
            stats_ptr,  # stats[0] = grad_sq_sum
            u_sq_ptr,
            max_abs_i32_ptr,  # out: non-negative fp32 max_abs stored as int32 bits
            wd,
            move_decay,
            seed,
            numel,
            numel_f,
            HAS_WD: tl.constexpr,
            DTYPE_CODE: tl.constexpr,  # 0=fp32, 1=bf16, 2=fp16
            KAHAN_BITS: tl.constexpr,  # 0=off, 8=int8 (fp24), 16=int16 (fp32)
            USE_MOMENTUM: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < numel

            grad_sq = tl.load(stats_ptr)
            has_grad = tl.where(grad_sq > 0.0, 1.0, 0.0)
            u_sq = tl.load(u_sq_ptr)
            u_rms = tl.maximum(tl.sqrt(u_sq / numel_f), 1e-30)
            u_scale = has_grad / u_rms

            u = tl.load(upd_ptr + offs, mask=mask, other=0.0) * u_scale
            lr = tl.load(lr_ptr)

            m_scale = tl.load(move_scale_ptr)
            m_old = (
                tl.load(move_i8_ptr + offs, mask=mask, other=0).to(tl.float32)
                * m_scale
            )
            m_new = move_decay * m_old + (1.0 - move_decay) * u
            tl.store(upd_ptr + offs, m_new, mask=mask)

            # Non-negative fp32 has identical ordering as int32; int32 atomic_max works on all Triton versions
            blk_max = tl.max(tl.where(mask, tl.abs(m_new), 0.0), axis=0)
            tl.atomic_max(max_abs_i32_ptr, blk_max.to(tl.int32, bitcast=True))

            step_dir = m_new if USE_MOMENTUM else u

            p_val = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if DTYPE_CODE == 1 and KAHAN_BITS == 16:
                rem = tl.load(rem_ptr + offs, mask=mask, other=0).to(tl.int32)
                p_i32 = p_val.to(tl.int32, bitcast=True)
                rem = tl.where((p_i32 & 0x7FFFFFFF) == 0, 0, rem)
                p_val = (p_i32 + rem).to(tl.float32, bitcast=True)
            elif DTYPE_CODE == 1 and KAHAN_BITS == 8:
                rem = tl.load(rem_ptr + offs, mask=mask, other=0).to(tl.int32)
                p_i32 = p_val.to(tl.int32, bitcast=True)
                rem = tl.where((p_i32 & 0x7FFFFFFF) == 0, 0, rem)
                p_val = (p_i32 + (rem << 8)).to(tl.float32, bitcast=True)

            upd_w = step_dir + wd * p_val if HAS_WD else step_dir
            new_p = p_val - lr * upd_w

            if DTYPE_CODE == 0:
                tl.store(p_ptr + offs, new_p, mask=mask)
            elif DTYPE_CODE == 1:
                if KAHAN_BITS == 16:
                    bits = new_p.to(tl.uint32, bitcast=True)
                    bf16_bits = (bits + 0x8000) & 0xFFFF0000
                    rem_out = (
                        bits.to(tl.int32, bitcast=True)
                        - bf16_bits.to(tl.int32, bitcast=True)
                    ).to(tl.int16)
                    tl.store(
                        p_ptr + offs,
                        bf16_bits.to(tl.float32, bitcast=True).to(tl.bfloat16),
                        mask=mask,
                    )
                    tl.store(rem_ptr + offs, rem_out, mask=mask)
                elif KAHAN_BITS == 8:
                    bits = new_p.to(tl.uint32, bitcast=True)
                    rnd = tl.randint(seed, offs).to(tl.uint32) & 0xFF
                    bits_24 = (bits + rnd) & 0xFFFFFF00
                    bf16_bits = (bits_24 + 0x8000) & 0xFFFF0000
                    rem_out = (
                        (
                            bits_24.to(tl.int32, bitcast=True)
                            - bf16_bits.to(tl.int32, bitcast=True)
                        )
                        >> 8
                    ).to(tl.int8)
                    tl.store(
                        p_ptr + offs,
                        bf16_bits.to(tl.float32, bitcast=True).to(tl.bfloat16),
                        mask=mask,
                    )
                    tl.store(rem_ptr + offs, rem_out, mask=mask)
                else:
                    bits = new_p.to(tl.uint32, bitcast=True)
                    rnd = tl.randint(seed, offs).to(tl.uint32) & 0xFFFF
                    bits = (bits + rnd) & 0xFFFF0000
                    tl.store(
                        p_ptr + offs,
                        bits.to(tl.float32, bitcast=True).to(tl.bfloat16),
                        mask=mask,
                    )
            else:
                bits = new_p.to(tl.uint32, bitcast=True)
                rnd = tl.randint(seed, offs).to(tl.uint32) & 0x1FFF
                bits = (bits + rnd) & 0xFFFFE000
                tl.store(
                    p_ptr + offs,
                    bits.to(tl.float32, bitcast=True).to(tl.float16),
                    mask=mask,
                )

        @triton.jit
        def _am5_weight_and_move_k4_kernel(
            p_ptr,
            rem_u8_ptr,  # packed 4-bit signed remainders: low nibble = even idx, high = odd
            upd_ptr,  # in: unnormalized update; out: new_move fp32
            move_i8_ptr,
            move_scale_ptr,
            lr_ptr,
            stats_ptr,  # stats[0] = grad_sq_sum
            u_sq_ptr,
            max_abs_i32_ptr,
            wd,
            move_decay,
            seed,
            numel,
            numel_f,
            HAS_WD: tl.constexpr,
            USE_MOMENTUM: tl.constexpr,
            HALF_BLOCK: tl.constexpr,  # bytes per block; processes 2 * HALF_BLOCK elements
        ):
            pid = tl.program_id(0)
            pair_offs = pid * HALF_BLOCK + tl.arange(0, HALF_BLOCK)
            e_offs = pair_offs * 2
            o_offs = e_offs + 1
            mask_e = e_offs < numel
            mask_o = o_offs < numel

            grad_sq = tl.load(stats_ptr)
            has_grad = tl.where(grad_sq > 0.0, 1.0, 0.0)
            u_sq = tl.load(u_sq_ptr)
            u_rms = tl.maximum(tl.sqrt(u_sq / numel_f), 1e-30)
            u_scale = has_grad / u_rms
            lr = tl.load(lr_ptr)
            m_scale = tl.load(move_scale_ptr)

            packed = tl.load(rem_u8_ptr + pair_offs, mask=mask_e, other=0).to(tl.int32)
            rem_e = ((packed & 0xF) ^ 8) - 8
            rem_o = (((packed >> 4) & 0xF) ^ 8) - 8

            # Even elements
            u_e = tl.load(upd_ptr + e_offs, mask=mask_e, other=0.0) * u_scale
            m_old_e = tl.load(move_i8_ptr + e_offs, mask=mask_e, other=0).to(tl.float32) * m_scale
            m_new_e = move_decay * m_old_e + (1.0 - move_decay) * u_e
            tl.store(upd_ptr + e_offs, m_new_e, mask=mask_e)
            step_e = m_new_e if USE_MOMENTUM else u_e
            p_e = tl.load(p_ptr + e_offs, mask=mask_e, other=0.0).to(tl.float32)
            pe_i32 = p_e.to(tl.int32, bitcast=True)
            rem_e = tl.where((pe_i32 & 0x7FFFFFFF) == 0, 0, rem_e)
            p_e = (pe_i32 + (rem_e << 12)).to(tl.float32, bitcast=True)
            new_e = p_e - lr * (step_e + wd * p_e if HAS_WD else step_e)
            b_e = new_e.to(tl.uint32, bitcast=True)
            b20_e = (b_e + (tl.randint(seed, e_offs).to(tl.uint32) & 0xFFF)) & 0xFFFFF000
            bf16_e = (b20_e + 0x8000) & 0xFFFF0000
            nib_e = ((b20_e.to(tl.int32, bitcast=True) - bf16_e.to(tl.int32, bitcast=True)) >> 12) & 0xF
            tl.store(p_ptr + e_offs, bf16_e.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask_e)

            # Odd elements
            u_o = tl.load(upd_ptr + o_offs, mask=mask_o, other=0.0) * u_scale
            m_old_o = tl.load(move_i8_ptr + o_offs, mask=mask_o, other=0).to(tl.float32) * m_scale
            m_new_o = move_decay * m_old_o + (1.0 - move_decay) * u_o
            tl.store(upd_ptr + o_offs, m_new_o, mask=mask_o)
            step_o = m_new_o if USE_MOMENTUM else u_o
            p_o = tl.load(p_ptr + o_offs, mask=mask_o, other=0.0).to(tl.float32)
            po_i32 = p_o.to(tl.int32, bitcast=True)
            rem_o = tl.where((po_i32 & 0x7FFFFFFF) == 0, 0, rem_o)
            p_o = (po_i32 + (rem_o << 12)).to(tl.float32, bitcast=True)
            new_o = p_o - lr * (step_o + wd * p_o if HAS_WD else step_o)
            b_o = new_o.to(tl.uint32, bitcast=True)
            b20_o = (b_o + (tl.randint(seed, o_offs).to(tl.uint32) & 0xFFF)) & 0xFFFFF000
            bf16_o = (b20_o + 0x8000) & 0xFFFF0000
            nib_o = ((b20_o.to(tl.int32, bitcast=True) - bf16_o.to(tl.int32, bitcast=True)) >> 12) & 0xF
            tl.store(p_ptr + o_offs, bf16_o.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask_o)

            packed_out = (nib_e | (tl.where(mask_o, nib_o, 0) << 4)).to(tl.uint8)
            tl.store(rem_u8_ptr + pair_offs, packed_out, mask=mask_e)

            max_e = tl.max(tl.where(mask_e, tl.abs(m_new_e), 0.0), axis=0)
            max_o = tl.max(tl.where(mask_o, tl.abs(m_new_o), 0.0), axis=0)
            tl.atomic_max(max_abs_i32_ptr, tl.maximum(max_e, max_o).to(tl.int32, bitcast=True))

        @triton.jit
        def _am5_quantize_move_sr_kernel(
            move_fp32_ptr,
            move_i8_ptr,
            max_abs_i32_ptr,
            move_scale_ptr,
            seed,
            numel,
            BLOCK: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < numel

            max_abs = tl.load(max_abs_i32_ptr).to(tl.float32, bitcast=True)
            scale = tl.maximum(max_abs, 1e-12) / 127.0
            if pid == 0:
                tl.store(move_scale_ptr, scale)

            m = tl.load(move_fp32_ptr + offs, mask=mask, other=0.0)
            q = tl.floor(m / scale + tl.rand(seed, offs))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0)
            tl.store(move_i8_ptr + offs, q.to(tl.int8), mask=mask)

    except Exception:
        _HAS_TRITON = False


# Cached per-device probe result: None=untested, True=all kernels verified, False=fallback to eager
_TRITON_DEVICE_OK: dict = {}


def _probe_triton_device(device: torch.device) -> bool:
    """Compile and run every Triton kernel on tiny dummy tensors before touching real weights."""
    if not _HAS_TRITON:
        return False
    cached = _TRITON_DEVICE_OK.get(device)
    if cached is not None:
        return cached
    try:
        rows, cols = 4, 4
        numel = rows * cols
        work = torch.ones((rows, cols), dtype=torch.float32, device=device)
        move_i8 = torch.zeros((rows, cols), dtype=torch.int8, device=device)
        move_scale = torch.ones(1, dtype=torch.float32, device=device)
        stats = torch.zeros(3, dtype=torch.float32, device=device)
        vec = torch.ones(rows, dtype=torch.float32, device=device)
        row_sq = torch.zeros(rows, dtype=torch.float32, device=device)
        col_sq = torch.zeros(cols, dtype=torch.float32, device=device)
        u_sq = torch.zeros(1, dtype=torch.float32, device=device)
        lr = torch.tensor(1e-4, dtype=torch.float32, device=device)
        max_abs_i32 = torch.zeros(1, dtype=torch.int32, device=device)

        for dt in (torch.float32, torch.bfloat16, torch.float16):
            g_dummy = torch.ones((rows, cols), dtype=dt, device=device)
            for compute_dot in (False, True):
                stats.zero_()
                _am5_prep_and_dot_kernel[(1,)](
                    g_dummy, move_i8, move_scale, work, stats, numel,
                    COMPUTE_DOT=compute_dot, BLOCK=1024,
                )
        _am5_scale_left_hh_kernel[(1, 1)](
            work, vec, vec, stats, rows, cols, float(numel), 32, 128
        )
        _am5_right_hh_and_sq_kernel[(1, 1)](
            work, vec, vec, row_sq, col_sq, rows, cols, 32, 128
        )
        _am5_adafactor_and_proj_col_kernel[(1, 1)](
            work, vec, vec, vec, col_sq, rows, cols, 32, 128
        )
        _am5_left_hh_and_proj_row_kernel[(1, 1)](
            work, vec, col_sq, vec, row_sq, rows, cols, 32, 128
        )
        _am5_right_hh_and_u_sq_kernel[(1, 1)](
            work, row_sq, vec, u_sq, rows, cols, 32, 128
        )
        rem_i8 = torch.zeros((rows, cols), dtype=torch.int8, device=device)
        rem_i16 = torch.zeros((rows, cols), dtype=torch.int16, device=device)
        for dtype_code, dt in ((0, torch.float32), (1, torch.bfloat16), (2, torch.float16)):
            p_dummy = torch.ones((rows, cols), dtype=dt, device=device)
            kahan_modes = (
                ((0, rem_i8), (8, rem_i8), (16, rem_i16))
                if dtype_code == 1
                else ((0, rem_i8),)
            )
            for kahan_bits, rem_dummy in kahan_modes:
                for has_wd in (False, True):
                    for use_mom in (False, True):
                        max_abs_i32.zero_()
                        _am5_weight_and_move_kernel[(1,)](
                            p_dummy, rem_dummy, work, move_i8, move_scale, lr, stats, u_sq,
                            max_abs_i32, 0.01 if has_wd else 0.0, 0.9 if use_mom else 63.0 / 64.0, 12345,
                            numel, float(numel), HAS_WD=has_wd, DTYPE_CODE=dtype_code,
                            KAHAN_BITS=kahan_bits, USE_MOMENTUM=use_mom, BLOCK=1024,
                        )
                        assert torch.isfinite(p_dummy.float()).all()
        rem_u8 = torch.zeros(((numel + 1) // 2,), dtype=torch.uint8, device=device)
        p_bf16_dummy = torch.ones((rows, cols), dtype=torch.bfloat16, device=device)
        for has_wd in (False, True):
            for use_mom in (False, True):
                max_abs_i32.zero_()
                _am5_weight_and_move_k4_kernel[(1,)](
                    p_bf16_dummy, rem_u8, work, move_i8, move_scale, lr, stats, u_sq,
                    max_abs_i32, 0.01 if has_wd else 0.0, 0.9 if use_mom else 63.0 / 64.0, 12345,
                    numel, float(numel), HAS_WD=has_wd, USE_MOMENTUM=use_mom, HALF_BLOCK=512,
                )
                assert torch.isfinite(p_bf16_dummy.float()).all()
        _am5_quantize_move_sr_kernel[(1,)](
            work, move_i8, max_abs_i32, move_scale, 67890, numel, BLOCK=1024
        )
        torch.cuda.synchronize(device)
        _TRITON_DEVICE_OK[device] = True
        return True
    except Exception as e:
        print(
            f"Automagic5: Triton kernel probe failed ({type(e).__name__}: {e}); "
            "falling back to unfused PyTorch."
        )
        _TRITON_DEVICE_OK[device] = False
        return False


class Automagic5(Automagic3):
    """
    Automagic v5: Householder-rotated Adafactor + pooled cosine-SNR lr control.

    Fixes both failure modes of v3/v4 without hand-tuned rails or offsets:

    1. Coherent-mode isolation (fixes v3's finetune lr collapse).
       Per-element normalization amplifies a rank-1 coherent gradient mode
       across a (rows, cols) matrix by sqrt(rows * cols), causing residual
       writers / heads / modulations to bounce and pin the shared lr. v5 tracks
       each matrix's dominant left/right gradient directions with a 1-step EMA
       power iteration, reflects them in-place via Householder onto row 0 /
       col 0 before Adafactor's factored second moment, reflects back, and
       normalizes each tensor's update to unit RMS.

    2. Pooled raw-gradient cosine-SNR lr controller + 1-buffer momentum
       (fixes v4's explosion and sharp-crevice stalling).
       Each element keeps a single symmetric int8 EMA of its unit updates
       (``recent_move``, unbiased stochastic rounding, 1 byte/param). When
       ``beta1 > 0`` (default 0.9), that buffer serves as both the
       un-renormalized momentum step and the ~10-step alignment tracker
       (``move_decay`` is only used when ``beta1 == 0`` for momentum-free
       stepping). Before updating ``recent_move``, each step accumulates the
       pooled raw-gradient alignment against ``recent_move`` normalized by the
       per-tensor Cauchy-Schwarz bound:

           group_obs = sum(raw_grad * recent_move) / sum(norm(raw_grad) * norm(recent_move))

       Raw gradients weight tensors by true loss impact and ignore flat/
       loss-invariant drift (e.g. softmax row shifts); normalizing by the
       step's own norms makes it invariant to 100x loss-weight spikes.
       An 8-step EMA SNR (``mean / sqrt(mean_sq)``, strictly in [-1, 1] with
       zero bias on pure noise) multiplicatively nudges the shared pool lr:

           lr *= exp(snr * lr_rate)

    3. Solo pools (fixes one oversensitive tensor pinning everyone's lr).
       Raw-gradient weighting lets a tensor with a huge gradient (e.g. a text
       projector fed by massive activations) own the pooled vote, so its
       overshoot holds the whole pool at the tiny lr only it needs. A tensor
       that averages over ``isolate_vote_share`` of its pool's vote for
       ``isolate_steps`` steps, while holding a minority of its weights, moves
       to its own pool with its own lr. Runs where that never happens are
       unaffected. ``auto_isolate_sensitive_layers=False`` turns it off.
       ``isolate_layers_that_contain`` (name parts) isolates layers from the
       start, each with its own lr, and works with the automatic part off.

    Uses fused Triton kernels on CUDA when Triton is installed, falling back
    automatically to identical eager PyTorch ops otherwise.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-6,
        min_lr: float = 1e-8,
        max_lr: float = 1e3,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-30,
        weight_decay: float = 0.0,
        move_decay: float = 63.0 / 64.0,
        snr_decay: float = 7.0 / 8.0,
        lr_rate: float = 1.0 / 32.0,
        dir_decay: float = 0.9,
        kahan: bool = True,
        kahan_bits: int = 8,
        auto_pools: bool = False,
        auto_isolate_sensitive_layers: bool = True,
        isolate_vote_share: float = 2.0 / 3.0,  # a bare majority made mild cases worse
        isolate_steps: int = 50,
        isolate_layers_that_contain=None,
        fused: bool = True,
        use_triton: bool = True,
    ):
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"beta1 ({beta1}) must be in [0, 1)")
        if not 0.0 <= move_decay < 1.0:
            raise ValueError(f"move_decay ({move_decay}) must be in [0, 1)")
        if not 0.0 <= snr_decay < 1.0:
            raise ValueError(f"snr_decay ({snr_decay}) must be in [0, 1)")
        if lr_rate <= 0.0:
            raise ValueError(f"lr_rate ({lr_rate}) must be > 0")
        if not 0.0 <= dir_decay < 1.0:
            raise ValueError(f"dir_decay ({dir_decay}) must be in [0, 1)")
        kahan_bits = 0 if not kahan else int(kahan_bits)
        if kahan_bits not in (0, 4, 8, 16):
            raise ValueError(f"kahan_bits ({kahan_bits}) must be 0, 4, 8, or 16")
        if not 0.0 < isolate_vote_share < 1.0:
            raise ValueError(f"isolate_vote_share ({isolate_vote_share}) must be in (0, 1)")
        if int(isolate_steps) < 1:
            raise ValueError(f"isolate_steps ({isolate_steps}) must be >= 1")
        self.beta1 = float(beta1)
        self.use_momentum = self.beta1 > 0.0
        # Single int8 buffer acts as both momentum (when beta1 > 0) and alignment tracker
        self.move_decay = self.beta1 if self.use_momentum else float(move_decay)
        self.snr_decay = float(snr_decay)
        self.lr_rate = float(lr_rate)
        self.dir_decay = float(dir_decay)
        self.kahan_bits = kahan_bits
        self.auto_pools = bool(auto_pools)
        self.use_triton = bool(use_triton) and _HAS_TRITON
        self._rng_counter = 1
        self.auto_isolate_sensitive_layers = bool(auto_isolate_sensitive_layers)
        self.isolate_vote_share = float(isolate_vote_share)
        self.isolate_steps = int(isolate_steps)
        if isinstance(isolate_layers_that_contain, str):
            isolate_layers_that_contain = [isolate_layers_that_contain]
        self.isolate_layers_that_contain = [str(s) for s in isolate_layers_that_contain or [] if s]
        self._solo = {}  # params voted out of their shared pool -> split order, from 1
        self._param_names = {}
        super().__init__(
            params,
            lr=lr,
            min_lr=min_lr,
            max_lr=max_lr,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
        )

    # ------------------------------------------------------------------ utils

    def _next_seed(self) -> int:
        self._rng_counter = (self._rng_counter + 1) & 0x7FFFFFFF
        return ((self._rng_counter * 0x9E3779B1) ^ (self._rng_counter >> 13)) & 0x7FFFFFFF

    def _build_pools(self) -> list:
        # Partition each param_group into static vote pools: (group, params, role, total_numel)
        pools = []
        for gi, group in enumerate(self.param_groups):
            params = [p for p in group["params"] if p not in self._solo]
            if not params:
                continue
            if not self.auto_pools:
                pools.append((group, params, f"group_{gi}", sum(p.numel() for p in params)))
                continue
            vecs = [p for p in params if p.dim() < 2]
            mats = [p for p in params if p.dim() >= 2]
            if vecs:
                pools.append((group, vecs, "1d", sum(p.numel() for p in vecs)))
            m = len(mats)
            if m == 0:
                continue
            if m <= 6:
                for p in mats:
                    pools.append((group, [p], "heads", p.numel()))
                continue
            total_numel = sum(p.numel() for p in mats)
            if total_numel < 100_000_000:
                k = 2
            elif total_numel < 2_000_000_000:
                k = 4
            else:
                k = 6
            k = min(k, max(2, m // 4))
            # Dedicated tail pool isolates hot readout blocks (~6-12% of depth)
            tail = min(m // k, max(1, round(m / (2 * k + 4))))
            body = m - tail
            body_k = k - 1
            for i in range(body_k):
                lo = (body * i) // body_k
                hi = (body * (i + 1)) // body_k
                if hi > lo:
                    chunk = mats[lo:hi]
                    role = "early" if (body_k >= 2 and i == 0) else "mid"
                    pools.append((group, chunk, role, sum(p.numel() for p in chunk)))
            tail_chunk = mats[body:]
            pools.append((group, tail_chunk, "late", sum(p.numel() for p in tail_chunk)))
        group_of = {p: group for group in self.param_groups for p in group["params"]}
        for i, p in enumerate(p for p in self._solo if p in group_of):
            pools.append((group_of[p], [p], f"solo_{i}", p.numel()))
        return pools

    def _rebuild_group_index(self) -> None:
        super()._rebuild_group_index()
        self._pools = self._build_pools()
        self._param_pool_index = {}
        for pi, (_, pool_params, _, _) in enumerate(self._pools):
            for p in pool_params:
                self._param_pool_index[p] = pi
        n = len(self._pools)
        self._pool_lr_t = [None] * n
        self._group_dot = [None] * n
        self._group_denom = [None] * n
        self._group_sig_mean = [None] * n
        self._group_sig_sq = [None] * n
        self._group_bounds = [{} for _ in range(n)]
        self._vote_share = [None] * n
        self._vote_steps = [0] * n

    def set_param_names(self, names: dict) -> None:
        """{param: name}, for printed messages and isolate_layers_that_contain."""
        self._param_names = dict(names)
        if not self.isolate_layers_that_contain:
            return
        added = self._isolate_named_layers()
        if added:
            self._rebuild_group_index()
            lines = [f" - isolating layer {self._describe_param(p)}" for p in added]
            print("\n".join(["\nAutomagic5: isolate_layers_that_contain", *lines]) + "\n")
        for part in self.isolate_layers_that_contain:
            if not any(self._name_contains(p, part) for g in self.param_groups for p in g["params"]):
                print(f"\nAutomagic5: WARNING no trained layer contains '{part}'\n")

    def _name_contains(self, p: torch.Tensor, part: str) -> bool:
        # "transformer." in front also works, like in only_if_contains
        name = self._param_names.get(p)
        return name is not None and part in f"transformer.{name}"

    def _isolate_named_layers(self) -> list:
        added = []
        for group in self.param_groups:
            for p in group["params"]:
                if p not in self._solo and any(
                    self._name_contains(p, part) for part in self.isolate_layers_that_contain
                ):
                    self._solo[p] = max(self._solo.values(), default=0) + 1
                    added.append(p)
        return added

    def _describe_param(self, p: torch.Tensor) -> str:
        return f"{self._param_names.get(p, 'unnamed parameter')} {tuple(p.shape)}"

    def _split_hijacked_pool(self, pi: int) -> None:
        """Move a tensor that dominates its pool's vote into its own pool."""
        group, pool_params, role, numel = self._pools[pi]
        bounds = self._group_bounds[pi]
        self._group_bounds[pi] = {}
        if len(pool_params) < 3 or not bounds:
            return
        # Bounds arrive in backward order, and params without a grad this step have none
        zero = torch.zeros_like(next(iter(bounds.values())))
        vals = torch.stack([bounds.get(p, zero).to(zero.device) for p in pool_params])
        vals = vals / vals.sum().clamp(min=1e-30)
        # Mean of the per-step shares, so a single spiking step can not split a pool
        if self._vote_share[pi] is None:
            self._vote_share[pi] = torch.zeros_like(vals)
        self._vote_share[pi].add_(vals)
        self._vote_steps[pi] += 1
        if self._vote_steps[pi] < self.isolate_steps:
            return
        top, idx = (self._vote_share[pi] / self._vote_steps[pi]).max(dim=0)
        self._vote_share[pi] = None
        self._vote_steps[pi] = 0
        if float(top) <= self.isolate_vote_share:
            return
        p = pool_params[int(idx)]
        if 2 * p.numel() >= numel:
            return
        self._solo[p] = max(self._solo.values(), default=0) + 1
        self.state[p]["solo"] = self._solo[p]
        rest = [q for q in pool_params if q is not p]
        self._pools[pi] = (group, rest, role, numel - p.numel())
        solo_role = f"solo_{sum(1 for x in self._pools if x[2].startswith('solo_'))}"
        self._pools.append((group, [p], solo_role, p.numel()))
        self._param_pool_index[p] = len(self._pools) - 1
        self._pool_lr_t.append(self._pool_lr_t[pi].clone())
        # Both votes start over, the old average was mostly this tensor's
        self._group_sig_mean[pi] = None
        self._group_sig_sq[pi] = None
        for per_pool in (
            self._group_dot,
            self._group_denom,
            self._group_sig_mean,
            self._group_sig_sq,
            self._vote_share,
        ):
            per_pool.append(None)
        self._group_bounds.append({})
        self._vote_steps.append(0)
        print(
            f"\nAutomagic5:\n"
            f" - isolating sensitive layer {self._describe_param(p)}.\n"
            f"    It held {float(top):.0%} of the lr vote over {self.isolate_steps} steps with "
            f"{p.numel() / numel:.2%} of the weights, so it now has its own lr\n"
        )

    def _get_kahan_rem(self, p: torch.Tensor, state: dict):
        # Transient bf16 Kahan remainder (never saved/restored); lazily initialized on first update
        if self.kahan_bits == 0 or p.dtype != torch.bfloat16:
            return None
        if self.kahan_bits == 4:
            want_shape, want_dtype = ((p.numel() + 1) // 2,), torch.uint8
        elif self.kahan_bits == 8:
            want_shape, want_dtype = p.shape, torch.int8
        else:
            want_shape, want_dtype = p.shape, torch.int16
        rem = state.get("kahan_rem")
        if (
            not isinstance(rem, torch.Tensor)
            or rem.shape != want_shape
            or rem.dtype != want_dtype
            or rem.device != p.device
        ):
            rem = torch.zeros(want_shape, dtype=want_dtype, device=p.device)
            state["kahan_rem"] = rem
        return rem

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        state = self.state[p]
        state["step"] = 0
        if p in self._solo:
            state["solo"] = self._solo[p]
        # Inherit live pool lr so dropped/restarted params (e.g. merge_network_on_save) never desync
        pi = self._param_pool_index.get(p)
        pool_lr = self._pool_lr_t[pi] if pi is not None else None
        if pool_lr is not None:
            state["lr"] = pool_lr.to(device=p.device, dtype=torch.float32, copy=True)
        else:
            lr_t = torch.tensor(
                min(max(float(group["lr"]), group["min_lr"]), group["max_lr"]),
                dtype=torch.float32,
                device=p.device,
            )
            state["lr"] = lr_t
            if pi is not None:
                self._pool_lr_t[pi] = lr_t.clone()
        state["recent_move"] = torch.zeros(p.shape, dtype=torch.int8, device=p.device)
        state["move_scale"] = torch.tensor(1.0, dtype=torch.float32, device=p.device)
        if p.dim() >= 2:
            rows = p.shape[0]
            cols = p.numel() // rows
            state["exp_avg_sq_row"] = torch.zeros(
                rows, dtype=torch.float32, device=p.device
            )
            state["exp_avg_sq_col"] = torch.zeros(
                cols, dtype=torch.float32, device=p.device
            )
            if rows >= 2 and cols >= 2:
                u = torch.zeros(rows, dtype=torch.float32, device=p.device)
                u[0] = 1.0
                v = torch.zeros(cols, dtype=torch.float32, device=p.device)
                v[0] = 1.0
                state["dom_u"] = u
                state["dom_v"] = v
        else:
            state["exp_avg_sq"] = torch.zeros(
                p.shape, dtype=torch.float32, device=p.device
            )

    @staticmethod
    def _householder_vec(target_dir: torch.Tensor):
        # Symmetric orthogonal reflector mapping target_dir -> +/- e_0; sync-free
        h = target_dir.clone()
        h0 = h[0]
        h[0] = h0 + torch.where(h0 >= 0.0, torch.ones_like(h0), -torch.ones_like(h0))
        beta = 2.0 / torch.dot(h, h).clamp(min=1e-30)
        return h, beta

    @staticmethod
    def _reflect_inplace_(
        mat: torch.Tensor,
        hu: torch.Tensor,
        bu: torch.Tensor,
        hv: torch.Tensor,
        bv: torch.Tensor,
    ) -> None:
        proj_col = torch.mv(mat.t(), hu)
        mat.addr_(hu * (-bu), proj_col)
        proj_row = torch.mv(mat, hv)
        mat.addr_(proj_row, hv * (-bv))

    @staticmethod
    def _quantize_int8_sr_(
        dst_i8: torch.Tensor, scale_t: torch.Tensor, src_fp32: torch.Tensor
    ) -> None:
        # Unbiased stochastic rounding into symmetric int8; mutates src_fp32 in place
        scale = src_fp32.abs().max().clamp(min=1e-12) / 127.0
        scale_t.copy_(scale)
        src_fp32.div_(scale).add_(torch.rand_like(src_fp32)).floor_().clamp_(
            -127.0, 127.0
        )
        dst_i8.copy_(src_fp32.to(torch.int8))

    def _accum_group_stats(
        self,
        gi: int,
        p: torch.Tensor,
        dot: torch.Tensor,
        grad_sq: torch.Tensor,
        m_sq: torch.Tensor,
    ) -> None:
        # Per-tensor Cauchy-Schwarz bound avoids cross-term inflation from tiny high-grad norms/heads
        bound = (grad_sq * m_sq).sqrt()
        if self.auto_isolate_sensitive_layers:
            self._group_bounds[gi][p] = bound
        if self._group_dot[gi] is None:
            self._group_dot[gi] = dot
            self._group_denom[gi] = bound.clone()
        else:
            acc = self._group_dot[gi]
            dev = acc.device
            acc.add_(dot if dot.device == dev else dot.to(dev))
            self._group_denom[gi].add_(
                bound if bound.device == dev else bound.to(dev)
            )

    # -------------------------------------------------------------- per-param

    def _update_param_triton(
        self, p: torch.Tensor, state: dict, group: dict, gi
    ) -> None:
        raw_grad = p.grad
        if not raw_grad.is_contiguous():
            raw_grad = raw_grad.contiguous()

        numel = p.numel()
        dev = p.device
        step = state["step"]
        compute_dot = step >= 1 and gi is not None

        # Single reusable fp32 working buffer (holds grad -> update -> new_move)
        work = torch.empty(p.shape, dtype=torch.float32, device=dev)
        stats = torch.zeros(3, dtype=torch.float32, device=dev)

        BLOCK_1D = 1024
        grid_1d = (triton.cdiv(numel, BLOCK_1D),)
        _am5_prep_and_dot_kernel[grid_1d](
            raw_grad,
            state["recent_move"],
            state["move_scale"],
            work,
            stats,
            numel,
            COMPUTE_DOT=compute_dot,
            BLOCK=BLOCK_1D,
        )

        grad_sq_sum = stats[0]
        has_grad = (grad_sq_sum > 0.0).to(torch.float32)

        beta2 = group["beta2"]
        eps = group["eps"]
        # Stage state updates into locals so a mid-step Triton failure cannot corrupt state
        new_dom_u = None
        new_dom_v = None
        new_row = None
        new_col = None
        new_v = None

        if p.dim() >= 2:
            rows = p.shape[0]
            cols = numel // rows
            mat = work.view(rows, cols)
            if rows >= 2 and cols >= 2:
                dom_u = state["dom_u"]
                dom_v = state["dom_v"]
                # Direction of mat @ dom_v is invariant to positive scalar grad_rms
                new_u = torch.mv(mat, dom_v)
                new_v_vec = torch.mv(mat.t(), dom_u)
                grad_rms = (grad_sq_sum / float(numel)).sqrt()
                inv_rms = 1.0 / grad_rms.clamp(min=1e-30)
                new_u.mul_(inv_rms)
                new_v_vec.mul_(inv_rms)
                new_u.mul_(torch.where(torch.dot(new_u, dom_u) >= 0.0, 1.0, -1.0))
                new_v_vec.mul_(torch.where(torch.dot(new_v_vec, dom_v) >= 0.0, 1.0, -1.0))
                u_norm = new_u.norm()
                v_norm = new_v_vec.norm()
                # Seed directions directly on step 0 so [0, 0] doesn't absorb a startup spike
                dir_alpha = 1.0 if step == 0 else (1.0 - self.dir_decay)
                u_w = dir_alpha * (u_norm > 1e-12).to(torch.float32)
                v_w = dir_alpha * (v_norm > 1e-12).to(torch.float32)
                new_dom_u = dom_u * (1.0 - u_w) + (new_u / u_norm.clamp(min=1e-12)) * u_w
                new_dom_u.div_(new_dom_u.norm().clamp(min=1e-12))
                new_dom_v = dom_v * (1.0 - v_w) + (new_v_vec / v_norm.clamp(min=1e-12)) * v_w
                new_dom_v.div_(new_dom_v.norm().clamp(min=1e-12))

                hu, bu = self._householder_vec(new_dom_u)
                hv, bv = self._householder_vec(new_dom_v)
                hu_scaled = hu * bu
                hv_scaled = hv * bv

                BM, BN = 32, 128
                grid_2d = (triton.cdiv(rows, BM), triton.cdiv(cols, BN))

                # Forward left HH fused with 1/grad_rms scaling
                proj_col = torch.mv(mat.t(), hu)
                _am5_scale_left_hh_kernel[grid_2d](
                    mat, hu_scaled, proj_col, stats, rows, cols, float(numel), BM, BN
                )

                # Forward right HH fused with row/col squared-sum reductions
                proj_row = torch.mv(mat, hv)
                row_sq = torch.zeros(rows, dtype=torch.float32, device=dev)
                col_sq = torch.zeros(cols, dtype=torch.float32, device=dev)
                _am5_right_hh_and_sq_kernel[grid_2d](
                    mat, proj_row, hv_scaled, row_sq, col_sq, rows, cols, BM, BN
                )

                row_sq.div_(cols).add_(eps)
                col_sq.div_(rows).add_(eps)
                new_row = state["exp_avg_sq_row"].mul(beta2).add_(row_sq, alpha=1.0 - beta2)
                new_col = state["exp_avg_sq_col"].mul(beta2).add_(col_sq, alpha=1.0 - beta2)
                r = (new_row / new_row.mean(dim=-1, keepdim=True)).rsqrt_()
                c = new_col.rsqrt()

                # Adafactor scaling fused with backward left-HH projection
                proj_col2 = torch.zeros(cols, dtype=torch.float32, device=dev)
                _am5_adafactor_and_proj_col_kernel[grid_2d](
                    mat, r, c, hu, proj_col2, rows, cols, BM, BN
                )

                # Backward left HH fused with backward right-HH projection
                proj_row2 = torch.zeros(rows, dtype=torch.float32, device=dev)
                _am5_left_hh_and_proj_row_kernel[grid_2d](
                    mat, hu_scaled, proj_col2, hv, proj_row2, rows, cols, BM, BN
                )

                # Backward right HH fused with update squared-norm reduction
                u_sq = torch.zeros(1, dtype=torch.float32, device=dev)
                _am5_right_hh_and_u_sq_kernel[grid_2d](
                    mat, proj_row2, hv_scaled, u_sq, rows, cols, BM, BN
                )
            else:
                grad_rms = (grad_sq_sum / float(numel)).sqrt()
                work.div_(grad_rms.clamp(min=1e-30))
                r_sq = (
                    torch.linalg.vector_norm(mat, dim=-1).square_().div_(cols).add_(eps)
                )
                c_sq = (
                    torch.linalg.vector_norm(mat, dim=-2).square_().div_(rows).add_(eps)
                )
                new_row = state["exp_avg_sq_row"].mul(beta2).add_(r_sq, alpha=1.0 - beta2)
                new_col = state["exp_avg_sq_col"].mul(beta2).add_(c_sq, alpha=1.0 - beta2)
                r = (new_row / new_row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1)
                c = new_col.rsqrt().unsqueeze(-2)
                mat.mul_(r).mul_(c)
                u_sq = (work * work).sum().view(1)
        else:
            grad_rms = (grad_sq_sum / float(numel)).sqrt()
            work.div_(grad_rms.clamp(min=1e-30))
            new_v = state["exp_avg_sq"].mul(beta2).addcmul_(work, work, value=1.0 - beta2)
            work.mul_(new_v.add(eps).rsqrt_())
            u_sq = (work * work).sum().view(1)

        dtype_code = (
            0
            if p.dtype == torch.float32
            else (1 if p.dtype == torch.bfloat16 else 2)
        )
        rem = self._get_kahan_rem(p, state)
        kahan_bits = self.kahan_bits if rem is not None else 0
        wd = float(group["weight_decay"])
        max_abs_i32 = torch.zeros(1, dtype=torch.int32, device=dev)
        if kahan_bits == 4:
            _am5_weight_and_move_k4_kernel[grid_1d](
                p,
                rem,
                work,
                state["recent_move"],
                state["move_scale"],
                state["lr"],
                stats,
                u_sq,
                max_abs_i32,
                wd,
                self.move_decay,
                self._next_seed(),
                numel,
                float(numel),
                HAS_WD=(wd != 0.0),
                USE_MOMENTUM=self.use_momentum,
                HALF_BLOCK=BLOCK_1D // 2,
            )
        else:
            rem_ptr = rem if rem is not None else state["recent_move"]
            _am5_weight_and_move_kernel[grid_1d](
                p,
                rem_ptr,
                work,
                state["recent_move"],
                state["move_scale"],
                state["lr"],
                stats,
                u_sq,
                max_abs_i32,
                wd,
                self.move_decay,
                self._next_seed(),
                numel,
                float(numel),
                HAS_WD=(wd != 0.0),
                DTYPE_CODE=dtype_code,
                KAHAN_BITS=kahan_bits,
                USE_MOMENTUM=self.use_momentum,
                BLOCK=BLOCK_1D,
            )
        _am5_quantize_move_sr_kernel[grid_1d](
            work,
            state["recent_move"],
            max_abs_i32,
            state["move_scale"],
            self._next_seed(),
            numel,
            BLOCK=BLOCK_1D,
        )

        # Commit staged optimizer state and group stats only after all Triton kernels succeed
        if new_dom_u is not None:
            state["dom_u"].copy_(new_dom_u)
            state["dom_v"].copy_(new_dom_v)
        if new_row is not None:
            state["exp_avg_sq_row"].copy_(new_row)
            state["exp_avg_sq_col"].copy_(new_col)
        if new_v is not None:
            state["exp_avg_sq"].copy_(new_v)
        if compute_dot:
            self._accum_group_stats(
                gi, p, stats[1].clone(), grad_sq_sum.clone(), stats[2] * has_grad
            )

        state["step"] = step + 1
        p.grad = None

    @torch.no_grad()
    def _update_param(self, p: torch.Tensor, group: dict) -> None:
        if p.grad is None:
            return
        state = self.state[p]
        if len(state) == 0:
            self._init_state(p, group)

        if p.grad.is_sparse:
            raise RuntimeError("Automagic5 does not support sparse gradients.")

        pi = self._param_pool_index.get(p)

        if (
            self.use_triton
            and p.is_cuda
            and p.is_contiguous()
            and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and _probe_triton_device(p.device)
        ):
            try:
                self._update_param_triton(p, state, group, pi)
                return
            except Exception as e:
                print(
                    f"Automagic5: Triton kernel failed ({type(e).__name__}: {e}); "
                    "falling back to unfused PyTorch."
                )
                self.use_triton = False
                _TRITON_DEVICE_OK[p.device] = False

        grad = p.grad
        if grad.dtype != torch.float32:
            grad = grad.to(torch.float32, memory_format=torch.contiguous_format)
        else:
            grad = grad.contiguous().clone()
        grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        step = state["step"]
        recent_move = state["recent_move"].to(torch.float32).mul_(state["move_scale"])
        grad_sq_sum = (grad * grad).sum()
        has_grad = (grad_sq_sum > 0.0).to(torch.float32)

        # Accumulate pooled raw_grad . recent_move cosine terms before updating recent_move
        if step >= 1 and pi is not None:
            dot = (grad * recent_move).sum()
            m_sq = (recent_move * recent_move).sum() * has_grad
            self._accum_group_stats(pi, p, dot, grad_sq_sum.clone(), m_sq)

        beta2 = group["beta2"]
        eps = group["eps"]
        grad_rms = (grad_sq_sum / grad.numel()).sqrt()
        grad.div_(grad_rms.clamp(min=1e-30))

        if p.dim() >= 2:
            rows = p.shape[0]
            cols = p.numel() // rows
            mat = grad.view(rows, cols)
            has_rot = rows >= 2 and cols >= 2
            if has_rot:
                dom_u = state["dom_u"]
                dom_v = state["dom_v"]
                new_u = torch.mv(mat, dom_v)
                new_v = torch.mv(mat.t(), dom_u)
                new_u.mul_(torch.where(torch.dot(new_u, dom_u) >= 0.0, 1.0, -1.0))
                new_v.mul_(torch.where(torch.dot(new_v, dom_v) >= 0.0, 1.0, -1.0))
                u_norm = new_u.norm()
                v_norm = new_v.norm()
                dir_alpha = 1.0 if step == 0 else (1.0 - self.dir_decay)
                u_w = dir_alpha * (u_norm > 1e-12).to(torch.float32)
                v_w = dir_alpha * (v_norm > 1e-12).to(torch.float32)
                dom_u.mul_(1.0 - u_w).add_(
                    new_u / u_norm.clamp(min=1e-12), alpha=u_w
                )
                dom_u.div_(dom_u.norm().clamp(min=1e-12))
                dom_v.mul_(1.0 - v_w).add_(
                    new_v / v_norm.clamp(min=1e-12), alpha=v_w
                )
                dom_v.div_(dom_v.norm().clamp(min=1e-12))

                hu, bu = self._householder_vec(dom_u)
                hv, bv = self._householder_vec(dom_v)
                self._reflect_inplace_(mat, hu, bu, hv, bv)

            r_sq = (
                torch.linalg.vector_norm(mat, dim=-1)
                .square_()
                .div_(cols)
                .add_(eps)
            )
            c_sq = (
                torch.linalg.vector_norm(mat, dim=-2)
                .square_()
                .div_(rows)
                .add_(eps)
            )
            row = state["exp_avg_sq_row"].mul_(beta2).add_(r_sq, alpha=1.0 - beta2)
            col = state["exp_avg_sq_col"].mul_(beta2).add_(c_sq, alpha=1.0 - beta2)
            r = (row / row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1)
            c = col.rsqrt().unsqueeze(-2)
            mat.mul_(r).mul_(c)

            if has_rot:
                self._reflect_inplace_(mat, hu, bu, hv, bv)
            update = grad
        else:
            v = state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            update = grad.mul_(v.add(eps).rsqrt_())

        u_rms = self._rms(update).clamp(min=1e-30)
        update.mul_(has_grad / u_rms)

        recent_move.mul_(self.move_decay).add_(update, alpha=1.0 - self.move_decay)
        step_dir = recent_move.clone() if self.use_momentum else update
        self._quantize_int8_sr_(state["recent_move"], state["move_scale"], recent_move)

        state["step"] = step + 1
        lr_t = state["lr"]
        wd = group["weight_decay"]

        if p.dtype == torch.float32:
            if wd != 0.0:
                step_dir.add_(p, alpha=wd)
            p.addcmul_(step_dir, lr_t, value=-1.0)
        elif p.dtype == torch.bfloat16 and self.kahan_bits > 0:
            rem = self._get_kahan_rem(p, state)
            p_bits = p.to(torch.float32).view(torch.int32)
            # Zero stale remainder when weight is +/-0.0 to avoid int32 underflow into NaN -> 0 freeze
            nz = (p_bits & 0x7FFFFFFF) != 0
            if self.kahan_bits == 16:
                rem_i32 = torch.where(nz, rem.to(torch.int32), 0)
                new_p_fp32 = (p_bits + rem_i32).view(torch.float32)
            elif self.kahan_bits == 8:
                rem_i32 = torch.where(nz, rem.to(torch.int32) << 8, 0)
                new_p_fp32 = (p_bits + rem_i32).view(torch.float32)
            else:
                packed = rem.to(torch.int32)
                lo = ((packed & 0xF) ^ 8) - 8
                hi = (((packed >> 4) & 0xF) ^ 8) - 8
                rem_flat = torch.stack((lo, hi), dim=-1).reshape(-1)[: p.numel()].view_as(p)
                rem_i32 = torch.where(nz, rem_flat << 12, 0)
                new_p_fp32 = (p_bits + rem_i32).view(torch.float32)
            if wd != 0.0:
                step_dir.add_(new_p_fp32, alpha=wd)
            new_p_fp32.addcmul_(step_dir, lr_t, value=-1.0)
            bits = new_p_fp32.view(torch.int32)
            if self.kahan_bits == 16:
                bf16_bits = (bits + 0x8000) & (-65536)
                rem.copy_((bits - bf16_bits).to(torch.int16))
            elif self.kahan_bits == 8:
                rnd = torch.randint(
                    0, 256, bits.shape, device=bits.device, dtype=torch.int32
                )
                bits_24 = (bits + rnd) & (-256)
                bf16_bits = (bits_24 + 0x8000) & (-65536)
                rem.copy_(((bits_24 - bf16_bits) >> 8).to(torch.int8))
            else:
                rnd = torch.randint(
                    0, 4096, bits.shape, device=bits.device, dtype=torch.int32
                )
                bits_20 = (bits + rnd) & (-4096)
                bf16_bits = (bits_20 + 0x8000) & (-65536)
                rem_i4 = ((bits_20 - bf16_bits) >> 12).reshape(-1) & 0xF
                if rem_i4.numel() & 1:
                    rem_i4 = torch.cat((rem_i4, rem_i4.new_zeros(1)))
                rem.copy_((rem_i4[0::2] | (rem_i4[1::2] << 4)).to(torch.uint8))
            p.copy_(bf16_bits.view(torch.float32).to(torch.bfloat16))
        else:
            new_p_fp32 = p.to(torch.float32)
            if wd != 0.0:
                step_dir.add_(new_p_fp32, alpha=wd)
            new_p_fp32.addcmul_(step_dir, lr_t, value=-1.0)
            self._stochastic_copy_(p, new_p_fp32)

        p.grad = None

    # ----------------------------------------------------------- optimizer API

    def _apply_group_votes(self) -> None:
        if self.isolate_layers_that_contain and not self._param_names:
            print("\nAutomagic5: WARNING isolate_layers_that_contain is ignored, this trainer gives no layer names\n")
            self.isolate_layers_that_contain = []
        for pi, (group, pool_params, _, _) in enumerate(self._pools):
            dot = self._group_dot[pi]
            if dot is None:
                continue
            denom = self._group_denom[pi].clamp(min=1e-30)
            obs = dot / denom
            if self._group_sig_mean[pi] is None:
                self._group_sig_mean[pi] = obs.clone()
                self._group_sig_sq[pi] = (obs * obs).clone()
            else:
                self._group_sig_mean[pi].mul_(self.snr_decay).add_(
                    obs, alpha=1.0 - self.snr_decay
                )
                self._group_sig_sq[pi].mul_(self.snr_decay).add_(
                    obs * obs, alpha=1.0 - self.snr_decay
                )
            snr = self._group_sig_mean[pi] / self._group_sig_sq[pi].sqrt().clamp(
                min=1e-30
            )
            factor = torch.exp(snr * self.lr_rate)
            pool_lr = self._pool_lr_t[pi]
            if pool_lr is None:
                for p in pool_params:
                    st = self.state.get(p)
                    if st is not None and "lr" in st:
                        pool_lr = st["lr"].clone()
                        break
                if pool_lr is None:
                    pool_lr = torch.tensor(
                        min(max(float(group["lr"]), group["min_lr"]), group["max_lr"]),
                        dtype=torch.float32,
                        device=factor.device,
                    )
                self._pool_lr_t[pi] = pool_lr
            f = factor if factor.device == pool_lr.device else factor.to(pool_lr.device)
            pool_lr.mul_(f).clamp_(min=group["min_lr"], max=group["max_lr"])
            for p in pool_params:
                st = self.state.get(p)
                if st is None or "lr" not in st:
                    continue
                lr_t = st["lr"]
                lr_t.copy_(pool_lr if pool_lr.device == lr_t.device else pool_lr.to(lr_t.device))
            self._group_dot[pi] = None
            self._group_denom[pi] = None
        if self.auto_isolate_sensitive_layers:
            for pi in range(len(self._pools)):
                self._split_hijacked_pool(pi)

    def _pool_lr(self, pi: int, group: dict, pool_params: list) -> float:
        pool_lr = self._pool_lr_t[pi] if pi < len(self._pool_lr_t) else None
        if pool_lr is not None:
            return float(pool_lr)
        for p in pool_params:
            st = self.state.get(p)
            if st is not None and "lr" in st:
                return float(st["lr"])
        return float(group["lr"])

    def _shown_pools(self) -> list:
        # Isolated layers have their own logs; they only count when their group has nothing else
        shared = {id(g) for g, _, role, _ in self._pools if not role.startswith("solo_")}
        return [
            (pi, pool)
            for pi, pool in enumerate(self._pools)
            if id(pool[0]) not in shared or not pool[2].startswith("solo_")
        ]

    def get_learning_rates(self) -> list:
        by_group = {id(g): [0.0, 0] for g in self.param_groups}
        for pi, (group, pool_params, _, n) in self._shown_pools():
            acc = by_group.get(id(group))
            if acc is not None:
                acc[0] += self._pool_lr(pi, group, pool_params) * n
                acc[1] += n
        return [
            by_group[id(g)][0] / by_group[id(g)][1]
            if by_group[id(g)][1] > 0
            else float(g["lr"])
            for g in self.param_groups
        ]

    def get_avg_learning_rate(self) -> float:
        weighted, total = 0.0, 0
        for pi, (group, pool_params, _, n) in self._shown_pools():
            weighted += self._pool_lr(pi, group, pool_params) * n
            total += n
        if total > 0:
            return weighted / total
        lrs = [float(g["lr"]) for g in self.param_groups]
        return sum(lrs) / len(lrs) if lrs else float(self.defaults["lr"])

    def get_additional_logs(self) -> dict:
        if len(self._pools) <= 1:
            return {}
        by_role = {}
        for pi, (group, pool_params, role, n) in enumerate(self._pools):
            acc = by_role.setdefault(role, [0.0, 0])
            acc[0] += self._pool_lr(pi, group, pool_params) * n
            acc[1] += n
        return {
            f"lr/{role}": weighted / total
            for role, (weighted, total) in by_role.items()
            if total > 0
        }

    def state_dict(self):
        sd = super().state_dict()
        # Omit transient bf16 Kahan remainder without mutating live self.state
        sd["state"] = {
            k: {sk: sv for sk, sv in v.items() if sk != "kahan_rem"}
            if isinstance(v, dict)
            else v
            for k, v in sd["state"].items()
        }
        if self.auto_isolate_sensitive_layers or self._solo:
            count = sum(p.numel() for p in self._solo)
            print(
                f"Automagic5: {len(self._solo)} sensitive layers isolated ({count:,} parameters)"
            )
            for p in self._solo:
                # From the pool, the param's own state may have been dropped
                pi = self._param_pool_index[p]
                lr = self._pool_lr(pi, self._pools[pi][0], [p])
                print(f"  - {self._describe_param(p)}, lr {lr:.2e}")
        return sd

    def load_state_dict(self, state_dict):
        # Capture exact fp32 scalars before base load_state_dict casts fp state to param.dtype
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        param_saved_state = {}
        for sg, g in zip(saved_groups, self.param_groups):
            for old_id, p in zip(sg.get("params", ()), g["params"]):
                if old_id in saved_state:
                    param_saved_state[p] = saved_state[old_id]

        # Call base Optimizer directly so Automagic3 does not allocate unused sign_history
        torch.optim.Optimizer.load_state_dict(self, state_dict)
        for group in self.param_groups:
            for k, v in self.defaults.items():
                group[k] = v
        # Same split order as before, so the solo_N logs keep their numbers
        solo = [
            (int(st["solo"]), p)
            for p, st in param_saved_state.items()
            if self.auto_isolate_sensitive_layers
            and isinstance(st, dict)
            and st.get("solo")
        ]
        self._solo = {p: n for n, p in sorted(solo, key=lambda x: x[0])}
        self._isolate_named_layers()
        self._rebuild_group_index()

        # Sync each vote pool to the geometric median of its saved LRs
        pool_med = {}
        for pi, (pool_group, pool_params, _, _) in enumerate(self._pools):
            lrs = []
            for p in pool_params:
                orig = param_saved_state.get(p)
                lr_src = orig.get("lr") if isinstance(orig, dict) else None
                if not isinstance(lr_src, torch.Tensor):
                    st = self.state.get(p)
                    lr_src = st.get("lr") if st is not None else None
                if isinstance(lr_src, torch.Tensor):
                    lrs.append(lr_src)
            if lrs:
                dev = lrs[0].device
                med = (
                    torch.stack([t.to(torch.float32).to(dev) for t in lrs])
                    .log_()
                    .median()
                    .exp_()
                )
                med = med.clamp(min=pool_group["min_lr"], max=pool_group["max_lr"])
                pool_med[pi] = med
                self._pool_lr_t[pi] = med.clone()

        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                orig = param_saved_state.get(p) or {}
                if p in self._solo:
                    st["solo"] = self._solo[p]
                else:
                    st.pop("solo", None)
                # Drop legacy v3/v4 keys and transient Kahan remainder on resume
                for old_key in ("sign_history", "hist_idx", "hist_fill", "sens_ref", "kahan_rem"):
                    st.pop(old_key, None)

                med = pool_med.get(self._param_pool_index.get(p))
                if isinstance(st.get("lr"), torch.Tensor):
                    st["lr"] = st["lr"].to(torch.float32)
                    if med is not None:
                        st["lr"].copy_(med.to(st["lr"].device))
                else:
                    st["lr"] = torch.tensor(
                        min(max(float(group["lr"]), group["min_lr"]), group["max_lr"]),
                        dtype=torch.float32,
                        device=p.device,
                    )
                if not isinstance(st.get("step"), int):
                    st["step"] = 0

                # Restore fp32 / int8 dtypes (preserving fp32 move_scale from saved_state)
                rm = st.get("recent_move")
                ms = orig.get("move_scale", st.get("move_scale"))
                if (
                    isinstance(rm, torch.Tensor)
                    and rm.shape == p.shape
                    and isinstance(ms, torch.Tensor)
                ):
                    st["recent_move"] = rm.to(torch.int8)
                    st["move_scale"] = ms.to(
                        device=p.device, dtype=torch.float32
                    ).clone()
                else:
                    st["recent_move"] = torch.zeros(
                        p.shape, dtype=torch.int8, device=p.device
                    )
                    st["move_scale"] = torch.tensor(
                        1.0, dtype=torch.float32, device=p.device
                    )

                if p.dim() >= 2:
                    rows = p.shape[0]
                    cols = p.numel() // rows
                    er = st.get("exp_avg_sq_row")
                    ec = st.get("exp_avg_sq_col")
                    st["exp_avg_sq_row"] = (
                        er.to(torch.float32)
                        if isinstance(er, torch.Tensor) and er.shape == (rows,)
                        else torch.zeros(rows, dtype=torch.float32, device=p.device)
                    )
                    st["exp_avg_sq_col"] = (
                        ec.to(torch.float32)
                        if isinstance(ec, torch.Tensor) and ec.shape == (cols,)
                        else torch.zeros(cols, dtype=torch.float32, device=p.device)
                    )
                    if rows >= 2 and cols >= 2:
                        du = st.get("dom_u")
                        dv = st.get("dom_v")
                        if (
                            isinstance(du, torch.Tensor)
                            and du.shape == (rows,)
                            and isinstance(dv, torch.Tensor)
                            and dv.shape == (cols,)
                        ):
                            st["dom_u"] = du.to(torch.float32)
                            st["dom_v"] = dv.to(torch.float32)
                        else:
                            u = torch.zeros(rows, dtype=torch.float32, device=p.device)
                            u[0] = 1.0
                            v = torch.zeros(cols, dtype=torch.float32, device=p.device)
                            v[0] = 1.0
                            st["dom_u"] = u
                            st["dom_v"] = v
                else:
                    ea = st.get("exp_avg_sq")
                    st["exp_avg_sq"] = (
                        ea.to(torch.float32)
                        if isinstance(ea, torch.Tensor) and ea.shape == p.shape
                        else torch.zeros(p.shape, dtype=torch.float32, device=p.device)
                    )
        # Pool index and _pool_lr_t were already built above; avoid wiping _pool_lr_t
