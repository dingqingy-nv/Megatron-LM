# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DSv4 shared-expert clamped SwiGLU that writes MXFP8 directly (opt-in, ``DSV4_MXPROD=1``).

Default path (``bias_swiglu_impl`` with ``clamp_value``, no bias): the torch.compile'd
``clamped_swiglu`` writes the bf16 activation [T, I], and ``linear_fc2`` (te.Linear) quantizes it
to E4M3 MXFP8 (rowwise + columnwise data, GEMM-swizzled E8M0 scales). In the backward the
compiled ``clamped_swiglu_back`` writes the bf16 gradient [T, 2I], and ``linear_fc1``'s backward
(``grad_output_preprocess``) quantizes it the same way.

With ``DSV4_MXPROD=1`` one CuTe DSL kernel per direction does both: it evaluates the activation
(or its gradient) with the instruction sequence of the Inductor kernels (libdevice ``expf``,
``div.full.f32``, Triton's ``sigmoid``, NaN-propagating bf16 clamps, the same fp32 operation
order and fma contraction), rounds to bf16 in registers, and writes the MXFP8 tensor TE would make
from that bf16 tensor, bit for bit (TE's amax, E8M0 code, reciprocal, fp32 scaling and E4M3
conversion, as in ``fused_q_norm_rope_mxfp8_grad``). fc2's forward and fc1's backward then take
the tensor as is and skip their quantize. The bf16 tensors are not written.

Work split: a CTA of NW warps covers 32 tokens x 64 NW output channels; thread (warp w, lane =
4 lt + lc) owns channels [64 w + 16 lc, +16) of tokens lt + 8 i (i < 4). The 32-channel rowwise
amax is one shuffle away (lane ^ 1) and the 32-token columnwise amax three (lane ^ 4, ^ 8, ^ 16).
"""

import os
from typing import Optional

import torch

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T as _T

    HAVE_CUTE_DSL = True
except ImportError:  # pragma: no cover
    HAVE_CUTE_DSL = False

_MX_BLOCK = 32
_TOKENS_PER_CTA = 32
_TPT = 4  # tokens per thread
# CTAs per SM the register allocation must allow (launch bound). 2 measured best at the SE shape:
# bwd 35.0 / 28.4 / 32.8 us at 1 / 2 / 3 (MXFP8-PROD dev job 104347).
_MIN_BLOCKS = 2
_LOGGED = set()


def log_once(tag: str, msg: str) -> None:
    """Print ``msg`` once per process for ``tag`` (proof-of-use / fallback lines)."""
    if tag in _LOGGED:
        return
    _LOGGED.add(tag)
    rank = os.environ.get("RANK", "?")
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
    except Exception:  # pragma: no cover
        pass
    print(f"[DSV4_MXPROD] rank {rank}: {msg}", flush=True)


def mxprod_enabled() -> bool:
    """Whether DSV4_MXPROD=1 turns the MXFP8-emitting producers on (default off)."""
    return os.getenv("DSV4_MXPROD", "0").lower() in ("1", "true", "yes", "on")


def _num_warps(inter: int) -> int:
    for nw in (8, 4, 2, 1):
        if inter % (64 * nw) == 0:
            return nw
    return 0


def swiglu_mxfp8_supported(tokens: int, inter: int) -> bool:
    """Tokens and I multiples of 128 (whole 128 x 4 swizzled scale tiles, no padding)."""
    return (
        HAVE_CUTE_DSL
        and tokens % 128 == 0
        and inter % 128 == 0
        and _num_warps(inter) > 0
        and tokens * 2 * inter < 2**31
    )


if HAVE_CUTE_DSL:
    Int32 = cutlass.Int32
    Int64 = cutlass.Int64
    Float32 = cutlass.Float32

    def _asm(ret, args, text, cons):
        return llvm.inline_asm(
            ret,
            [a.ir_value() for a in args],
            text,
            cons,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    # ---- bf16 pair helpers
    def _lo(w):
        """low bf16 of a pair as fp32 (exact)."""
        return Float32(_asm(_T.f32(), [Int32(w)], "shl.b32 $0, $1, 16;", "=f,r"))

    def _hi(w):
        """high bf16 of a pair as fp32 (exact)."""
        return Float32(_asm(_T.f32(), [Int32(w)], "and.b32 $0, $1, 0xFFFF0000;", "=f,r"))

    def _min10(w):
        """min.NaN.bf16x2(w, 10): the gate clamp of the Inductor kernels."""
        return Int32(_asm(_T.i32(), [Int32(w)], "{\n\t.reg .b32 c;\n\tmov.b32 c, 1092632864;\n\tmin.NaN.bf16x2 $0, $1, c;\n\t}", "=r,r"))

    def _clip10(w):
        """min.NaN(max.NaN(w, -10), 10) on a bf16 pair: the linear clamp."""
        return Int32(
            _asm(
                _T.i32(),
                [Int32(w)],
                "{\n\t.reg .b32 t, lo, hi;\n\tmov.b32 lo, -1054818016;\n\tmov.b32 hi, 1092632864;\n\t"
                "max.NaN.bf16x2 t, $1, lo;\n\tmin.NaN.bf16x2 $0, t, hi;\n\t}",
                "=r,r",
            )
        )

    def _le10_mask(w, inclusive=True):
        """(lo <= 10, hi <= 10) of a bf16 pair as fp32 1.0 / 0.0 (NaN -> 0): setp.le.bf16x2.
        inclusive=False uses < (setp.lt), matching a PyTorch whose scalar clamp has strict
        boundary subgradients (see fused_bias_swiglu._clamp_includes_boundaries)."""
        op = "le" if inclusive else "lt"
        r = _asm(
            _T.i64(),
            [Int32(w)],
            "{\n\t.reg .pred p, q;\n\t.reg .b32 a, b, c;\n\tmov.b32 c, 1092632864;\n\t"
            f"setp.{op}.bf16x2 p|q, $1, c;\n\t"
            "selp.b32 a, 0f3F800000, 0f00000000, p;\n\tselp.b32 b, 0f3F800000, 0f00000000, q;\n\t"
            "mov.b64 $0, {a, b};\n\t}",
            "=l,r",
        )
        return Int64(r)

    def _abs_le10_mask(w, inclusive=True):
        """(|lo| <= 10, |hi| <= 10) as fp32 1.0 / 0.0 (NaN -> 0), as the Inductor backward;
        inclusive=False uses < (see _le10_mask)."""
        op = "le" if inclusive else "lt"
        r = _asm(
            _T.i64(),
            [Int32(w)],
            "{\n\t.reg .pred p, q;\n\t.reg .b32 a, b, x, c;\n\tmov.b32 c, 1092632864;\n\t"
            "and.b32 x, $1, 2147450879;\n\t"
            f"setp.{op}.bf16x2 p|q, x, c;\n\t"
            "selp.b32 a, 0f3F800000, 0f00000000, p;\n\tselp.b32 b, 0f3F800000, 0f00000000, q;\n\t"
            "mov.b64 $0, {a, b};\n\t}",
            "=l,r",
        )
        return Int64(r)

    def _silu(a):
        """a / (expf(-a) + 1) with libdevice expf (ftz FMAs, ex2.approx.ftz) and div.full.f32,
        the instruction sequence of the Inductor kernels."""
        return Float32(
            _asm(
                _T.f32(),
                [Float32(a)],
                "{\n\t.reg .b32 n, t, j, k, r, e, s, d, c0, c1, c2, c3, c4, c5, c6;\n\t"
                "mov.b32 c0, 0f3F000000;\n\tmov.b32 c1, 0f3BBB989D;\n\tmov.b32 c2, 0f4B400001;\n\t"
                "mov.b32 c3, 0f437C0000;\n\tmov.b32 c4, 0f3FB8AA3B;\n\tmov.b32 c5, 0f32A57060;\n\t"
                "mov.b32 c6, 0f3F800000;\n\t"
                "neg.f32 n, $1;\n\t"
                "fma.rn.ftz.f32 t, n, c1, c0;\n\t"
                "cvt.ftz.sat.f32.f32 t, t;\n\t"
                "fma.rm.ftz.f32 j, t, c3, c2;\n\t"
                "add.f32 k, j, 0fCB40007F;\n\t"
                "neg.f32 k, k;\n\t"
                "fma.rn.ftz.f32 r, n, c4, k;\n\t"
                "fma.rn.ftz.f32 r, n, c5, r;\n\t"
                "shl.b32 s, j, 23;\n\t"
                "ex2.approx.ftz.f32 e, r;\n\t"
                "fma.rn.f32 d, e, s, c6;\n\t"
                "div.full.f32 $0, $1, d;\n\t}",
                "=f,f",
            )
        )

    def _sigmoid(a):
        """Triton's tl.sigmoid: 1 / (ex2.approx(a * -log2 e) + 1), div.full.f32."""
        return Float32(
            _asm(
                _T.f32(),
                [Float32(a)],
                "{\n\t.reg .b32 t, e, d, one;\n\tmov.b32 one, 0f3F800000;\n\t"
                "mul.f32 t, $1, 0fBFB8AA3B;\n\t"
                "ex2.approx.f32 e, t;\n\t"
                "add.f32 d, e, one;\n\t"
                "div.full.f32 $0, one, d;\n\t}",
                "=f,f",
            )
        )

    # ---- packed fp32 pairs (one b64 register; Blackwell f32x2 ops, per-lane IEEE rounding as scalar)
    def _unpk_bf16(w):
        """bf16 pair -> fp32 pair (exact)."""
        return Int64(
            _asm(
                _T.i64(),
                [Int32(w)],
                "{\n\t.reg .b32 l, h;\n\tshl.b32 l, $1, 16;\n\tand.b32 h, $1, 0xFFFF0000;\n\t"
                "mov.b64 $0, {l, h};\n\t}",
                "=l,r",
            )
        )

    def _mul2(a, b):
        return Int64(_asm(_T.i64(), [Int64(a), Int64(b)], "mul.rn.f32x2 $0, $1, $2;", "=l,l,l"))

    def _sig_term2(s, a):
        """fma(1 - s, a, 1) on fp32 pairs, as the Inductor backward (sub.f32x2 then fma.rn.f32x2)."""
        return Int64(
            _asm(
                _T.i64(),
                [Int64(s), Int64(a)],
                "{\n\t.reg .b64 one, t;\n\t.reg .b32 o;\n\tmov.b32 o, 0f3F800000;\n\t"
                "mov.b64 one, {o, o};\n\tsub.rn.f32x2 t, one, $1;\n\tfma.rn.f32x2 $0, t, $2, one;\n\t}",
                "=l,l,l",
            )
        )

    def _bf16x2_of(v):
        """fp32 pair -> bf16 pair (round to nearest even)."""
        return Int32(
            _asm(
                _T.i32(),
                [Int64(v)],
                "{\n\t.reg .b32 a, b;\n\tmov.b64 {a, b}, $1;\n\tcvt.rn.bf16x2.f32 $0, b, a;\n\t}",
                "=r,l",
            )
        )

    # ---- MXFP8 helpers: the instructions TE's MXFP8 quantize uses (from fused_q_norm_rope_mxfp8_grad)
    def _xamax(acc, w):
        return Int32(_asm(_T.i32(), [Int32(acc), Int32(w)], "max.xorsign.abs.bf16x2 $0, $1, $2;", "=r,r,r"))

    def _abs_lo(w):
        return Float32(
            _asm(_T.f32(), [Int32(w)], "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tand.b32 $0, t, 0x7FFFFFFF;\n\t}", "=f,r")
        )

    def _abs_hi(w):
        return Float32(_asm(_T.f32(), [Int32(w)], "and.b32 $0, $1, 0x7FFF0000;", "=f,r"))

    def _e8m0x2(a_lo, a_hi):
        return Int32(
            _asm(
                _T.i32(),
                [Float32(a_lo), Float32(a_hi)],
                "{\n\t.reg .f32 s0, s1;\n\t.reg .b16 c;\n\t"
                "mul.rn.f32 s0, $1, 0f3B124925;\n\tmul.rn.f32 s1, $2, 0f3B124925;\n\t"
                "cvt.rp.satfinite.ue8m0x2.f32 c, s1, s0;\n\tcvt.u32.u16 $0, c;\n\t}",
                "=r,f,f",
            )
        )

    def _rcp(code):
        return Float32(
            _asm(
                _T.f32(),
                [Int32(code)],
                "{\n\t.reg .b32 t;\n\tsub.s32 t, 254, $1;\n\tshl.b32 t, t, 23;\n\tmax.s32 $0, t, 4194304;\n\t}",
                "=f,r",
            )
        )

    def _pk(a, b):
        return Int64(_asm(_T.i64(), [Float32(a), Float32(b)], "mov.b64 $0, {$1, $2};", "=l,f,f"))

    def _q4(w0, s0, w1, s1):
        return Int32(
            _asm(
                _T.i32(),
                [Int32(w0), Int64(s0), Int32(w1), Int64(s1)],
                "{\n\t.reg .b64 z, y0, y1;\n\t.reg .f32 a0, a1, a2, a3;\n\t.reg .b16 c0, c1;\n\t"
                "mov.b64 z, 0;\n\t"
                "fma.rn.f32x2.bf16x2.f32x2.f32x2 y0, $1, $2, z;\n\t"
                "fma.rn.f32x2.bf16x2.f32x2.f32x2 y1, $3, $4, z;\n\t"
                "mov.b64 {a0, a1}, y0;\n\tmov.b64 {a2, a3}, y1;\n\t"
                "cvt.rn.satfinite.e4m3x2.f32 c0, a1, a0;\n\t"
                "cvt.rn.satfinite.e4m3x2.f32 c1, a3, a2;\n\t"
                "mov.b32 $0, {c0, c1};\n\t}",
                "=r,r,l,r,l",
            )
        )

    def _sel(idx, vals):
        r = Int32(vals[0])
        for q in range(1, len(vals)):
            r = Int32(
                _asm(
                    _T.i32(),
                    [Int32(idx), Int32(vals[q]), r],
                    "{\n\t.reg .pred p;\n\tsetp.eq.s32 p, $1, " + str(q) + ";\n\tselp.b32 $0, $2, $3, p;\n\t}",
                    "=r,r,r,r",
                )
            )
        return r

    _KERNEL_CACHE = {}

    def _quant_store(rD, t0, tb, col0, lt, lc, K_, T_, gRow, gCol, gRS, gCS, gOut, store_dbg):
        """Quantize the thread's 4 tokens x 16 channels (rD: 8 bf16 pairs per token) and store data,
        swizzled scales and (store_dbg) the bf16 values. Same code as the G4b-1 kernel."""
        ROW_TILES = (K_ // _MX_BLOCK) // 4
        COL_TILES = (T_ // _MX_BLOCK) // 4
        row_code = []
        row_rcp = []
        for i in range(_TPT):
            ra = Int32(0)
            for m in range(8):
                ra = _xamax(ra, rD[(i, m)])
            ra = _xamax(ra, cute.arch.shuffle_sync_bfly(ra, offset=1))
            amax = cute.arch.fmax(_abs_lo(ra), _abs_hi(ra))
            code = _e8m0x2(amax, amax) & 255
            row_code.append(code)
            row_rcp.append(_rcp(code))
        cm = []
        for m in range(8):
            c = rD[(0, m)]
            for i in range(1, _TPT):
                c = _xamax(c, rD[(i, m)])
            cm.append(c)
        for bit, xor in ((2, 16), (1, 8), (0, 4)):
            hb = (lt >> bit) & 1
            nh = len(cm) // 2
            nxt = []
            for q in range(nh):
                send = _sel(hb, [cm[q + nh], cm[q]])
                keep = _sel(hb, [cm[q], cm[q + nh]])
                nxt.append(_xamax(keep, cute.arch.shuffle_sync_bfly(send, offset=xor)))
            cm = nxt
        my_codes = _e8m0x2(_abs_lo(cm[0]), _abs_hi(cm[0]))
        col_rcp = []
        for m in range(8):
            cw_m = cute.arch.shuffle_sync(my_codes, offset=lc + 4 * m)
            col_rcp.append(_pk(_rcp(cw_m & 255), _rcp((cw_m >> 8) & 255)))
        for i in range(_TPT):
            t = t0 + lt + 8 * i
            rq = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Int32)
            cq = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Int32)
            rr = _pk(row_rcp[i], row_rcp[i])
            for n in range(4):
                rq[n] = _q4(rD[(i, 2 * n)], rr, rD[(i, 2 * n + 1)], rr)
                cq[n] = _q4(rD[(i, 2 * n)], col_rcp[2 * n], rD[(i, 2 * n + 1)], col_rcp[2 * n + 1])
            cute.autovec_copy(rq, gRow[(t, col0 // 16, None)])
            cute.autovec_copy(cq, gCol[(t, col0 // 16, None)])
            if cutlass.const_expr(store_dbg):
                for j in range(2):
                    ob = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Int32)
                    for n in range(4):
                        ob[n] = rD[(i, 4 * j + n)]
                    cute.autovec_copy(ob, gOut[(t, col0 // 8 + j, None)])
        kb = col0 >> 5
        rbase = ((tb >> 2) * ROW_TILES + (kb >> 2)) * 512 + (tb & 3) * 4 + (kb & 3)
        cbase = ((col0 >> 7) * COL_TILES + (tb >> 2)) * 512 + (col0 & 31) * 16 + ((col0 & 127) >> 5) * 4 + (tb & 3)
        half = lc % 2
        gRS[rbase + (lt + 8 * (2 * half)) * 16] = cutlass.Uint8(_sel(half, [row_code[0], row_code[2]]))
        gRS[rbase + (lt + 8 * (2 * half + 1)) * 16] = cutlass.Uint8(_sel(half, [row_code[1], row_code[3]]))
        gCS[cbase + lt * 32] = cutlass.Uint8(my_codes & 255)
        gCS[cbase + lt * 32 + 16] = cutlass.Uint8((my_codes >> 8) & 255)

    def _build(T_, I_, backward, store_dbg, quant_only, inclusive=True):
        """fwd: Y [T, 2I] -> MXFP8 of clamped_swiglu(Y) [T, I].
        bwd: G [T, I], Y [T, 2I] -> MXFP8 of clamped_swiglu_back(G, Y) [T, 2I]; inclusive picks the
        clamp-boundary subgradient (<= vs <) of the installed PyTorch's clamped_swiglu_back.
        quant_only (unit tests, fwd only): quantize the gate half Y[:, :I] as given."""
        NW = _num_warps(I_)
        NTH = 32 * NW
        K_ = 2 * I_ if backward else I_
        CPC = 64 * NW  # output channels per CTA (per half)

        def body(tidx, bx, by, gY, gG, gRow, gCol, gRS, gCS, gOut):
            """The whole thread's work (a plain function: its Python loops unroll at trace time)."""
            w = tidx >> 5
            lane = tidx & 31
            lc = lane & 3
            lt = lane >> 2
            c = by * CPC + w * 64 + lc * 16  # first of the thread's 16 channels in [0, I)
            tb = bx
            t0 = bx * _TOKENS_PER_CTA
            rY1 = cute.make_rmem_tensor(cute.make_layout((_TPT, 2, 4), stride=(8, 4, 1)), Int32)
            rY2 = cute.make_rmem_tensor(cute.make_layout((_TPT, 2, 4), stride=(8, 4, 1)), Int32)
            rGg = cute.make_rmem_tensor(cute.make_layout((_TPT, 2, 4), stride=(8, 4, 1)), Int32)
            for i in range(_TPT):
                t = t0 + lt + 8 * i
                for j in range(2):
                    cute.autovec_copy(gY[(t, c // 8 + j, None)], rY1[(i, j, None)])
                    if cutlass.const_expr(not quant_only):
                        cute.autovec_copy(gY[(t, (I_ + c) // 8 + j, None)], rY2[(i, j, None)])
                    if cutlass.const_expr(backward):
                        cute.autovec_copy(gG[(t, c // 8 + j, None)], rGg[(i, j, None)])
            rD = cute.make_rmem_tensor(cute.make_layout((_TPT, 8), stride=(8, 1)), Int32)
            if cutlass.const_expr(not backward):
                for i in range(_TPT):
                    for m in range(8):
                        y1 = rY1[(i, m // 4, m % 4)]
                        if cutlass.const_expr(quant_only):
                            rD[(i, m)] = y1
                        else:
                            y2 = rY2[(i, m // 4, m % 4)]
                            a = _min10(y1)
                            sl = _pk(_silu(_lo(a)), _silu(_hi(a)))
                            rD[(i, m)] = _bf16x2_of(_mul2(sl, _unpk_bf16(_clip10(y2))))
                _quant_store(rD, t0, tb, c, lt, lc, K_, T_, gRow, gCol, gRS, gCS, gOut, store_dbg)
            else:
                rD2 = cute.make_rmem_tensor(cute.make_layout((_TPT, 8), stride=(8, 1)), Int32)
                for i in range(_TPT):
                    for m in range(8):
                        y1 = rY1[(i, m // 4, m % 4)]
                        y2 = rY2[(i, m // 4, m % 4)]
                        g = rGg[(i, m // 4, m % 4)]
                        a = _min10(y1)
                        alo = _lo(a)
                        ahi = _hi(a)
                        A = _pk(alo, ahi)
                        G = _unpk_bf16(g)
                        S = _pk(_sigmoid(alo), _sigmoid(ahi))
                        # gate grad: ((g s) (1 + a (1 - s))) b mask1, the Inductor order
                        t3 = _mul2(_mul2(S, G), _sig_term2(S, A))
                        d1 = _mul2(_mul2(t3, _unpk_bf16(_clip10(y2))), _le10_mask(y1, inclusive))
                        # linear grad: (silu(a) g) mask2
                        SL = _pk(_silu(alo), _silu(ahi))
                        d2 = _mul2(_mul2(SL, G), _abs_le10_mask(y2, inclusive))
                        rD[(i, m)] = _bf16x2_of(d1)
                        rD2[(i, m)] = _bf16x2_of(d2)
                _quant_store(rD, t0, tb, c, lt, lc, K_, T_, gRow, gCol, gRS, gCS, gOut, store_dbg)
                _quant_store(rD2, t0, tb, I_ + c, lt, lc, K_, T_, gRow, gCol, gRS, gCS, gOut, store_dbg)

        @cute.kernel
        def se_swiglu_mxfp8_kern(gY: cute.Tensor, gG: cute.Tensor, gRow: cute.Tensor, gCol: cute.Tensor,
                 gRS: cute.Tensor, gCS: cute.Tensor, gOut: cute.Tensor):
            tidx, _, _ = cute.arch.thread_idx()
            bx, by, _ = cute.arch.block_idx()
            body(tidx, bx, by, gY, gG, gRow, gCol, gRS, gCS, gOut)

        @cute.jit
        def host(pY: cute.Pointer, pG: cute.Pointer, pRow: cute.Pointer, pCol: cute.Pointer,
                 pRS: cute.Pointer, pCS: cute.Pointer, pOut: cute.Pointer, stream: cuda.CUstream):
            gY = cute.make_tensor(pY, cute.make_layout((T_, (2 * I_) // 8, 4), stride=(I_, 4, 1)))
            gG = cute.make_tensor(pG, cute.make_layout((T_, I_ // 8, 4), stride=(I_ // 2, 4, 1)))
            gRow = cute.make_tensor(pRow, cute.make_layout((T_, K_ // 16, 4), stride=(K_ // 4, 4, 1)))
            gCol = cute.make_tensor(pCol, cute.make_layout((T_, K_ // 16, 4), stride=(K_ // 4, 4, 1)))
            gOut = cute.make_tensor(pOut, cute.make_layout((T_, K_ // 8, 4), stride=(K_ // 2, 4, 1)))
            gRS = cute.make_tensor(pRS, cute.make_layout((T_ * K_ // _MX_BLOCK,), stride=(1,)))
            gCS = cute.make_tensor(pCS, cute.make_layout((T_ * K_ // _MX_BLOCK,), stride=(1,)))
            se_swiglu_mxfp8_kern(gY, gG, gRow, gCol, gRS, gCS, gOut).launch(
                grid=[T_ // _TOKENS_PER_CTA, I_ // CPC, 1], block=[NTH, 1, 1], stream=stream,
                min_blocks_per_mp=_MIN_BLOCKS,
            )

        return host

    def _ptr(dtype, t, align=16):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _launch(y, g, out_mx, out_bf16, backward, quant_only=False):
    tokens, two_i = y.shape
    inter = two_i // 2
    assert swiglu_mxfp8_supported(tokens, inter)
    assert y.is_contiguous() and y.dtype == torch.bfloat16
    if backward:
        assert g.is_contiguous() and g.dtype == torch.bfloat16 and g.shape == (tokens, inter)
    k = two_i if backward else inter
    rw, rs = out_mx._rowwise_data, out_mx._rowwise_scale_inv
    cw, cs = out_mx._columnwise_data, out_mx._columnwise_scale_inv
    assert rw.numel() == tokens * k and cw.numel() == tokens * k
    assert rs.numel() == tokens * k // _MX_BLOCK and cs.numel() == tokens * k // _MX_BLOCK
    gg = g if backward else y
    out = out_bf16 if out_bf16 is not None else y
    for t in (y, gg, rw, cw, rs, cs, out):
        assert t.data_ptr() % 16 == 0
    args = (
        _ptr(cutlass.Int32, y),
        _ptr(cutlass.Int32, gg),
        _ptr(cutlass.Int32, rw),
        _ptr(cutlass.Int32, cw),
        _ptr(cutlass.Uint8, rs),
        _ptr(cutlass.Uint8, cs),
        _ptr(cutlass.Int32, out),
        cutlass.torch.current_stream(),
    )
    # The backward's clamp-boundary subgradient follows the reference clamped_swiglu_back, which
    # follows the installed PyTorch (inclusive <= or strict <).
    from megatron.core.fusions.fused_bias_swiglu import _clamp_includes_boundaries

    inclusive = bool(_clamp_includes_boundaries()) if backward else True
    key = (tokens, inter, backward, out_bf16 is not None, quant_only, _MIN_BLOCKS, inclusive)
    fn = _KERNEL_CACHE.get(key)
    if fn is None:
        fn = cute.compile(
            _build(tokens, inter, backward, out_bf16 is not None, quant_only, inclusive), *args
        )
        _KERNEL_CACHE[key] = fn
    fn(*args)
    return out_mx


def launch_swiglu_fwd_mxfp8(y, out_mx, out_bf16=None):
    """out_mx (MXFP8Tensor [T, I], rowwise + columnwise, swizzled scales) = TE MXFP8 quantize of
    clamped_swiglu(y, 10) as the Inductor kernel computes it. y: [T, 2I] bf16 contiguous."""
    return _launch(y, None, out_mx, out_bf16, backward=False)


def launch_swiglu_bwd_mxfp8(g, y, out_mx, out_bf16=None):
    """out_mx (MXFP8Tensor [T, 2I]) = TE MXFP8 quantize of clamped_swiglu_back(g, y, 10)."""
    return _launch(y, g, out_mx, out_bf16, backward=True)


def quantize_like_kernel(x, out_mx):
    """Unit-test hook: quantize bf16 x [T, I] with the kernel's own amax / scale / store code."""
    tokens, inter = x.shape
    y = torch.cat([x, torch.zeros_like(x)], dim=1).contiguous()
    return _launch(y, None, out_mx, None, backward=False, quant_only=True)


# ------------------------------------------------------------------------------------------
# MCore wiring
# ------------------------------------------------------------------------------------------

_CLAMP = 10.0  # the kernels are specialized for the DSv4 clamp value


def mxfp8_linear_quantizer(linear, role: str) -> Optional[object]:
    """An E4M3 MXFP8 quantizer (rowwise + columnwise, GEMM-swizzled scales) for ``linear``'s
    forward input (role "input") or backward grad output (role "grad_output"), when ``linear`` is
    an fp8 te.Linear under an MXFP8 E4M3 recipe with no bias, sequence parallelism, Userbuffers or
    backward override; None otherwise (the default path runs)."""
    try:
        import transformer_engine as te
        import transformer_engine_torch as tex
        from transformer_engine.common.recipe import Format
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    except ImportError:
        return None
    try:
        from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    except ImportError:  # older TE
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
    if not isinstance(linear, te.pytorch.Linear):
        log_once(f"fallback_linear_{role}", f"SE SwiGLU: no MXFP8 {role}: {type(linear).__name__} is not a te.Linear")
        return None
    # The recipe of the enclosing fp8 autocast: fc2 runs after the activation, so its own
    # fp8 state would describe the previous forward.
    recipe = FP8GlobalStateManager.get_fp8_recipe() if FP8GlobalStateManager.is_fp8_enabled() else None
    if (
        recipe is None
        or not recipe.mxfp8()
        or recipe.fp8_format != Format.E4M3
        or getattr(recipe, "backward_override", None) is not None
        or getattr(linear, "fp8_calibration", False)
        or getattr(linear, "use_bias", True)
        or getattr(linear, "sequence_parallel", True)
        or any(
            getattr(linear, name, False)
            for name in ("ub_overlap_ag_fprop", "ub_overlap_rs_fprop", "ub_overlap_ag_dgrad",
                         "ub_overlap_rs_dgrad", "ub_bulk_dgrad", "ub_bulk_wgrad")
        )
    ):
        log_once(f"fallback_recipe_{role}", f"SE SwiGLU: no MXFP8 {role}: recipe/linear not eligible ({recipe})")
        return None
    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    return q


class _SwiGLUMXFP8(torch.autograd.Function):
    """clamped_swiglu(y, 10) returned as an MXFP8Tensor; the backward returns the MXFP8 gradient
    of y when a grad quantizer is given (else the bf16 gradient of the default path)."""

    @staticmethod
    def forward(ctx, y, fwd_quantizer, bwd_quantizer):
        inter = y.shape[-1] // 2
        tokens = y.numel() // y.shape[-1]
        out = fwd_quantizer.make_empty((*y.shape[:-1], inter), dtype=y.dtype, device=y.device)
        launch_swiglu_fwd_mxfp8(y.view(tokens, 2 * inter), out)
        ctx.save_for_backward(y)
        ctx.bwd_quantizer = bwd_quantizer
        log_once("ran_fwd", f"SE SwiGLU MXFP8 forward kernel ran (tokens={tokens}, I={inter})")
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (y,) = ctx.saved_tensors
        tokens = y.numel() // y.shape[-1]
        y2 = y.view(tokens, y.shape[-1])
        g = grad_out.reshape(tokens, y.shape[-1] // 2).contiguous()
        if ctx.bwd_quantizer is not None:
            grad = ctx.bwd_quantizer.make_empty(tuple(y.shape), dtype=y.dtype, device=y.device)
            launch_swiglu_bwd_mxfp8(g, y2, grad)
            log_once("ran_bwd", f"SE SwiGLU MXFP8 backward kernel ran (tokens={tokens})")
            return grad, None, None
        from megatron.core.fusions.fused_bias_swiglu import clamped_swiglu_back

        return clamped_swiglu_back(g, y2, _CLAMP).view(y.shape), None, None


def swiglu_mxfp8(y: torch.Tensor, clamp_value, linear_fc1, linear_fc2):
    """DSV4_MXPROD: the shared-expert clamped SwiGLU emitting fc2's MXFP8 input (and, in the
    backward, fc1's MXFP8 grad output). Returns None when the path does not apply (flag off, no
    grad, unsupported shape / clamp / linear); the caller then runs the default path.
    The forward needs grad enabled: under no_grad TE would only want rowwise data."""
    if not (mxprod_enabled() and torch.is_grad_enabled() and y.requires_grad):
        return None
    if clamp_value is None or float(clamp_value) != _CLAMP or y.dtype != torch.bfloat16:
        log_once("fallback_clamp", f"SE SwiGLU: default path (clamp={clamp_value}, dtype={y.dtype})")
        return None
    if not y.is_contiguous() or not swiglu_mxfp8_supported(y.numel() // y.shape[-1], y.shape[-1] // 2):
        log_once("fallback_shape", f"SE SwiGLU: default path (shape {tuple(y.shape)})")
        return None
    fq = mxfp8_linear_quantizer(linear_fc2, "input")
    if fq is None:
        return None
    bq = mxfp8_linear_quantizer(linear_fc1, "grad_output")
    return _SwiGLUMXFP8.apply(y, fq, bq)
