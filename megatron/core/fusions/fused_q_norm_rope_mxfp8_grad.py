# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DSv4 query path, G4b-1: the fused Q-norm + RoPE backward writes linear_q_up_proj's MXFP8
grad output directly, in one CuTe DSL kernel (opt-in, ``DSV4_G4b1=1``, default off).

Default path: the fused Q-norm + RoPE backward (Triton, ``fused_q_norm_rope``) writes the bf16
gradient of q, and TE quantizes it to E4M3 MXFP8 (rowwise and columnwise data, GEMM-swizzled
E8M0 scales) in ``linear_q_up_proj``'s backward. This kernel does both: it reads the query
gradient, q and the forward's fp32 rstd once, rounds the gradient of q to bf16 in registers and
writes the MXFP8 tensor TE would make from that bf16 tensor, bit for bit (TE's amax, E8M0 code,
reciprocal, fp32 scaling and E4M3 conversion; unit gates M1, M2, M2b). TE's
``grad_output_preprocess`` then takes the tensor as is and skips its quantize.

Work split: a tile is 32 tokens x one head (512 channels). Two persistent CTAs per SM of 8 warps
walk the tiles; thread (warp w, lane = 4 lt + lc) owns channels [64 w + 16 lc, +16) of tokens
[4 lt, +4) of a tile. The next tile's x and g are prefetched into shared memory with cp.async
while the current one is computed from registers. The 32-channel rowwise amax is one shuffle
away (lane ^ 1) and the 32-token columnwise amax three (lane ^ 4, ^ 8, ^ 16), so both stay in
registers; this is what the Triton prototype could not do (cross-warp column reductions made it
instruction-bound, armg qpath README). The RMSNorm dot product of each (token, head) is reduced
over the warp by shuffles and over the 8 warps through shared memory, in a fixed order
(deterministic). rstd of the next tile is loaded one tile ahead. The columnwise amax ends in a
reduce-scatter over the 8 token lanes, so each lane computes the codes of one 2-channel word and
the reciprocals are broadcast back. The RoPE channels are all in warp 7, which runs its own copy of the tile loop
(no divergent branch, no predicated RoPE code in the other warps); it rotates g back with the
Blackwell mixed bf16 x fp32 FMA (FHFMA2) and keeps rstd * g' in shared memory between the
passes.

Arithmetic, as the bf16 kernel's: g' = g with the RoPE pairs rotated back, dot = sum(g' x),
coef = rstd^3 dot / D, dx = rstd g' - x coef in fp32, rounded once to bf16. The summation order
of dot differs from the Triton kernel, so the bf16 gradient is not bitwise equal to it (0.001% of
elements differ by one bf16 ulp; unit gate B1 bounds the error against fp64); the MXFP8 output is
bitwise equal to TE's quantize of this kernel's own bf16 gradient (gate M1).
"""

import os
from typing import Optional

import torch

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch
    import cutlass.utils
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T as _T

    HAVE_CUTE_DSL = True
except ImportError:  # pragma: no cover
    HAVE_CUTE_DSL = False

_MX_BLOCK = 32
_TOKENS_PER_CTA = 32
_TOKENS_PER_THREAD = 4
_CTAS_PER_SM = 2  # persistent CTAs per SM (register cap 128, ~90 KB shared memory each)
# Nominal row extent of the RoPE tables in the compiled layouts. The kernel only indexes the
# tables at the looked-up positions (never takes their size), so the real row count is not part
# of the compile key; a table with more rows than this is rejected (default path).
_TABLE_ROWS = 1 << 24

_LOGGED = set()


def log_once(tag: str, msg: str) -> None:
    """Print ``msg`` once per process for ``tag`` (G4b-1 proof-of-use / fallback lines)."""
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
    print(f"[DSV4_G4b1] rank {rank}: {msg}", flush=True)


def g4b1_enabled() -> bool:
    """Whether DSV4_G4b1=1 turns the MXFP8-emitting Q-path backward on (default off)."""
    return os.getenv("DSV4_G4b1", "0").lower() in ("1", "true", "yes", "on")


def mxfp8_grad_supported(tokens: int, num_heads: int, head_dim: int, emb_dim: int) -> bool:
    """Whether the kernel takes this shape. It is specialized for the DSv4 query: head_dim 512
    (8 warps of 64 channels; the last warp holds the 64 RoPE channels) and tokens a multiple of
    128 (whole 128 x 128 swizzled scale tiles, no padding)."""
    return (
        HAVE_CUTE_DSL
        and head_dim == 512
        and emb_dim == 64
        and tokens % 128 == 0
        and num_heads >= 1
        and num_heads & (num_heads - 1) == 0
        and tokens * num_heads * head_dim < 2**31
    )


def _as_2d(t):
    return t.reshape(-1, t.shape[-1]) if t.dim() != 2 else t


def mxfp8_grad_tables_ok(tokens, num_heads, head_dim, emb_dim, cos, sin) -> bool:
    """mxfp8_grad_supported, plus RoPE tables the kernel reads with 16-byte loads."""
    if not mxfp8_grad_supported(tokens, num_heads, head_dim, emb_dim):
        return False
    if cos.dtype != torch.bfloat16 or sin.dtype != torch.bfloat16:
        return False
    for t in (cos, sin):
        if t.shape[-1] != emb_dim or t.stride(-1) != 1 or t.data_ptr() % 16 != 0:
            return False
        try:
            t2 = _as_2d(t)
        except RuntimeError:
            return False
        if (t2.stride(0) * t2.element_size()) % 16 != 0:
            return False
        if t2.shape[0] > _TABLE_ROWS:
            return False
    return True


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

    # ---- packed fp32 pairs (b64) and the Blackwell mixed bf16x2 x f32x2 FMA (FHFMA2)
    def _pk(a, b):
        """(a, b) fp32 as one f32x2 (b64) operand."""
        return Int64(_asm(_T.i64(), [Float32(a), Float32(b)], "mov.b64 $0, {$1, $2};", "=l,f,f"))

    def _p0(v):
        return Float32(
            _asm(_T.f32(), [Int64(v)], "{\n\t.reg .f32 t;\n\tmov.b64 {$0, t}, $1;\n\t}", "=f,l")
        )

    def _p1(v):
        return Float32(
            _asm(_T.f32(), [Int64(v)], "{\n\t.reg .f32 t;\n\tmov.b64 {t, $0}, $1;\n\t}", "=f,l")
        )

    def _ffh2(a_bf16x2, b, c):
        """fp32 pair a * b + c, a a packed bf16 pair, b and c fp32 pairs; one rounding per lane."""
        return Int64(
            _asm(
                _T.i64(),
                [Int32(a_bf16x2), Int64(b), Int64(c)],
                "fma.rn.f32x2.bf16x2.f32x2.f32x2 $0, $1, $2, $3;",
                "=l,r,l,l",
            )
        )

    def _bf16x2_of(v):
        """Round an fp32 pair to a packed bf16 pair (round to nearest even, as torch / Triton)."""
        return Int32(
            _asm(
                _T.i32(),
                [Int64(v)],
                "{\n\t.reg .f32 a, b;\n\tmov.b64 {a, b}, $1;\n\tcvt.rn.bf16x2.f32 $0, b, a;\n\t}",
                "=r,l",
            )
        )

    # ---- MXFP8 helpers, the instructions TE's MXFP8 quantize uses
    def _xamax(acc, w):
        """Lane-wise max(|acc|, |w|) of packed bf16 pairs (TE's abs_max_2x; the sign is junk)."""
        return Int32(
            _asm(_T.i32(), [Int32(acc), Int32(w)], "max.xorsign.abs.bf16x2 $0, $1, $2;", "=r,r,r")
        )

    def _abs_lo(w):
        """|low bf16 of a pair| as fp32."""
        return Float32(
            _asm(
                _T.f32(),
                [Int32(w)],
                "{\n\t.reg .b32 t;\n\tshl.b32 t, $1, 16;\n\tand.b32 $0, t, 0x7FFFFFFF;\n\t}",
                "=f,r",
            )
        )

    def _abs_hi(w):
        """|high bf16 of a pair| as fp32."""
        return Float32(_asm(_T.f32(), [Int32(w)], "and.b32 $0, $1, 0x7FFF0000;", "=f,r"))

    def _e8m0x2(a_lo, a_hi):
        """E8M0 codes of two block amaxes as TE computes them on Blackwell:
        cvt.rp.satfinite.ue8m0x2 of amax * fp32(1 / 448). Code of a_lo in bits 0-7, a_hi 8-15."""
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
        """fp32 2^(127 - code), TE's exp2f_rcp<float> (code 254, from an inf amax: 2^-127)."""
        return Float32(
            _asm(
                _T.f32(),
                [Int32(code)],
                "{\n\t.reg .b32 t;\n\tsub.s32 t, 254, $1;\n\tshl.b32 t, t, 23;\n\t"
                "max.s32 $0, t, 4194304;\n\t}",
                "=f,r",
            )
        )

    def _q4(w0, s0, w1, s1):
        """Four E4M3 bytes of the bf16 pairs w0 * s0 and w1 * s1 (s0, s1: fp32 pairs), scaled in
        fp32 and converted with cvt.rn.satfinite as TE does."""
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

    def _prmt(a, b, sel):
        return Int32(
            _asm(_T.i32(), [Int32(a), Int32(b)], f"prmt.b32 $0, $1, $2, {sel};", "=r,r,r")
        )

    def _neg_bf16x2(w):
        return Int32(_asm(_T.i32(), [Int32(w)], "xor.b32 $0, $1, 0x80008000;", "=r,r"))

    def _mul2(a, b):
        """fp32 pair a * b."""
        return Int64(_asm(_T.i64(), [Int64(a), Int64(b)], "mul.rn.f32x2 $0, $1, $2;", "=l,l,l"))

    def _bf16x2_lanes(d1, d2, lane_idx):
        """Packed bf16 pair (d1[lane_idx], d2[lane_idx]) of two fp32 pairs (round to nearest)."""
        sel = "a0, b0" if lane_idx == 0 else "a1, b1"
        lo, hi = sel.split(", ")
        return Int32(
            _asm(
                _T.i32(),
                [Int64(d1), Int64(d2)],
                "{\n\t.reg .f32 a0, a1, b0, b1;\n\tmov.b64 {a0, a1}, $1;\n\t"
                f"mov.b64 {{b0, b1}}, $2;\n\tcvt.rn.bf16x2.f32 $0, {hi}, {lo};\n\t}}",
                "=r,l,l",
            )
        )

    def _sel(idx, vals):
        """vals[idx] for a small static list of 32-bit values (a select chain, no local memory)."""
        r = Int32(vals[0])
        for q in range(1, len(vals)):
            r = Int32(
                _asm(
                    _T.i32(),
                    [Int32(idx), Int32(vals[q]), r],
                    "{\n\t.reg .pred p;\n\tsetp.eq.s32 p, $1, " + str(q) + ";\n\t"
                    "selp.b32 $0, $2, $3, p;\n\t}",
                    "=r,r,r,r",
                )
            )
        return r

    def _f2i(v):
        return Int32(_asm(_T.i32(), [Float32(v)], "mov.b32 $0, $1;", "=r,f"))

    def _i2f(v):
        return Float32(_asm(_T.f32(), [Int32(v)], "mov.b32 $0, $1;", "=f,r"))

    def _min_s32(a, b):
        return Int32(_asm(_T.i32(), [Int32(a), Int32(b)], "min.s32 $0, $1, $2;", "=r,r,r"))

    def _lds4w(sT, idx):
        r = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), sT.element_type)
        cute.autovec_copy(sT[idx], r)
        return [r[q] for q in range(4)]

    _KERNEL_CACHE = {}

    def _build(T_, H_, D_, E_, cos_shape, sin_shape, num_ctas, store_dbg, quant_only=False):
        """One persistent kernel: num_ctas CTAs (2 per SM) of D/64 warps loop over the (32-token
        block, head) tiles; each thread keeps 4 tokens x 16 channels of x and g in registers.

        store_dbg (unit tests): also store the bf16 gradient. quant_only (unit tests): x holds a
        bf16 gradient, quantized as the kernel quantizes its own (same amax / scale / store
        code; g, rstd and the tables are not read)."""
        K_ = H_ * D_
        NOPE = D_ - E_
        NW = D_ // 64  # warps per CTA, 64 channels of the head each
        NTH = 32 * NW
        NRW = E_ // 64  # RoPE warps (the last ones)
        TPT = _TOKENS_PER_THREAD
        HALF = E_ // 2
        NUM_TILES = (T_ // _TOKENS_PER_CTA) * H_
        assert H_ & (H_ - 1) == 0, "num_heads must be a power of two"
        H_LOG = H_.bit_length() - 1
        cos_rows, cos_stride = cos_shape
        sin_rows, sin_stride = sin_shape
        ROW_TILES = (K_ // _MX_BLOCK) // 4  # 4-column tiles along the rowwise scale columns
        COL_TILES = (T_ // _MX_BLOCK) // 4  # ... along the columnwise scale columns

        def tile_coords(tile, lt, cb):
            # non-negative: shifts and masks instead of signed division (H_ is checked to be a
            # power of two when the kernel is built)
            tb = tile >> H_LOG
            h = tile & (H_ - 1)
            return h, tb, tb * _TOKENS_PER_CTA + lt * TPT, h * D_ + cb

        def issue_xg(g2s, gX, gG, sX, sG, tile, lt, cb, tidx):
            """cp.async the thread's x and g chunks of tile (clamped to the last tile)."""
            tile_c = _min_s32(tile, NUM_TILES - 1)
            _, _, t0c, col0c = tile_coords(tile_c, lt, cb)
            for i in range(TPT):
                for j in range(2):
                    cute.copy(g2s, gX[(t0c + i, col0c // 8 + j, None)], sX[(i, j, tidx, None)])
                    if not quant_only:
                        cute.copy(g2s, gG[(t0c + i, col0c // 8 + j, None)], sG[(i, j, tidx, None)])

        def issue_trig(t2s, gCos, gSin, sTrig, rPos, buf, p0, rl):
            """cp.async the RoPE thread's cos_l, cos_r, sin_l, sin_r words of its 8 pairs."""
            for i in range(TPT):
                pos = rPos[i]
                cute.copy(t2s, gCos[(pos, p0 // 8, None)], sTrig[(buf, i, 0, rl, None)])
                cute.copy(t2s, gCos[(pos, (HALF + p0) // 8, None)], sTrig[(buf, i, 1, rl, None)])
                cute.copy(t2s, gSin[(pos, p0 // 8, None)], sTrig[(buf, i, 2, rl, None)])
                cute.copy(t2s, gSin[(pos, (HALF + p0) // 8, None)], sTrig[(buf, i, 3, rl, None)])

        def load_pos(gPos, rPos, tile, lt):
            tile_c = _min_s32(tile, NUM_TILES - 1)
            _, _, t0c, _ = tile_coords(tile_c, lt, 0)
            for i in range(TPT):
                rPos[i] = gPos[t0c + i]

        def tile_iter(k, rope, env):
            """All the work of the CTA's k-th tile for one warp (rope: a RoPE warp); static code."""
            (bid, tidx, w, lane, lc, lt, cb, rl, p0, zero64, one64, sX, sG, sTrig, sDot, sGp,
             g2s, t2s, rPos, gX, gG, gRstd, gPos, gCos, gSin, gRow, gCol, gRS, gCS, gOut, rRn) = env
            tile = bid + k * num_ctas
            h, tb, t0, col0 = tile_coords(tile, lt, cb)
            par = k & 1
            # rstd of this tile (loaded during the previous one); load the next tile's
            rR = cute.make_rmem_tensor(cute.make_layout((TPT,), stride=(1,)), Float32)
            if not quant_only:
                for i in range(TPT):
                    rR[i] = rRn[i]
                hn, _, t0n, _ = tile_coords(_min_s32(tile + num_ctas, NUM_TILES - 1), lt, cb)
                for i in range(TPT):
                    rRn[i] = gRstd[(t0n + i, hn)]
            cute.arch.cp_async_wait_group(0)
            # x, g of this tile from shared memory into registers
            rX = cute.make_rmem_tensor(cute.make_layout((TPT, 2, 4), stride=(8, 4, 1)), Int32)
            rG = cute.make_rmem_tensor(cute.make_layout((TPT, 2, 4), stride=(8, 4, 1)), Int32)
            for i in range(TPT):
                for j in range(2):
                    cute.autovec_copy(sX[(i, j, tidx, None)], rX[(i, j, None)])
                    if not quant_only:
                        cute.autovec_copy(sG[(i, j, tidx, None)], rG[(i, j, None)])
            xw = [[rX[(i, m // 4, m % 4)] for m in range(8)] for i in range(TPT)]
            gw = [[rG[(i, m // 4, m % 4)] for m in range(8)] for i in range(TPT)]
            rD = cute.make_rmem_tensor(cute.make_layout((TPT, 8), stride=(8, 1)), Int32)
            if quant_only:
                for i in range(TPT):
                    for m in range(8):
                        rD[(i, m)] = xw[i][m]
                # the registers hold the tile now: prefetch the next one
                issue_xg(g2s, gX, gG, sX, sG, tile + num_ctas, lt, cb, tidx)
                cute.arch.cp_async_commit_group()
            else:
                # ---- pass 1: per-token dot(g', x) over the thread's 16 channels
                rP = []
                if rope:
                    # pairs (2j, 2j+1): g1 = channels 4j, 4j+2 and g2 = 4j+1, 4j+3 (byte
                    # permutes of two g words) against the bf16 table words; gy1 = g1 cos_l +
                    # g2 sin_r, gy2 = g2 cos_r - g1 sin_l in fp32 (FHFMA2); r * g' goes to smem
                    for i in range(TPT):
                        cl = _lds4w(sTrig, (par, i, 0, rl, None))
                        cr = _lds4w(sTrig, (par, i, 1, rl, None))
                        sl = _lds4w(sTrig, (par, i, 2, rl, None))
                        sr = _lds4w(sTrig, (par, i, 3, rl, None))
                        rA = _pk(rR[i], rR[i])
                        acc = zero64
                        for j in range(4):
                            g1 = _ffh2(_prmt(gw[i][2 * j], gw[i][2 * j + 1], "0x5410"), one64, zero64)
                            g2 = _ffh2(_prmt(gw[i][2 * j], gw[i][2 * j + 1], "0x7632"), one64, zero64)
                            gy1 = _ffh2(cl[j], g1, _ffh2(sr[j], g2, zero64))
                            gy2 = _ffh2(cr[j], g2, _ffh2(_neg_bf16x2(sl[j]), g1, zero64))
                            acc = _ffh2(_prmt(xw[i][2 * j], xw[i][2 * j + 1], "0x5410"), gy1, acc)
                            acc = _ffh2(_prmt(xw[i][2 * j], xw[i][2 * j + 1], "0x7632"), gy2, acc)
                            rg1 = _mul2(gy1, rA)
                            rg2 = _mul2(gy2, rA)
                            st4 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
                            st4[0] = _p0(rg1)
                            st4[1] = _p1(rg1)
                            st4[2] = _p0(rg2)
                            st4[3] = _p1(rg2)
                            cute.autovec_copy(st4, sGp[(i, j, rl, None)])
                        rP.append(_p0(acc) + _p1(acc))
                else:
                    for i in range(TPT):
                        acc = zero64
                        for m in range(8):
                            acc = _ffh2(xw[i][m], _ffh2(gw[i][m], one64, zero64), acc)
                        rP.append(_p0(acc) + _p1(acc))
                # the registers hold the tile now: prefetch the next one (and its tables)
                issue_xg(g2s, gX, gG, sX, sG, tile + num_ctas, lt, cb, tidx)
                if rope:
                    issue_trig(t2s, gCos, gSin, sTrig, rPos, 1 - par, p0, rl)
                cute.arch.cp_async_commit_group()
                if rope:
                    load_pos(gPos, rPos, tile + 2 * num_ctas, lt)
                # ... over the warp's 64 channels (lanes ^ 1, ^ 2), then the head
                for i in range(TPT):
                    p = rP[i]
                    p = p + cute.arch.shuffle_sync_bfly(p, offset=1)
                    p = p + cute.arch.shuffle_sync_bfly(p, offset=2)
                    rP[i] = p
                # lane lc writes token slot lc (all 4 lanes hold the same 4 sums)
                sDot[(par, w, lt * TPT + lc)] = _i2f(_sel(lc, [_f2i(v) for v in rP]))
                cute.arch.sync_threads()

                # ---- pass 2: dx = rstd g' - x coef, rounded to bf16. Lane lc sums token slot
                # lc over the warps (fixed order), then the 4 lanes swap.
                dsum = sDot[(par, 0, lt * TPT + lc)]
                for q in range(1, NW):
                    dsum = dsum + sDot[(par, q, lt * TPT + lc)]
                rNC = []
                for i in range(TPT):
                    dot = cute.arch.shuffle_sync(dsum, offset=lane - lc + i)
                    rr0 = rR[i]
                    rNC.append(-(rr0 * rr0 * rr0 * (dot * (1.0 / D_))))
                if rope:
                    for i in range(TPT):
                        ncC = _pk(rNC[i], rNC[i])
                        for j in range(4):
                            rg = _lds4w(sGp, (i, j, rl, None))
                            d1 = _ffh2(_prmt(xw[i][2 * j], xw[i][2 * j + 1], "0x5410"), ncC, _pk(rg[0], rg[1]))
                            d2 = _ffh2(_prmt(xw[i][2 * j], xw[i][2 * j + 1], "0x7632"), ncC, _pk(rg[2], rg[3]))
                            rD[(i, 2 * j)] = _bf16x2_lanes(d1, d2, 0)
                            rD[(i, 2 * j + 1)] = _bf16x2_lanes(d1, d2, 1)
                else:
                    for i in range(TPT):
                        rE = _pk(rR[i], rR[i])
                        ncE = _pk(rNC[i], rNC[i])
                        for m in range(8):
                            rD[(i, m)] = _bf16x2_of(_ffh2(xw[i][m], ncE, _ffh2(gw[i][m], rE, zero64)))

            # ---- rowwise amax (32 channels: this lane and lane ^ 1), codes, reciprocals. TE
            # starts the rowwise amax at 0 (an all-NaN block gets code 0) and the columnwise one
            # at the data (its warp max.abs reduction propagates NaN).
            row_code = []
            row_rcp = []
            for i in range(TPT):
                ra = Int32(0)
                for m in range(8):
                    ra = _xamax(ra, rD[(i, m)])
                ra = _xamax(ra, cute.arch.shuffle_sync_bfly(ra, offset=1))
                amax = cute.arch.fmax(_abs_lo(ra), _abs_hi(ra))
                code = _e8m0x2(amax, amax) & 255
                row_code.append(code)
                row_rcp.append(_rcp(code))
            # ---- columnwise amax over the 32 tokens: a reduce-scatter over the 8 token lanes
            # (lane ^ 16, ^ 8, ^ 4 halve the words each round) leaves lane lt with word lt (2
            # channels); it computes their codes once, and the reciprocals are broadcast back
            cm = []
            for m in range(8):
                c = rD[(0, m)]
                for i in range(1, TPT):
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
            my_codes = _e8m0x2(_abs_lo(cm[0]), _abs_hi(cm[0]))  # word lt: channels 2 lt, 2 lt + 1
            my_rcp = _pk(_rcp(my_codes & 255), _rcp((my_codes >> 8) & 255))
            col_rcp = []
            for m in range(8):
                col_rcp.append(
                    _pk(
                        cute.arch.shuffle_sync(_p0(my_rcp), offset=lc + 4 * m),
                        cute.arch.shuffle_sync(_p1(my_rcp), offset=lc + 4 * m),
                    )
                )

            # ---- quantize and store
            for i in range(TPT):
                t = t0 + i
                rq = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Int32)
                cq = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Int32)
                rr = _pk(row_rcp[i], row_rcp[i])
                for n in range(4):
                    rq[n] = _q4(rD[(i, 2 * n)], rr, rD[(i, 2 * n + 1)], rr)
                    cq[n] = _q4(rD[(i, 2 * n)], col_rcp[2 * n], rD[(i, 2 * n + 1)], col_rcp[2 * n + 1])
                cute.autovec_copy(rq, gRow[(t, col0 // 16, None)])
                cute.autovec_copy(cq, gCol[(t, col0 // 16, None)])
                if store_dbg:
                    for j in range(2):
                        ob = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Int32)
                        for n in range(4):
                            ob[n] = rD[(i, 4 * j + n)]
                        cute.autovec_copy(ob, gOut[(t, col0 // 8 + j, None)])
            # Swizzled scale offsets: token t0 + i, 32-channel block col0 // 32 (rowwise) and
            # channel col0 + c, token block tb (columnwise) differ from these bases by 16 i and
            # 16 c (TE's gemm_swizzled_scale_idx, with t0 % 4 == 0 and col0 % 16 == 0).
            kb = col0 >> 5
            rbase = (
                ((tb >> 2) * ROW_TILES + (kb >> 2)) * 512 + (tb & 3) * 4 + (kb & 3) + lt * TPT * 16
            )
            cbase = (
                ((col0 >> 7) * COL_TILES + (tb >> 2)) * 512
                + (col0 & 31) * 16
                + ((col0 & 127) >> 5) * 4
                + (tb & 3)
            )
            # rowwise: the lane pair (lc even, odd) shares a block; lane lc writes token slots
            # 2 (lc % 2) and 2 (lc % 2) + 1. Columnwise: lane lt writes channels 2 lt, 2 lt + 1.
            half = lc % 2
            gRS[rbase + half * 32] = cutlass.Uint8(_sel(half, [row_code[0], row_code[2]]))
            gRS[rbase + half * 32 + 16] = cutlass.Uint8(_sel(half, [row_code[1], row_code[3]]))
            cw = my_codes
            gCS[cbase + lt * 32] = cutlass.Uint8(cw & 255)
            gCS[cbase + lt * 32 + 16] = cutlass.Uint8((cw >> 8) & 255)

        @cute.kernel
        def q_norm_rope_bwd_mxfp8_kernel(
            gX: cute.Tensor,
            gG: cute.Tensor,
            gRstd: cute.Tensor,
            gPos: cute.Tensor,
            gCos: cute.Tensor,
            gSin: cute.Tensor,
            gRow: cute.Tensor,
            gCol: cute.Tensor,
            gRS: cute.Tensor,
            gCS: cute.Tensor,
            gOut: cute.Tensor,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            w = tidx >> 5
            lane = tidx & 31
            lc = lane & 3  # 16-channel slice of the warp's 64 channels
            lt = lane >> 2  # 4-token slice of the tile's 32 tokens
            cb = w * 64 + lc * 16  # first channel within the head
            is_rope = w * 64 >= NOPE  # warp-uniform
            rl = (w - (NW - NRW)) * 32 + lane  # RoPE thread index (RoPE warps only)
            p0 = (cb - NOPE) // 2  # first of the thread's 8 RoPE pairs (RoPE warps only)
            zero64 = _pk(Float32(0.0), Float32(0.0))
            one64 = _pk(Float32(1.0), Float32(1.0))

            # ---- shared memory: the next tile's x and g (cp.async; each thread copies, and
            # later reads, only its own 16-byte chunks, [token slot, chunk, thread, 4 words],
            # so a quarter-warp touches 128 contiguous bytes); the RoPE threads' table words
            # (double-buffered by tile parity) and r * g' between the passes; the per-(warp,
            # token) dot partials, double-buffered by tile parity.
            smem = cutlass.utils.SmemAllocator()
            xg_layout = cute.make_layout((TPT, 2, NTH, 4), stride=(2 * NTH * 4, NTH * 4, 4, 1))
            sX = smem.allocate_tensor(Int32, xg_layout, byte_alignment=16)
            sG = smem.allocate_tensor(Int32, xg_layout, byte_alignment=16)
            sTrig = smem.allocate_tensor(
                Int32,
                cute.make_layout(
                    (2, TPT, 4, 32 * NRW, 4),
                    stride=(TPT * 4 * 32 * NRW * 4, 4 * 32 * NRW * 4, 32 * NRW * 4, 4, 1),
                ),
                byte_alignment=16,
            )
            sGp = smem.allocate_tensor(
                Float32,
                cute.make_layout((TPT, 4, 32 * NRW, 4), stride=(4 * 32 * NRW * 4, 32 * NRW * 4, 4, 1)),
                byte_alignment=16,
            )
            sDot = smem.allocate_tensor(
                Float32,
                cute.make_layout((2, NW, _TOKENS_PER_CTA), stride=(NW * _TOKENS_PER_CTA, _TOKENS_PER_CTA, 1)),
                byte_alignment=16,
            )
            g2s = cute.make_copy_atom(
                # .ca: the second 16-byte chunk of a lane's 32 bytes hits the line the first
                # brought into L1 (measured 229 -> 189 us against .cg at the proxy shape)
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.ALWAYS),
                Int32,
                num_bits_per_copy=128,
            )
            t2s = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), Int32, num_bits_per_copy=128)
            rPos = cute.make_rmem_tensor(cute.make_layout((TPT,), stride=(1,)), Int32)
            rRn = cute.make_rmem_tensor(cute.make_layout((TPT,), stride=(1,)), Float32)
            if cutlass.const_expr(not quant_only):
                h0, _, t00, _ = tile_coords(_min_s32(bid, NUM_TILES - 1), lt, cb)
                for i in range(TPT):
                    rRn[i] = gRstd[(t00 + i, h0)]
            n_my = (NUM_TILES - bid + num_ctas - 1) // num_ctas
            env = (bid, tidx, w, lane, lc, lt, cb, rl, p0, zero64, one64, sX, sG, sTrig, sDot, sGp,
                   g2s, t2s, rPos, gX, gG, gRstd, gPos, gCos, gSin, gRow, gCol, gRS, gCS, gOut, rRn)

            # ---- prologue: the first tile (and its tables), the second tile's positions
            issue_xg(g2s, gX, gG, sX, sG, bid, lt, cb, tidx)
            if cutlass.const_expr(not quant_only):
                if is_rope:
                    load_pos(gPos, rPos, bid, lt)
                    issue_trig(t2s, gCos, gSin, sTrig, rPos, 0, p0, rl)
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(not quant_only):
                if is_rope:
                    load_pos(gPos, rPos, bid + num_ctas, lt)

            # ---- the tile loop, specialized per warp role (no branch inside the loop)
            if cutlass.const_expr(quant_only):
                for k in cutlass.range(0, n_my, 1):
                    tile_iter(k, False, env)
            else:
                if is_rope:
                    for k in cutlass.range(0, n_my, 1):
                        tile_iter(k, True, env)
                else:
                    for k in cutlass.range(0, n_my, 1):
                        tile_iter(k, False, env)
            cute.arch.cp_async_wait_group(0)

        @cute.jit
        def host(
            pX: cute.Pointer,
            pG: cute.Pointer,
            pRstd: cute.Pointer,
            pPos: cute.Pointer,
            pCos: cute.Pointer,
            pSin: cute.Pointer,
            pRow: cute.Pointer,
            pCol: cute.Pointer,
            pRS: cute.Pointer,
            pCS: cute.Pointer,
            pOut: cute.Pointer,
            stream: cuda.CUstream,
        ):
            gX = cute.make_tensor(pX, cute.make_layout((T_, K_ // 8, 4), stride=(K_ // 2, 4, 1)))
            gG = cute.make_tensor(pG, cute.make_layout((T_, K_ // 8, 4), stride=(K_ // 2, 4, 1)))
            gOut = cute.make_tensor(pOut, cute.make_layout((T_, K_ // 8, 4), stride=(K_ // 2, 4, 1)))
            gRow = cute.make_tensor(pRow, cute.make_layout((T_, K_ // 16, 4), stride=(K_ // 4, 4, 1)))
            gCol = cute.make_tensor(pCol, cute.make_layout((T_, K_ // 16, 4), stride=(K_ // 4, 4, 1)))
            gRstd = cute.make_tensor(pRstd, cute.make_layout((T_, H_), stride=(H_, 1)))
            gPos = cute.make_tensor(pPos, cute.make_layout((T_,), stride=(1,)))
            gCos = cute.make_tensor(
                pCos, cute.make_layout((cos_rows, E_ // 8, 4), stride=(cos_stride // 2, 4, 1))
            )
            gSin = cute.make_tensor(
                pSin, cute.make_layout((sin_rows, E_ // 8, 4), stride=(sin_stride // 2, 4, 1))
            )
            gRS = cute.make_tensor(pRS, cute.make_layout((T_ * K_ // _MX_BLOCK,), stride=(1,)))
            gCS = cute.make_tensor(pCS, cute.make_layout((T_ * K_ // _MX_BLOCK,), stride=(1,)))
            q_norm_rope_bwd_mxfp8_kernel(
                gX, gG, gRstd, gPos, gCos, gSin, gRow, gCol, gRS, gCS, gOut
            ).launch(
                grid=[num_ctas, 1, 1],
                block=[NTH, 1, 1],
                stream=stream,
                min_blocks_per_mp=_CTAS_PER_SM,
            )

        return host

    def _ptr(dtype, t, align=16):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


_NUM_SMS = {}


def _num_ctas(device):
    """_CTAS_PER_SM persistent CTAs per SM."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS:
        _NUM_SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _CTAS_PER_SM * _NUM_SMS[idx]


def launch_q_norm_rope_bwd_mxfp8(
    x, g, rstd, cos, sin, pos, emb_dim, grad, out_bf16=None, _quant_only=False
):
    """Write the gradient of q as the MXFP8Tensor ``grad`` (rowwise + columnwise E4M3 data,
    GEMM-swizzled scales). ``out_bf16`` (unit tests): also store the bf16 gradient (a separately
    compiled kernel).

    x, g: [tokens, heads, head_dim] bf16 contiguous; rstd: [tokens, heads] fp32 (the forward's);
    cos/sin: [rows, 1, 1, emb_dim] (or [rows, emb_dim]) bf16 tables with 16-byte aligned rows;
    pos: int32 [tokens] positions of the rows.
    """
    tokens, heads, head_dim = x.shape
    assert x.is_contiguous() and g.is_contiguous() and rstd.is_contiguous() and pos.is_contiguous()
    assert x.dtype == torch.bfloat16 and g.dtype == torch.bfloat16 and rstd.dtype == torch.float32
    assert mxfp8_grad_tables_ok(tokens, heads, head_dim, emb_dim, cos, sin)
    cos2 = _as_2d(cos)
    sin2 = _as_2d(sin)
    key = (
        tokens,
        heads,
        head_dim,
        emb_dim,
        # The table row count is not in the key (see _TABLE_ROWS); only the row stride is.
        (_TABLE_ROWS, cos2.stride(0)),
        (_TABLE_ROWS, sin2.stride(0)),
        _num_ctas(x.device),
        out_bf16 is not None,
        _quant_only,
    )
    rw, rs = grad._rowwise_data, grad._rowwise_scale_inv
    cw, cs = grad._columnwise_data, grad._columnwise_scale_inv
    k = heads * head_dim
    assert rw.numel() == tokens * k and cw.numel() == tokens * k
    assert rs.numel() == tokens * k // _MX_BLOCK and cs.numel() == tokens * k // _MX_BLOCK
    for t in (x, g, rw, cw, rs, cs) + ((out_bf16,) if out_bf16 is not None else ()):
        assert t.data_ptr() % 16 == 0
    out = out_bf16 if out_bf16 is not None else x
    args = (
        _ptr(cutlass.Int32, x),
        _ptr(cutlass.Int32, g),
        _ptr(cutlass.Float32, rstd),
        _ptr(cutlass.Int32, pos, 4),
        _ptr(cutlass.Int32, cos2),
        _ptr(cutlass.Int32, sin2),
        _ptr(cutlass.Int32, rw),
        _ptr(cutlass.Int32, cw),
        _ptr(cutlass.Uint8, rs),
        _ptr(cutlass.Uint8, cs),
        _ptr(cutlass.Int32, out),
        cutlass.torch.current_stream(),
    )
    fn = _KERNEL_CACHE.get(key)
    if fn is None:
        host = _build(tokens, heads, head_dim, emb_dim, key[4], key[5], key[6], key[7], key[8])
        fn = cute.compile(host, *args)
        _KERNEL_CACHE[key] = fn
    fn(*args)
    return grad


def quantize_like_kernel(dx, num_heads, grad):
    """Unit-test hook: quantize a bf16 [tokens, num_heads * head_dim] gradient into the
    MXFP8Tensor ``grad`` with this kernel's own amax / scale / conversion / store code."""
    tokens, k = dx.shape
    head_dim = k // num_heads
    x = dx.view(tokens, num_heads, head_dim)
    rstd = torch.ones(tokens, num_heads, dtype=torch.float32, device=dx.device)
    tab = torch.zeros(16, 64, dtype=torch.bfloat16, device=dx.device)
    pos = torch.zeros(tokens, dtype=torch.int32, device=dx.device)
    return launch_q_norm_rope_bwd_mxfp8(x, x, rstd, tab, tab, pos, 64, grad, _quant_only=True)
