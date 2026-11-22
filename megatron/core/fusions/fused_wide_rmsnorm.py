# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""G11b: CuTe DSL RMSNorm for the wide (hidden 7168) DSV4 norm sites.

cuDNN 9.26 (the public NGC 26.09 base) runs its ``ln_tma`` RMSNorm forward about
2x slower at width 7168 than cuDNN 9.30 did. TE's cuDNN-norm switch is global, so
this module replaces only the wide ``TENorm`` RMSNorm instances with a subclass of
``te.pytorch.RMSNorm`` whose forward/backward run three CuTe DSL kernels:

* forward: persistent CTAs (2 per SM) walk rows; a cp.async ring keeps `stages` rows
  in flight per CTA; fp32 sum of squares, one CTA barrier per row; rstd saved (fp32)
* backward: persistent CTAs (1 per SM) with an x/dy cp.async ring; rstd recomputed in the
  same block reduction as sum(x*w*dy); dx per row; dgamma partials kept in registers
* finalize: deterministic fixed-order column reduction of the per-CTA dgamma partials

Each thread copies into shared memory exactly the 16-byte chunks it later reads, so the
ring needs neither a barrier for visibility nor for slot reuse. Kernels compile once per
(width, zero_centered, config) on the first eager call, never inside CUDA-graph capture;
until then (or if compilation fails) the module falls back to TE.

Parameters, state-dict keys, hooks and ``sequence_parallel`` handling are the base
class's; only the math path changes. Off by default; switched on with
``DSV4_G11B=1`` (``DSV4_G11b=1`` is accepted too). ``DSV4_G11B_MIN_WIDTH``
(default 4096) sets the smallest hidden size that is routed here.
"""

import logging
import operator
import os
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_VEC = 8  # bf16 elements per 128-bit access


def g11b_enabled() -> bool:
    """True when DSV4_G11B=1 (or DSV4_G11b=1)."""
    return os.getenv("DSV4_G11B", os.getenv("DSV4_G11b", "0")) == "1"


def g11b_min_width() -> int:
    """Smallest RMSNorm width routed to the CuTe kernels."""
    return int(os.getenv("DSV4_G11B_MIN_WIDTH", "4096"))


def g11b_wants(hidden_size) -> bool:
    """Whether a TENorm RMSNorm of this width should use the G11b module."""
    if not g11b_enabled():
        return False
    try:
        n = int(hidden_size)
    except (TypeError, ValueError):
        return False
    # Upper bound keeps two shared-memory row stages per CTA within the SM budget.
    return g11b_min_width() <= n <= 16384 and n % (_VEC * 32) == 0


def _pick_threads(n: int, target_ept: int) -> int:
    """Threads per row so each thread owns about target_ept elements in 8-wide vectors."""
    best = None
    for t in range(32, 1025, 32):
        if n % (t * _VEC):
            continue
        ept = n // t
        if best is None or abs(ept - target_ept) < abs(n // best - target_ept):
            best = t
    if best is None:
        raise ValueError(f"G11b RMSNorm: width {n} has no valid thread count")
    return best


# --------------------------------------------------------------------------------------
# CuTe DSL kernels (imported lazily so that importing this module never needs the DSL)
# --------------------------------------------------------------------------------------
_KERNEL_CACHE: Dict[Tuple, "_CompiledRMSNorm"] = {}


def _build_kernel_classes():
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass import Float32, Int32

    try:
        from cutlass.memory import SmemAllocator
    except ModuleNotFoundError:  # older wheels
        from cutlass.utils import SmemAllocator

    class _RowBase:
        def __init__(self, n: int, threads: int, zero_centered: bool, stages: int, n_tensors: int):
            assert n % (threads * _VEC) == 0 and threads % 32 == 0
            self.n = n
            self.threads = threads
            self.ept = n // threads
            self.nvb = self.ept // _VEC
            self.warps = threads // 32
            self.zero_centered = zero_centered
            self.stages = stages  # rows in flight per CTA (cp.async ring in shared memory)
            self.inv_n = 1.0 / n
            # (thread, value) -> column: 8 contiguous bf16 per access, threads interleaved.
            # Each thread copies into shared memory exactly the elements it later reads,
            # so the ring needs no CTA barrier for data visibility or slot reuse.
            self.tv_shape = ((threads, 1), (_VEC, self.nvb))
            self.tv_stride = ((_VEC, 1), (1, _VEC * threads))
            self.tiler_mn = (1, n)
            self.smem_bytes = n_tensors * stages * n * 2 + 2 * 2 * self.warps * 4 + 512

    class RMSNormFwd(_RowBase):
        """Persistent CTAs walk rows r = bid + i*nct; `stages` rows are kept in flight
        through a cp.async ring; one CTA barrier per row (double-buffered reduction)."""

        def __init__(self, n, threads, zero_centered, stages):
            super().__init__(n, threads, zero_centered, stages, 1)

        @cute.kernel
        def kernel(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mY: cute.Tensor,
            mRstd: cute.Tensor,
            eps: Float32,
            nct: Int32,
            tv_layout: cute.Layout,
            tiler_mn: cute.Shape,
        ):
            tid = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()
            m = mX.shape[0]
            S = self.stages

            smem = SmemAllocator()
            sX = smem.allocate_tensor(
                cutlass.BFloat16, cute.make_ordered_layout((S, self.n), order=(1, 0)), byte_alignment=128
            )
            red = smem.allocate_tensor(
                Float32, cute.make_layout((2, self.warps), stride=(self.warps, 1)), byte_alignment=16
            )
            atom_g2s = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            thr_l = cute.make_tiled_copy(atom_g2s, tv_layout, tiler_mn).get_slice(tid)
            thr = cute.make_tiled_copy(atom, tv_layout, tiler_mn).get_slice(tid)

            mW2 = cute.make_tensor(
                mW.iterator, cute.prepend(mW.layout, cute.make_layout((1,), stride=(0,)))
            )
            tWg = thr.partition_S(cute.local_tile(mW2, tiler_mn, (0, 0)))
            tWr = cute.make_fragment_like(tWg)
            cute.copy(atom, tWg, tWr)
            tXr = cute.make_fragment_like(tWg)
            tYr = cute.make_fragment_like(tWg)

            for s in cutlass.range_constexpr(S - 1):
                r0 = bid + s * nct
                if r0 < m:
                    cute.copy(
                        atom_g2s,
                        thr_l.partition_S(cute.local_tile(mX, tiler_mn, (r0, 0))),
                        thr_l.partition_D(cute.local_tile(sX, tiler_mn, (s, 0))),
                    )
                cute.arch.cp_async_commit_group()

            for r in cutlass.range(bid, m, nct):
                it = (r - bid) // nct
                rn = r + (S - 1) * nct
                if rn < m:
                    cute.copy(
                        atom_g2s,
                        thr_l.partition_S(cute.local_tile(mX, tiler_mn, (rn, 0))),
                        thr_l.partition_D(cute.local_tile(sX, tiler_mn, ((it + S - 1) % S, 0))),
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(S - 1)
                cute.autovec_copy(thr_l.partition_D(cute.local_tile(sX, tiler_mn, (it % S, 0))), tXr)

                x = tXr.load().to(Float32)
                ss = (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0)
                wsum = cute.arch.warp_reduction(ss, operator.add)
                par = it % 2
                if lane == 0:
                    red[par, warp] = wsum
                cute.arch.barrier()
                bval = Float32(0.0)
                if lane < self.warps:
                    bval = red[par, lane]
                tot = cute.arch.warp_reduction(bval, operator.add)
                rstd = cute.math.rsqrt(tot * Float32(self.inv_n) + eps)
                w = tWr.load().to(Float32)
                if cutlass.const_expr(self.zero_centered):
                    w = w + Float32(1.0)
                tYr.store(((x * rstd) * w).to(cutlass.BFloat16))
                cute.copy(atom, tYr, thr.partition_D(cute.local_tile(mY, tiler_mn, (r, 0))))
                if tid == 0:
                    mRstd[r] = rstd

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mY: cute.Tensor,
            mRstd: cute.Tensor,
            eps: Float32,
            nct: Int32,
            stream: cuda.CUstream,
        ):
            tv_layout = cute.make_layout(self.tv_shape, stride=self.tv_stride)
            self.kernel(mX, mW, mY, mRstd, eps, nct, tv_layout, self.tiler_mn).launch(
                grid=(nct, 1, 1), block=(self.threads, 1, 1), smem=self.smem_bytes, stream=stream
            )

    class RMSNormBwd(_RowBase):
        """Persistent CTAs with an x/dy cp.async ring. rstd is recomputed from x in the
        same reduction as sum(x*w*dy) (no dependent scalar load per row); dgamma
        partials stay in registers and are written once per CTA."""

        def __init__(self, n, threads, zero_centered, stages):
            super().__init__(n, threads, zero_centered, stages, 2)

        @cute.kernel
        def kernel(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mDY: cute.Tensor,
            mRstd: cute.Tensor,
            mDX: cute.Tensor,
            mPart: cute.Tensor,
            eps: Float32,
            tv_layout: cute.Layout,
            tiler_mn: cute.Shape,
        ):
            tid = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            nct = mPart.shape[0]
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()
            m = mX.shape[0]
            S = self.stages

            smem = SmemAllocator()
            sX = smem.allocate_tensor(
                cutlass.BFloat16, cute.make_ordered_layout((S, self.n), order=(1, 0)), byte_alignment=128
            )
            sD = smem.allocate_tensor(
                cutlass.BFloat16, cute.make_ordered_layout((S, self.n), order=(1, 0)), byte_alignment=128
            )
            red = smem.allocate_tensor(
                Float32, cute.make_layout((2, 2, self.warps), stride=(2 * self.warps, self.warps, 1)),
                byte_alignment=16,
            )
            atom_g2s = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
            )
            thr_l = cute.make_tiled_copy(atom_g2s, tv_layout, tiler_mn).get_slice(tid)
            thr = cute.make_tiled_copy(atom, tv_layout, tiler_mn).get_slice(tid)

            mW2 = cute.make_tensor(
                mW.iterator, cute.prepend(mW.layout, cute.make_layout((1,), stride=(0,)))
            )
            tWg = thr.partition_S(cute.local_tile(mW2, tiler_mn, (0, 0)))
            tWr = cute.make_fragment_like(tWg)
            cute.copy(atom, tWg, tWr)
            tXr = cute.make_fragment_like(tWg)
            tDr = cute.make_fragment_like(tWg)
            tDXr = cute.make_fragment_like(tWg)
            acc = cute.make_rmem_tensor_like(tDXr, Float32)
            acc.fill(0.0)

            for s in cutlass.range_constexpr(S - 1):
                r0 = bid + s * nct
                if r0 < m:
                    cute.copy(
                        atom_g2s,
                        thr_l.partition_S(cute.local_tile(mX, tiler_mn, (r0, 0))),
                        thr_l.partition_D(cute.local_tile(sX, tiler_mn, (s, 0))),
                    )
                    cute.copy(
                        atom_g2s,
                        thr_l.partition_S(cute.local_tile(mDY, tiler_mn, (r0, 0))),
                        thr_l.partition_D(cute.local_tile(sD, tiler_mn, (s, 0))),
                    )
                cute.arch.cp_async_commit_group()

            for r in cutlass.range(bid, m, nct):
                it = (r - bid) // nct
                rn = r + (S - 1) * nct
                if rn < m:
                    sn = (it + S - 1) % S
                    cute.copy(
                        atom_g2s,
                        thr_l.partition_S(cute.local_tile(mX, tiler_mn, (rn, 0))),
                        thr_l.partition_D(cute.local_tile(sX, tiler_mn, (sn, 0))),
                    )
                    cute.copy(
                        atom_g2s,
                        thr_l.partition_S(cute.local_tile(mDY, tiler_mn, (rn, 0))),
                        thr_l.partition_D(cute.local_tile(sD, tiler_mn, (sn, 0))),
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(S - 1)
                sc = it % S
                cute.autovec_copy(thr_l.partition_D(cute.local_tile(sX, tiler_mn, (sc, 0))), tXr)
                cute.autovec_copy(thr_l.partition_D(cute.local_tile(sD, tiler_mn, (sc, 0))), tDr)

                w = tWr.load().to(Float32)
                if cutlass.const_expr(self.zero_centered):
                    w = w + Float32(1.0)
                x = tXr.load().to(Float32)
                dy = tDr.load().to(Float32)
                wdy = w * dy
                ss = (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0)
                q = (x * wdy).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0)
                ss = cute.arch.warp_reduction(ss, operator.add)
                q = cute.arch.warp_reduction(q, operator.add)
                par = it % 2
                if lane == 0:
                    red[par, 0, warp] = ss
                    red[par, 1, warp] = q
                cute.arch.barrier()
                b0 = Float32(0.0)
                b1 = Float32(0.0)
                if lane < self.warps:
                    b0 = red[par, 0, lane]
                    b1 = red[par, 1, lane]
                ss = cute.arch.warp_reduction(b0, operator.add)
                q = cute.arch.warp_reduction(b1, operator.add)
                rstd = cute.math.rsqrt(ss * Float32(self.inv_n) + eps)
                c = q * rstd * Float32(self.inv_n)  # mean(xhat * w * dy)
                xhat = x * rstd
                dx = (wdy - xhat * c) * rstd
                tDXr.store(dx.to(cutlass.BFloat16))
                cute.copy(atom, tDXr, thr.partition_D(cute.local_tile(mDX, tiler_mn, (r, 0))))
                acc.store(acc.load() + dy * xhat)

            # Per-CTA dgamma partial (fp32), column = 8*tid + v + 8*T*b.
            tPg = thr.partition_D(cute.local_tile(mPart, tiler_mn, (bid, 0)))
            cute.autovec_copy(acc, tPg)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mDY: cute.Tensor,
            mRstd: cute.Tensor,
            mDX: cute.Tensor,
            mPart: cute.Tensor,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            tv_layout = cute.make_layout(self.tv_shape, stride=self.tv_stride)
            p = mPart.shape[0]
            self.kernel(mX, mW, mDY, mRstd, mDX, mPart, eps, tv_layout, self.tiler_mn).launch(
                grid=(p, 1, 1), block=(self.threads, 1, 1), smem=self.smem_bytes, stream=stream
            )

    class DGammaFinalize:
        """dgamma[c] = sum_p part[p, c]; COLS columns x RG row groups per CTA, fixed order,
        four independent accumulators per thread."""

        COLS = 32

        def __init__(self, n: int, rg: int = 32):
            assert n % self.COLS == 0
            self.n = n
            self.RG = rg

        @cute.kernel
        def kernel(self, mPart: cute.Tensor, mDW: cute.Tensor):
            tid = cute.arch.thread_idx()[0]
            bid = cute.arch.block_idx()[0]
            tc = tid % self.COLS
            tr = tid // self.COLS
            col = bid * self.COLS + tc
            p = mPart.shape[0]

            smem = SmemAllocator()
            red = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.RG, self.COLS + 1), stride=(self.COLS + 1, 1)),
                byte_alignment=16,
            )
            s0 = Float32(0.0)
            s1 = Float32(0.0)
            s2 = Float32(0.0)
            s3 = Float32(0.0)
            for r in cutlass.range(tr, p, 4 * self.RG):
                if r < p:
                    s0 = s0 + mPart[r, col]
                if r + self.RG < p:
                    s1 = s1 + mPart[r + self.RG, col]
                if r + 2 * self.RG < p:
                    s2 = s2 + mPart[r + 2 * self.RG, col]
                if r + 3 * self.RG < p:
                    s3 = s3 + mPart[r + 3 * self.RG, col]
            red[tr, tc] = (s0 + s1) + (s2 + s3)
            cute.arch.barrier()
            if tr == 0:
                tot = Float32(0.0)
                for g in cutlass.range_constexpr(self.RG):
                    tot = tot + red[g, tc]
                mDW[col] = tot.to(mDW.element_type)

        @cute.jit
        def __call__(self, mPart: cute.Tensor, mDW: cute.Tensor, stream: cuda.CUstream):
            self.kernel(mPart, mDW).launch(
                grid=(self.n // self.COLS, 1, 1),
                block=(self.COLS * self.RG, 1, 1),
                smem=self.RG * (self.COLS + 1) * 4 + 128,
                stream=stream,
            )

    return RMSNormFwd, RMSNormBwd, DGammaFinalize


class _CompiledRMSNorm:
    """Compiled forward / backward / finalize for one width and configuration."""

    def __init__(
        self,
        n: int,
        zero_centered: bool,
        fwd_threads: int = 128,
        bwd_threads: int = 448,
        fwd_stages: int = 4,
        bwd_stages: int = 3,
        fwd_ctas_per_sm: int = 2,
        bwd_ctas_per_sm: int = 1,
        fin_rg: int = 32,
        use_tvm_ffi: bool = True,
    ):
        import cutlass
        import cutlass.cute as cute
        from cutlass import Float32, Int32
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

        RMSNormFwd, RMSNormBwd, DGammaFinalize = _build_kernel_classes()
        self.n = n
        self.zero_centered = zero_centered
        self.cfg = dict(
            fwd_threads=fwd_threads, bwd_threads=bwd_threads, fwd_stages=fwd_stages,
            bwd_stages=bwd_stages, fwd_ctas_per_sm=fwd_ctas_per_sm,
            bwd_ctas_per_sm=bwd_ctas_per_sm, fin_rg=fin_rg,
        )
        self.fwd_ctas_per_sm = fwd_ctas_per_sm
        self.bwd_ctas_per_sm = bwd_ctas_per_sm
        self.sm_count = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        self._Float32 = Float32
        self._Int32 = Int32

        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        sm = cute.sym_int()
        sp = cute.sym_int()
        fx = make_fake_compact_tensor(bf16, (sm, n), stride_order=(1, 0), assumed_align=16)
        fy = make_fake_compact_tensor(bf16, (sm, n), stride_order=(1, 0), assumed_align=16)
        fdy = make_fake_compact_tensor(bf16, (sm, n), stride_order=(1, 0), assumed_align=16)
        fdx = make_fake_compact_tensor(bf16, (sm, n), stride_order=(1, 0), assumed_align=16)
        fw = make_fake_compact_tensor(bf16, (n,), assumed_align=16)
        fdw = make_fake_compact_tensor(bf16, (n,), assumed_align=16)
        frstd = make_fake_compact_tensor(f32, (sm,), assumed_align=4)
        fpart = make_fake_compact_tensor(f32, (sp, n), stride_order=(1, 0), assumed_align=16)
        fstream = make_fake_stream(use_tvm_ffi_env_stream=False)

        def _compile(*args):
            if use_tvm_ffi:
                return cute.compile(*args, options="--enable-tvm-ffi")
            return cute.compile(*args)

        self._fwd = _compile(
            RMSNormFwd(n, fwd_threads, zero_centered, fwd_stages),
            fx, fw, fy, frstd, Float32(1e-6), Int32(1), fstream,
        )
        self._bwd = _compile(
            RMSNormBwd(n, bwd_threads, zero_centered, bwd_stages),
            fx, fw, fdy, frstd, fdx, fpart, Float32(1e-6), fstream,
        )
        self._fin = _compile(DGammaFinalize(n, fin_rg), fpart, fdw, fstream)

    @staticmethod
    def _stream():
        from cuda.bindings import driver as cuda

        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def num_partials(self, m: int) -> int:
        return max(1, min(m, self.sm_count * self.bwd_ctas_per_sm))

    def forward(self, x2d, w, y2d, rstd, eps: float):
        m = x2d.shape[0]
        nct = max(1, min(m, self.sm_count * self.fwd_ctas_per_sm))
        self._fwd(x2d, w, y2d, rstd, self._Float32(eps), self._Int32(nct), self._stream())

    def backward(self, x2d, w, dy2d, rstd, dx2d, part, eps: float):
        self._bwd(x2d, w, dy2d, rstd, dx2d, part, self._Float32(eps), self._stream())

    def finalize(self, part, dw):
        self._fin(part, dw, self._stream())


def _env_cfg(n: int) -> dict:
    """Kernel configuration; defaults tuned on Rubin (212 SMs) at [4096, 7168] (job 84008).
    Stage counts are capped so the shared-memory ring fits (fwd: 2 CTAs/SM)."""

    def gi(name, default):
        return int(os.getenv(name, str(default)))

    fwd_s = gi("DSV4_G11B_FWD_STAGES", 4)
    bwd_s = gi("DSV4_G11B_BWD_STAGES", 3)
    return dict(
        fwd_threads=gi("DSV4_G11B_FWD_THREADS", 0) or _pick_threads(n, 32),
        bwd_threads=gi("DSV4_G11B_BWD_THREADS", 0) or _pick_threads(n, 32),
        fwd_stages=max(2, min(fwd_s, (100 * 1024) // (n * 2))),
        bwd_stages=max(2, min(bwd_s, (200 * 1024) // (2 * n * 2))),
        fwd_ctas_per_sm=gi("DSV4_G11B_FWD_CTAS_PER_SM", 2),
        bwd_ctas_per_sm=gi("DSV4_G11B_BWD_CTAS_PER_SM", 1),
        fin_rg=gi("DSV4_G11B_FIN_RG", 16),
    )


def get_compiled(n: int, zero_centered: bool, allow_compile: bool = True):
    """Process-wide cache; compile must happen outside CUDA-graph capture."""
    cfg = _env_cfg(n)
    key = (n, bool(zero_centered)) + tuple(sorted(cfg.items()))
    k = _KERNEL_CACHE.get(key)
    if k is None and allow_compile:
        k = _CompiledRMSNorm(n, bool(zero_centered), **cfg)
        _KERNEL_CACHE[key] = k
    return k


class _WideRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, kern):
        n = kern.n
        shape = x.shape
        x2 = x.contiguous().view(-1, n)
        m = x2.shape[0]
        y2 = torch.empty_like(x2)
        rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
        kern.forward(x2, weight, y2, rstd, eps)
        ctx.save_for_backward(x2, weight, rstd)
        ctx.kern = kern
        ctx.eps = eps
        return y2.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, rstd = ctx.saved_tensors
        kern = ctx.kern
        n = kern.n
        dy2 = dy.contiguous().view(-1, n)
        if dy2.dtype != x2.dtype:
            dy2 = dy2.to(x2.dtype)
        m = x2.shape[0]
        dx2 = torch.empty_like(x2)
        part = torch.empty((kern.num_partials(m), n), dtype=torch.float32, device=x2.device)
        kern.backward(x2, weight, dy2, rstd, dx2, part, ctx.eps)
        dw = None
        if ctx.needs_input_grad[1]:
            dw = torch.empty_like(weight)
            kern.finalize(part, dw)
        return dx2.view(dy.shape), dw, None, None


def wide_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, zero_centered: bool = False):
    """Functional entry point (bf16 x and weight, last dim = weight width)."""
    kern = get_compiled(weight.numel(), zero_centered)
    return _WideRMSNormFn.apply(x, weight, eps, kern)


def make_g11b_rmsnorm_class():
    """Returns the te.pytorch.RMSNorm subclass (built lazily; TE import stays optional)."""
    global _G11B_CLASS
    if _G11B_CLASS is not None:
        return _G11B_CLASS
    import transformer_engine as te

    try:
        from transformer_engine.pytorch.tensor import QuantizedTensor
    except ImportError:  # pragma: no cover
        QuantizedTensor = ()

    class G11bWideRMSNorm(te.pytorch.RMSNorm):
        """te.pytorch.RMSNorm with a CuTe DSL forward/backward (DSV4_G11B=1)."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._g11b_kern: Optional[_CompiledRMSNorm] = None
            self._g11b_failed = False

        def _g11b_kernel(self) -> Optional[_CompiledRMSNorm]:
            if self._g11b_kern is not None or self._g11b_failed:
                return self._g11b_kern
            if torch.cuda.is_current_stream_capturing():
                # Never compile inside graph capture; the eager warmup compiles first.
                self._g11b_kern = get_compiled(
                    self.weight.numel(), self.zero_centered_gamma, allow_compile=False
                )
                return self._g11b_kern
            try:
                self._g11b_kern = get_compiled(self.weight.numel(), self.zero_centered_gamma)
            except Exception as e:  # fall back to TE/cuDNN for this module
                self._g11b_failed = True
                logger.warning(f"G11b wide RMSNorm: CuTe compile failed, using TE ({e!r})")
            return self._g11b_kern

        def forward(self, inp, *args, **kwargs):
            w = self.weight
            if (
                not args
                and not kwargs
                and isinstance(inp, torch.Tensor)
                and not isinstance(inp, QuantizedTensor)
                and not isinstance(w, QuantizedTensor)
                and inp.is_cuda
                and inp.dtype == torch.bfloat16
                and w.dtype == torch.bfloat16
                and w.dim() == 1
                and inp.shape[-1] == w.shape[0]
                and inp.numel() > 0
                and not torch.is_autocast_enabled()
            ):
                kern = self._g11b_kernel()
                if kern is not None:
                    return _WideRMSNormFn.apply(inp, w, float(self.eps), kern)
            return super().forward(inp, *args, **kwargs)

    _G11B_CLASS = G11bWideRMSNorm
    return G11bWideRMSNorm


_G11B_CLASS = None
