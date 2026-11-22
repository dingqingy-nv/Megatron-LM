# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DSv4 query path: the per-head Q RMSNorm and the q RoPE as one Triton kernel.

Unfused, the THD CP query path runs the torch.compile RMSNorm of q ([tokens, heads, 512]: one
read and one write of q), then the in-place MLA RoPE kernel on the trailing
``qk_pos_emb_head_dim`` channels. Its backward runs the RoPE backward in place and then the
Inductor RMSNorm backward.

Here the forward reads q once and writes the normalized, rotated query once, and the backward
reads the query gradient and q once and writes the gradient of q once. The arithmetic is fp32
and rounded once; the unfused path rounds the normalized q to bf16 before rotating it (and its
grad-enabled Inductor graph also rounds the rsqrt to bf16). The rotation pairs channels as
``fused_mla_rope_inplace(remove_interleaving=True)`` does, and rows map to positions as its
contiguous THD (CP) form does. The row positions are looked up once per forward call, by a
small kernel, and kept for the backward; so is the fp32 rstd of each (token, head) when q needs
a gradient (2 MB per call at [4096, 128, 512], held until the backward).

G4b-1 (opt-in, ``DSV4_G4b1=1``): when ``linear_q_up_proj``'s backward quantizes its grad output
to E4M3 MXFP8 (:func:`mxfp8_grad_output_quantizer`), the backward instead runs the CuTe DSL kernel
in ``fused_q_norm_rope_mxfp8_grad`` and returns the gradient of q as that ``MXFP8Tensor``, so TE
skips its own quantize of it.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

# Launch configs, pinned on Rubin (sm_107) at the DSv4 Pro shape [4096 tokens, 128 heads, 512];
# see the arm G qpath unit timings. Forward: (BLOCK_H, num_warps). Backward: (BLOCK_H, GROUPS,
# num_warps), GROUPS head groups of BLOCK_H per program.
_FWD_CONFIG = (4, 2)
_BWD_CONFIG = (2, 4, 1)


if _TRITON_AVAILABLE:

    @triton.jit
    def _rope_pairs(x1, x2, cos_l, sin_l, cos_r, sin_r, TRANSPOSE: tl.constexpr):
        """Rotate the channel pairs (t[..., 0::2], t[..., 1::2]) as the MLA RoPE kernels do.

        TRANSPOSE applies the transposed rotation, which is the backward of the forward one.
        """
        if TRANSPOSE:
            return x1 * cos_l + x2 * sin_r, x2 * cos_r - x1 * sin_l
        return x1 * cos_l - x2 * sin_l, x1 * sin_r + x2 * cos_r

    @triton.jit
    def _thd_positions_kernel(
        cu_seqlens, POS, num_rows, seq_num, search_steps, global_start, BLOCK: tl.constexpr
    ):
        """POS[r] = position of contiguous THD row r within its packed sequence.

        Vector form of ``_get_contiguous_thd_token_idx``: a binary search for the first sequence
        whose end is past the row, run for ``search_steps`` = ceil(log2(seq_num + 1)) steps.
        Rows outside every sequence (CUDA-graph padding) map to 0.
        """
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        global_row = rows.to(tl.int64) + global_start
        low = tl.zeros([BLOCK], dtype=tl.int32)
        high = low + seq_num
        for _ in range(search_steps):
            active = low < high
            mid = (low + high) >> 1
            end = tl.load(cu_seqlens + mid + 1, mask=active, other=0).to(tl.int64)
            go_left = global_row < end
            high = tl.where(active & go_left, mid, high)
            low = tl.where(active & ~go_left, mid + 1, low)
        in_sequence = low < seq_num
        seq_start = tl.load(cu_seqlens + low, mask=in_sequence, other=0).to(tl.int64)
        in_sequence = in_sequence & (global_row >= seq_start)
        pos = tl.where(in_sequence, global_row - seq_start, 0)
        tl.store(POS + rows, pos.to(tl.int32), mask=rows < num_rows)

    @triton.jit
    def _q_norm_rope_fwd_kernel(
        X,
        OUT,
        RSTD,
        COS,
        SIN,
        POS,
        num_heads,
        stride_cos,
        stride_sin,
        eps,
        HEAD_DIM: tl.constexpr,
        EMB_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        STORE_RSTD: tl.constexpr,
    ):
        """OUT = rope(X * rstd), rstd = rsqrt(mean(X^2) + eps), rotating the trailing EMB_DIM
        channels of each head. X, OUT: [tokens, num_heads, HEAD_DIM], contiguous; one program
        per token and BLOCK_H heads. With STORE_RSTD, rstd is also written to RSTD [tokens,
        num_heads] fp32 for the backward.
        """
        NOPE_DIM: tl.constexpr = HEAD_DIM - EMB_DIM
        token = tl.program_id(0)
        heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        head_mask = heads[:, None] < num_heads
        row = token * (num_heads * HEAD_DIM) + heads[:, None] * HEAD_DIM
        cols = tl.arange(0, HEAD_DIM)[None, :]
        rope_cols = NOPE_DIM + tl.arange(0, EMB_DIM)[None, :]

        # The RoPE channels are loaded a second time on their own (an L1 hit) so they can be
        # rotated as pairs without splitting the whole head.
        x = tl.load(X + row + cols, mask=head_mask, other=0.0).to(tl.float32)
        x_rope = tl.load(X + row + rope_cols, mask=head_mask, other=0.0).to(tl.float32)
        pos = tl.load(POS + token)
        half = tl.arange(0, EMB_DIM // 2)[None, :]
        cos_l = tl.load(COS + pos * stride_cos + half).to(tl.float32)
        sin_l = tl.load(SIN + pos * stride_sin + half).to(tl.float32)
        cos_r = tl.load(COS + pos * stride_cos + EMB_DIM // 2 + half).to(tl.float32)
        sin_r = tl.load(SIN + pos * stride_sin + EMB_DIM // 2 + half).to(tl.float32)

        rstd = tl.math.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)
        if STORE_RSTD:
            tl.store(RSTD + token * num_heads + heads, rstd, mask=heads < num_heads)
        rstd = rstd[:, None]
        x1, x2 = tl.split(tl.reshape(x_rope * rstd, (BLOCK_H, EMB_DIM // 2, 2)))
        o1, o2 = _rope_pairs(x1, x2, cos_l, sin_l, cos_r, sin_r, False)
        tl.store(
            OUT + row + cols,
            (x * rstd).to(OUT.dtype.element_ty),
            mask=head_mask & (cols < NOPE_DIM),
        )
        tl.store(
            OUT + row + rope_cols, tl.interleave(o1, o2).to(OUT.dtype.element_ty), mask=head_mask
        )

    @triton.jit
    def _q_norm_rope_bwd_kernel(
        X,
        G,
        OUT,
        RSTD,
        COS,
        SIN,
        POS,
        num_heads,
        stride_cos,
        stride_sin,
        HEAD_DIM: tl.constexpr,
        EMB_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        GROUPS: tl.constexpr,
    ):
        """OUT = the gradient of X for the gradient G of the forward kernel's output, with the
        rstd [tokens, num_heads] the forward kernel stored.

        One program per token and GROUPS groups of BLOCK_H heads (BLOCK_H * GROUPS divides
        num_heads); fewer, larger programs than one per head group. The rope pairs are loaded
        and stored as their even and odd channels (L1 hits after the head's contiguous load).
        """
        NOPE_DIM: tl.constexpr = HEAD_DIM - EMB_DIM
        token = tl.program_id(0)
        head0 = tl.program_id(1) * (BLOCK_H * GROUPS)
        cols = tl.arange(0, HEAD_DIM)[None, :]
        even = NOPE_DIM + 2 * tl.arange(0, EMB_DIM // 2)[None, :]
        pos = tl.load(POS + token)
        half = tl.arange(0, EMB_DIM // 2)[None, :]
        cos_l = tl.load(COS + pos * stride_cos + half).to(tl.float32)
        sin_l = tl.load(SIN + pos * stride_sin + half).to(tl.float32)
        cos_r = tl.load(COS + pos * stride_cos + EMB_DIM // 2 + half).to(tl.float32)
        sin_r = tl.load(SIN + pos * stride_sin + EMB_DIM // 2 + half).to(tl.float32)
        for j in tl.static_range(GROUPS):
            heads = head0 + j * BLOCK_H + tl.arange(0, BLOCK_H)
            row = token * (num_heads * HEAD_DIM) + heads[:, None] * HEAD_DIM
            x = tl.load(X + row + cols, eviction_policy='evict_first').to(tl.float32)
            g = tl.load(G + row + cols, eviction_policy='evict_first').to(tl.float32)
            x1 = tl.load(X + row + even).to(tl.float32)
            x2 = tl.load(X + row + even + 1).to(tl.float32)
            g1 = tl.load(G + row + even).to(tl.float32)
            g2 = tl.load(G + row + even + 1).to(tl.float32)
            rstd = tl.load(RSTD + token * num_heads + heads)[:, None]
            gy1, gy2 = _rope_pairs(g1, g2, cos_l, sin_l, cos_r, sin_r, True)
            # The rope channels' g * x terms are swapped for gy * x.
            dot = tl.sum(g * x, axis=1) + tl.sum((gy1 - g1) * x1 + (gy2 - g2) * x2, axis=1)
            coef = rstd * rstd * rstd * (dot[:, None] / HEAD_DIM)
            dx = rstd * g - x * coef
            tl.store(OUT + row + cols, dx.to(OUT.dtype.element_ty), mask=cols < NOPE_DIM)
            tl.store(OUT + row + even, (rstd * gy1 - x1 * coef).to(OUT.dtype.element_ty))
            tl.store(OUT + row + even + 1, (rstd * gy2 - x2 * coef).to(OUT.dtype.element_ty))


def fused_q_norm_rope_disabled() -> bool:
    """Whether DSV4_DISABLE_FUSED_Q_NORM_ROPE=1 turns the fusion off (the unfused path runs)."""
    return os.getenv("DSV4_DISABLE_FUSED_Q_NORM_ROPE", "0").lower() in ("1", "true", "yes", "on")


def fused_q_norm_rope_supported(head_dim: int, emb_dim: int) -> bool:
    """Whether the fused kernels take ``head_dim`` heads with ``emb_dim`` trailing RoPE channels."""

    def pow2(n):
        return n > 0 and n & (n - 1) == 0

    return _TRITON_AVAILABLE and pow2(head_dim) and pow2(emb_dim) and head_dim > emb_dim


def _thd_positions(cu_seqlens: Tensor, num_rows: int, global_start: int) -> Tensor:
    """Positions within their packed sequences of the contiguous THD rows from global_start."""
    pos = torch.empty(num_rows, dtype=torch.int32, device=cu_seqlens.device)
    seq_num = cu_seqlens.numel() - 1
    block = 1024
    _thd_positions_kernel[(triton.cdiv(num_rows, block),)](
        cu_seqlens, pos, num_rows, seq_num, seq_num.bit_length(), global_start, BLOCK=block
    )
    return pos


def _launch_fwd(x, out, cos, sin, pos, emb_dim, eps, block_h, num_warps, rstd=None):
    tokens, num_heads, head_dim = x.shape
    block_h = min(block_h, triton.next_power_of_2(num_heads))
    _q_norm_rope_fwd_kernel[(tokens, triton.cdiv(num_heads, block_h))](
        x,
        out,
        out if rstd is None else rstd,
        cos,
        sin,
        pos,
        num_heads,
        cos.stride(0),
        sin.stride(0),
        eps,
        HEAD_DIM=head_dim,
        EMB_DIM=emb_dim,
        BLOCK_H=block_h,
        STORE_RSTD=rstd is not None,
        num_warps=num_warps,
    )
    return out


def _launch_bwd(x, g, out, rstd, cos, sin, pos, emb_dim, block_h, groups, num_warps):
    tokens, num_heads, head_dim = x.shape
    # The backward kernel has no head mask: shrink the head tile until it divides num_heads.
    while num_heads % (block_h * groups) != 0:
        if groups > 1:
            groups //= 2
        else:
            block_h //= 2
    _q_norm_rope_bwd_kernel[(tokens, num_heads // (block_h * groups))](
        x,
        g,
        out,
        rstd,
        cos,
        sin,
        pos,
        num_heads,
        cos.stride(0),
        sin.stride(0),
        HEAD_DIM=head_dim,
        EMB_DIM=emb_dim,
        BLOCK_H=block_h,
        GROUPS=groups,
        num_warps=num_warps,
    )
    return out


class _FusedQNormRoPE(torch.autograd.Function):
    """``rope(rmsnorm(q))`` per head, with the backward described in the module docstring."""

    @staticmethod
    def forward(
        ctx,
        q,
        num_heads,
        cos,
        sin,
        emb_dim,
        eps,
        cu_seqlens,
        global_start,
        grad_output_quantizer,
        positions=None,
    ):
        tokens = q.shape[0]
        x = q.view(tokens, num_heads, q.shape[-1] // num_heads)
        if positions is None:
            pos = _thd_positions(cu_seqlens, tokens, global_start)
        else:
            # DSV4_ZZ head/tail CP: explicit per-row positions (same values the contiguous
            # kernel computes for each segment's virtual global start).
            assert positions.shape == (tokens,)
            pos = positions.to(torch.int32).contiguous()
        # No rstd under no_grad (the mla_up_proj checkpoint's first forward); its recompute keeps
        # it for the backward.
        rstd = None
        if q.requires_grad:
            rstd = torch.empty(tokens, num_heads, dtype=torch.float32, device=q.device)
        out = _launch_fwd(x, torch.empty_like(x), cos, sin, pos, emb_dim, eps, *_FWD_CONFIG, rstd)
        ctx.save_for_backward(q, rstd, cos, sin, pos)
        ctx.num_heads = num_heads
        ctx.emb_dim = emb_dim
        ctx.grad_output_quantizer = grad_output_quantizer if rstd is not None else None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, rstd, cos, sin, pos = ctx.saved_tensors
        x = q.view(q.shape[0], ctx.num_heads, q.shape[-1] // ctx.num_heads)
        quantizer = ctx.grad_output_quantizer
        if quantizer is not None:
            from megatron.core.fusions.fused_q_norm_rope_mxfp8_grad import (
                launch_q_norm_rope_bwd_mxfp8,
                log_once,
            )

            grad_q = quantizer.make_empty(q.shape, dtype=q.dtype, device=q.device)
            launch_q_norm_rope_bwd_mxfp8(
                x, grad_out.contiguous(), rstd, cos, sin, pos, ctx.emb_dim, grad_q
            )
            log_once(
                "ran",
                f"MXFP8-grad Q-norm+RoPE backward kernel ran (tokens={x.shape[0]}, "
                f"heads={x.shape[1]}, head_dim={x.shape[2]}, emb_dim={ctx.emb_dim})",
            )
            return grad_q, None, None, None, None, None, None, None, None, None
        grad_q = torch.empty_like(q)
        _launch_bwd(
            x,
            grad_out.contiguous(),
            grad_q.view_as(x),
            rstd,
            cos,
            sin,
            pos,
            ctx.emb_dim,
            *_BWD_CONFIG,
        )
        return grad_q, None, None, None, None, None, None, None, None, None


def fused_q_norm_rope(
    q: Tensor,
    num_heads: int,
    cos: Tensor,
    sin: Tensor,
    emb_dim: int,
    eps: float,
    cu_seqlens: Tensor,
    global_start: int,
    grad_output_quantizer=None,
    positions: Optional[Tensor] = None,
) -> Tensor:
    """Per-head RMSNorm (no weight) then MLA RoPE of the trailing ``emb_dim`` channels.

    Equivalent to ``q.view(tokens, num_heads, -1)``, the torch.compile ``_q_rms_norm`` and
    ``apply_thd_cp_local_rope_fused(..., nope_dim=head_dim - emb_dim, pos_dim=emb_dim,
    cu_seqlens_padded=cu_seqlens, global_start=global_start)``, in one kernel per direction.

    Args:
        q: [tokens, num_heads * head_dim], contiguous (the q up-projection output).
        cos/sin: [max_seq_len, 1, 1, emb_dim] RoPE tables.
        cu_seqlens: [seq_num + 1] packed (padded) sequence boundaries.
        global_start: global packed row of q's first row (this CP rank's offset).
        grad_output_quantizer: from :func:`mxfp8_grad_output_quantizer` (G4b-1, opt-in); the
            gradient of q is then returned as an MXFP8Tensor made with it.
        positions: optional ``[tokens]`` int positions within their packed sequences (DSV4_ZZ
            head/tail CP). When given, ``global_start`` is ignored.

    Returns:
        [tokens, num_heads, head_dim] query.
    """
    assert q.ndim == 2 and q.is_contiguous() and q.shape[-1] % num_heads == 0
    assert q.numel() < 2**31, "the kernels use 32-bit offsets"
    head_dim = q.shape[-1] // num_heads
    assert fused_q_norm_rope_supported(head_dim, emb_dim)
    assert cos.stride(-1) == 1 and sin.stride(-1) == 1
    if grad_output_quantizer is not None:
        from megatron.core.fusions.fused_q_norm_rope_mxfp8_grad import (
            log_once,
            mxfp8_grad_tables_ok,
        )

        if not mxfp8_grad_tables_ok(q.shape[0], num_heads, head_dim, emb_dim, cos, sin):
            log_once(
                "fallback_tables",
                f"fallback to bf16 backward + TE quantize: unsupported q/table shape "
                f"(tokens={q.shape[0]}, heads={num_heads}, head_dim={head_dim}, "
                f"cos={tuple(cos.shape)} {cos.dtype})",
            )
            grad_output_quantizer = None
    return _FusedQNormRoPE.apply(
        q,
        num_heads,
        cos,
        sin,
        emb_dim,
        eps,
        cu_seqlens,
        global_start,
        grad_output_quantizer,
        positions,
    )


def mxfp8_grad_output_quantizer(linear, num_heads: int, emb_dim: int) -> Optional[object]:
    """G4b-1: a quantizer for ``linear``'s grad output when DSV4_G4b1=1 and its backward
    quantizes that grad to E4M3 MXFP8; None otherwise (the bf16 backward and TE's quantize run).

    That is a te.Linear without bias, sequence parallelism or Userbuffers whose last forward ran
    under an MXFP8 recipe with E4M3 gradients and no backward override; its dgrad and wgrad GEMMs
    then take rowwise and columnwise data with GEMM-swizzled scales, which is what the quantizer
    makes (TE's own grad-output quantizer settings, except that it makes an ``MXFP8Tensor``
    rather than the storage class, so autograd can carry it to ``linear``'s backward). Call it
    after ``linear``'s forward, with grad enabled, and pass the result to fused_q_norm_rope.
    """
    from megatron.core.fusions import fused_q_norm_rope_mxfp8_grad as mx

    if not (mx.g4b1_enabled() and torch.is_grad_enabled()):
        return None
    try:
        import transformer_engine as te
        import transformer_engine_torch as tex
        from transformer_engine.common.recipe import Format
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    except ImportError:
        return None
    if not isinstance(linear, te.pytorch.Linear) or not getattr(linear, "fp8", False):
        mx.log_once("fallback_linear", f"no MXFP8 grad: {type(linear).__name__} is not an fp8 te.Linear")
        return None
    recipe = linear.fp8_meta.get("recipe")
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
            for name in ("ub_overlap_ag_dgrad", "ub_overlap_rs_dgrad", "ub_bulk_dgrad", "ub_bulk_wgrad")
        )
    ):
        mx.log_once("fallback_recipe", f"no MXFP8 grad: recipe/linear not eligible ({recipe})")
        return None
    out_features = linear.weight.shape[0]
    if out_features % num_heads != 0 or not mx.mxfp8_grad_supported(
        128, num_heads, out_features // num_heads, emb_dim
    ):
        # The token count is checked again in fused_q_norm_rope; here only the width.
        mx.log_once(
            "fallback_width",
            f"no MXFP8 grad: unsupported width (out={out_features}, heads={num_heads}, "
            f"emb_dim={emb_dim})",
        )
        return None
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    quantizer.optimize_for_gemm = True
    return quantizer
