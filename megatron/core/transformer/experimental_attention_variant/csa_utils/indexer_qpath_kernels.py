# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Triton kernels for the CSA indexer query path and its gradient scaling.

* ``scale_by_device_scalar`` multiplies up to three gradients by the 0-dim
  indexer-loss gradient in one vectorized launch. It reproduces
  ``grad * grad_loss`` bit for bit.
* ``thd_cp_local_rope_hadamard`` applies the indexer-q RoPE and the Hadamard
  rotation (``rotate_activation``) in one pass, and their backward in one pass.
  It reproduces ``apply_thd_cp_local_rope_fused`` followed by
  ``fast_hadamard_transform`` bit for bit, forward and backward.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    from megatron.core.fusions.fused_mla_yarn_rope_apply import _get_contiguous_thd_token_idx

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_SCALE_BLOCK = 8192
_SCALE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


if _TRITON_AVAILABLE:

    @triton.jit
    def _scale_block(src, dst, numel, block, scale_ptr, BLOCK: tl.constexpr):
        """Write ``src * scale`` for one contiguous block of a flat gradient."""
        offsets = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < numel
        # ``grad * grad_loss`` runs as BinaryFunctor<T, T, T, MulFunctor<float>>:
        # the 0-dim fp32 scale is first rounded to the gradient dtype, then the
        # product is taken in fp32 and rounded once. Keep both roundings.
        scale = tl.load(scale_ptr).to(dst.dtype.element_ty).to(tl.float32)
        x = tl.load(src + offsets, mask=mask)
        tl.store(dst + offsets, (x.to(tl.float32) * scale).to(dst.dtype.element_ty), mask=mask)

    @triton.jit
    def _scale_by_device_scalar_kernel(
        scale_ptr,
        src0,
        dst0,
        numel0,
        blocks0,
        src1,
        dst1,
        numel1,
        blocks1,
        src2,
        dst2,
        numel2,
        BLOCK: tl.constexpr,
    ):
        """Scale up to three flat gradients; each program owns one block of one tensor."""
        block = tl.program_id(0)
        if block < blocks0:
            _scale_block(src0, dst0, numel0, block, scale_ptr, BLOCK)
        else:
            block -= blocks0
            if block < blocks1:
                _scale_block(src1, dst1, numel1, block, scale_ptr, BLOCK)
            else:
                _scale_block(src2, dst2, numel2, block - blocks1, scale_ptr, BLOCK)

    @triton.jit
    def _hadamard_rows(x, ROWS: tl.constexpr, DIM: tl.constexpr, LOG_DIM: tl.constexpr):
        """Unnormalized Sylvester-Hadamard transform of every ``DIM``-wide fp32 row.

        Stage ``s`` forms ``(a + b, a - b)`` in place for the element pairs that
        differ in index bit ``s``, lowest bit first. That is the pairing order
        and fp32 rounding of fast_hadamard_transform's in-thread and warp
        butterflies.
        """
        for s in tl.static_range(LOG_DIM):
            pairs = tl.permute(tl.reshape(x, (ROWS, DIM >> (s + 1), 2, 1 << s)), (0, 1, 3, 2))
            a, b = tl.split(pairs)
            x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (ROWS, DIM))
        return x

    @triton.jit
    def _rope_tables(
        COS,
        SIN,
        token_idx,
        stride_cos_seq,
        stride_sin_seq,
        ROWS: tl.constexpr,
        ROPE_DIM: tl.constexpr,
    ):
        """Load one position's cos/sin halves, broadcast over ``ROWS`` heads."""
        cols = tl.arange(0, ROPE_DIM // 2)
        cos_left = tl.load(COS + token_idx * stride_cos_seq + cols)
        sin_left = tl.load(SIN + token_idx * stride_sin_seq + cols)
        cos_right = tl.load(COS + token_idx * stride_cos_seq + ROPE_DIM // 2 + cols)
        sin_right = tl.load(SIN + token_idx * stride_sin_seq + ROPE_DIM // 2 + cols)
        cos_left = cos_left.expand_dims(0).broadcast_to(ROWS, ROPE_DIM // 2)
        sin_left = sin_left.expand_dims(0).broadcast_to(ROWS, ROPE_DIM // 2)
        cos_right = cos_right.expand_dims(0).broadcast_to(ROWS, ROPE_DIM // 2)
        sin_right = sin_right.expand_dims(0).broadcast_to(ROWS, ROPE_DIM // 2)
        return cos_left, sin_left, cos_right, sin_right

    @triton.jit
    def _rope_hadamard_fwd_kernel(
        X,
        Y,
        COS,
        SIN,
        cu_seqlens,
        seq_num,
        global_start,
        stride_x_seq,
        stride_cos_seq,
        stride_sin_seq,
        scale,
        HALF_DIM: tl.constexpr,
        LOG_HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        POS=None,
        HAS_POS: tl.constexpr = False,
    ):
        """RoPE on the trailing half of each head, then the scaled Hadamard transform.

        The RoPE half is computed with the FMAs of ``_mla_rope_fwd_inplace_kernel``
        (REMOVE_INTERLEAVING, contiguous THD positions) and rounded to bf16, as
        the separate kernel stores it. The transform's last butterfly stage is
        the one that pairs the NoPE half with the RoPE half.
        """
        pid_m = tl.program_id(axis=0)
        pid_h = tl.program_id(axis=1)
        if HAS_POS:
            token_idx = tl.load(POS + pid_m)
        else:
            token_idx = _get_contiguous_thd_token_idx(cu_seqlens, pid_m, seq_num, global_start)
        cos_left, sin_left, cos_right, sin_right = _rope_tables(
            COS, SIN, token_idx, stride_cos_seq, stride_sin_seq, BLOCK_H, HALF_DIM
        )

        heads = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        offsets = (
            pid_m.to(tl.int64) * stride_x_seq
            + heads[:, None] * (2 * HALF_DIM)
            + tl.arange(0, HALF_DIM)[None, :]
        )
        x_nope = tl.load(X + offsets)
        x_rope = tl.load(X + offsets + HALF_DIM)
        x_1, x_2 = tl.split(tl.reshape(x_rope, (BLOCK_H, HALF_DIM // 2, 2)))
        x_left = tl.fma(x_1, cos_left, -(x_2 * sin_left))
        x_right = tl.fma(x_1, sin_right, x_2 * cos_right)
        x_rope = tl.interleave(x_left, x_right)

        h_nope = _hadamard_rows(x_nope.to(tl.float32), BLOCK_H, HALF_DIM, LOG_HALF_DIM)
        h_rope = _hadamard_rows(x_rope.to(tl.float32), BLOCK_H, HALF_DIM, LOG_HALF_DIM)
        tl.store(Y + offsets, ((h_nope + h_rope) * scale).to(Y.dtype.element_ty))
        tl.store(Y + offsets + HALF_DIM, ((h_nope - h_rope) * scale).to(Y.dtype.element_ty))

    @triton.jit
    def _rope_hadamard_bwd_kernel(
        DY,
        DX,
        COS,
        SIN,
        cu_seqlens,
        seq_num,
        global_start,
        stride_x_seq,
        stride_cos_seq,
        stride_sin_seq,
        scale,
        HALF_DIM: tl.constexpr,
        LOG_HALF_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        POS=None,
        HAS_POS: tl.constexpr = False,
    ):
        """Backward of ``_rope_hadamard_fwd_kernel``: scaled Hadamard, then inverse RoPE.

        The transform output is rounded to bf16, as fast_hadamard_transform
        stores it, before the FMAs of ``_mla_rope_bwd_kernel`` undo the rotation
        of the RoPE half.
        """
        pid_m = tl.program_id(axis=0)
        pid_h = tl.program_id(axis=1)
        if HAS_POS:
            token_idx = tl.load(POS + pid_m)
        else:
            token_idx = _get_contiguous_thd_token_idx(cu_seqlens, pid_m, seq_num, global_start)
        cos_left, sin_left, cos_right, sin_right = _rope_tables(
            COS, SIN, token_idx, stride_cos_seq, stride_sin_seq, BLOCK_H, HALF_DIM
        )

        heads = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        offsets = (
            pid_m.to(tl.int64) * stride_x_seq
            + heads[:, None] * (2 * HALF_DIM)
            + tl.arange(0, HALF_DIM)[None, :]
        )
        h_nope = _hadamard_rows(
            tl.load(DY + offsets).to(tl.float32), BLOCK_H, HALF_DIM, LOG_HALF_DIM
        )
        h_rope = _hadamard_rows(
            tl.load(DY + offsets + HALF_DIM).to(tl.float32), BLOCK_H, HALF_DIM, LOG_HALF_DIM
        )
        dx_nope = ((h_nope + h_rope) * scale).to(DX.dtype.element_ty)
        dx_rope = ((h_nope - h_rope) * scale).to(DX.dtype.element_ty)

        x_left, x_right = tl.split(tl.reshape(dx_rope, (BLOCK_H, HALF_DIM // 2, 2)))
        x_1 = tl.fma(x_left, cos_left, x_right * sin_right)
        x_2 = tl.fma(x_right, cos_right, -(x_left * sin_left))
        tl.store(DX + offsets, dx_nope)
        tl.store(DX + offsets + HALF_DIM, tl.interleave(x_1, x_2))


def scale_by_device_scalar(scale: Tensor, grads: Sequence[Tensor]) -> Optional[Tuple[Tensor, ...]]:
    """Return ``tuple(grad * scale for grad in grads)`` from one Triton launch.

    ``scale`` is a 0-dim fp32 CUDA tensor read on the device, so the call is
    CUDA-graph safe. Results are bitwise equal to the eager multiply, including
    the rounding of ``scale`` to each gradient's dtype. Returns None when the
    inputs are outside this kernel's contract (at most three contiguous
    bf16/fp16/fp32 CUDA gradients on ``scale``'s device); the caller then keeps
    its eager path.
    """
    if not (
        _TRITON_AVAILABLE
        and 0 < len(grads) <= 3
        and scale.is_cuda
        and scale.dim() == 0
        and scale.dtype == torch.float32
        and all(
            grad.device == scale.device
            and grad.dtype in _SCALE_DTYPES
            and grad.is_contiguous()
            and grad.numel() < 2**31
            for grad in grads
        )
    ):
        return None
    outs = tuple(torch.empty_like(grad) for grad in grads)
    blocks = [triton.cdiv(grad.numel(), _SCALE_BLOCK) for grad in grads]
    if sum(blocks) == 0:
        return outs
    srcs, dsts, numels = list(grads), list(outs), [grad.numel() for grad in grads]
    # Unused slots repeat the first gradient with zero blocks; they are never reached.
    while len(srcs) < 3:
        srcs.append(grads[0])
        dsts.append(outs[0])
        numels.append(0)
        blocks.append(0)
    with torch.cuda.device(scale.device):
        _scale_by_device_scalar_kernel[(sum(blocks),)](
            scale,
            srcs[0],
            dsts[0],
            numels[0],
            blocks[0],
            srcs[1],
            dsts[1],
            numels[1],
            blocks[1],
            srcs[2],
            dsts[2],
            numels[2],
            BLOCK=_SCALE_BLOCK,
            num_warps=8,
        )
    return outs


def _rope_hadamard_launch(
    kernel, src, dst, cos, sin, cu_seqlens, global_start, scale, positions=None
):
    rows, heads, head_dim = src.shape
    half_dim = head_dim // 2
    block_h = min(heads, 32)
    grid = (rows, heads // block_h)
    with torch.cuda.device(src.device):
        kernel[grid](
            src,
            dst,
            cos,
            sin,
            cu_seqlens,
            cu_seqlens.shape[0] - 1,
            int(global_start),
            src.stride(0),
            cos.stride(0),
            sin.stride(0),
            scale,
            HALF_DIM=half_dim,
            LOG_HALF_DIM=half_dim.bit_length() - 1,
            BLOCK_H=block_h,
            num_warps=4,
            # DSV4_ZZ head/tail CP: explicit row positions (default: contiguous mapping).
            **({} if positions is None else dict(POS=positions, HAS_POS=True)),
        )
    return dst


class _ThdCpLocalRopeHadamard(torch.autograd.Function):
    """RoPE on the trailing half of each indexer-q head, then the Hadamard rotation."""

    @staticmethod
    def forward(ctx, x, cos, sin, cu_seqlens, global_start, scale, positions=None):
        """Return ``hadamard(rope(x)) * scale`` without modifying ``x``."""
        out = _rope_hadamard_launch(
            _rope_hadamard_fwd_kernel,
            x,
            torch.empty_like(x),
            cos,
            sin,
            cu_seqlens,
            global_start,
            scale,
            positions,
        )
        ctx.positions = positions
        ctx.save_for_backward(cos, sin, cu_seqlens)
        ctx.global_start = global_start
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad):
        """Apply the scaled Hadamard transform, then the inverse RoPE."""
        cos, sin, cu_seqlens = ctx.saved_tensors
        grad = grad.contiguous()
        grad_x = _rope_hadamard_launch(
            _rope_hadamard_bwd_kernel,
            grad,
            torch.empty_like(grad),
            cos,
            sin,
            cu_seqlens,
            ctx.global_start,
            ctx.scale,
            ctx.positions,
        )
        return grad_x, None, None, None, None, None, None


def thd_cp_local_rope_hadamard_supported(x: Tensor, nope_dim: int, pos_dim: int) -> bool:
    """Whether :func:`thd_cp_local_rope_hadamard` covers this indexer-q tensor.

    The fused kernel needs a contiguous bf16 ``(rows, heads, head_dim)`` CUDA
    tensor whose NoPE and RoPE halves are equal powers of two (64 for DSv4),
    with ``heads`` a power of two or a multiple of 32.
    """
    if not (_TRITON_AVAILABLE and x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 3):
        return False
    rows, heads, head_dim = x.shape
    half_dim = head_dim // 2
    return (
        x.is_contiguous()
        and nope_dim == pos_dim == half_dim
        and 4 <= half_dim <= 128
        and half_dim & (half_dim - 1) == 0
        and heads > 0
        and (heads % 32 == 0 or heads & (heads - 1) == 0)
    )


def thd_cp_local_rope_hadamard(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    cu_seqlens_padded: Tensor,
    global_start: int,
    positions: Optional[Tensor] = None,
) -> Tensor:
    """``rotate_activation(apply_thd_cp_local_rope_fused(x, ...))`` in one pass each way.

    Args:
        x: indexer q, ``(rows, heads, head_dim)`` bf16; not modified.
        cos, sin: the rotary tables ``apply_thd_cp_local_rope_fused`` takes.
        cu_seqlens_padded: packed sequence prefixes of the global THD batch.
        global_start: first global packed row of this rank's slice.

    The forward and backward outputs are bitwise equal to the two-kernel path
    (see the kernel docstrings). Callers check
    :func:`thd_cp_local_rope_hadamard_supported` first.
    """
    return _ThdCpLocalRopeHadamard.apply(
        x, cos, sin, cu_seqlens_padded, int(global_start), x.shape[-1] ** -0.5, positions
    )


__all__ = [
    "scale_by_device_scalar",
    "thd_cp_local_rope_hadamard",
    "thd_cp_local_rope_hadamard_supported",
]
