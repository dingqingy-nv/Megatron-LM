# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Triton kernels for the CSA indexer query path and its gradient scaling.

* ``scale_by_device_scalar`` multiplies up to three gradients by the 0-dim
  indexer-loss gradient in one vectorized launch. It reproduces
  ``grad * grad_loss`` bit for bit.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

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


__all__ = ["scale_by_device_scalar"]
