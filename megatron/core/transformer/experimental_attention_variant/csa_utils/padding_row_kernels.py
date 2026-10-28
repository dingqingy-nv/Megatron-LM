# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Triton kernel that zeroes the padded query rows of a row-major tensor in place."""

from __future__ import annotations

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


if _TRITON_AVAILABLE:

    @triton.jit
    def _zero_masked_rows_kernel(x, row_mask, row_numel, BLOCK: tl.constexpr):
        """Write zeros to row ``program_id`` when its mask byte is set; other rows are untouched."""
        row = tl.program_id(0)
        if tl.load(row_mask + row) != 0:
            row_start = x + row.to(tl.int64) * row_numel
            for start in range(0, row_numel, BLOCK):
                offsets = start + tl.arange(0, BLOCK)
                zeros = tl.zeros((BLOCK,), dtype=x.dtype.element_ty)
                tl.store(row_start + offsets, zeros, mask=offsets < row_numel)


def zero_masked_rows_(x: Tensor, row_mask: Tensor) -> Tensor:
    """Zero ``x[row]`` wherever ``row_mask[row]`` is set, in place.

    Unlike ``x.masked_fill(row_mask[:, None, ...], 0)``, unmasked rows are neither read
    nor written, so the cost scales with the number of padded rows instead of the full
    tensor. The mask is read on the device, so the call is CUDA-graph safe.
    """
    if row_mask.shape != x.shape[:1] or row_mask.dtype != torch.bool:
        raise ValueError(
            f"row_mask must be a bool tensor of shape {tuple(x.shape[:1])}, "
            f"got {row_mask.dtype} {tuple(row_mask.shape)}"
        )
    if not (_TRITON_AVAILABLE and x.is_cuda and x.is_contiguous() and row_mask.is_contiguous()):
        return x.masked_fill_(row_mask.view(-1, *([1] * (x.ndim - 1))), 0)
    if x.shape[0] == 0:
        return x
    _zero_masked_rows_kernel[(x.shape[0],)](
        x, row_mask.view(torch.uint8), x[0].numel(), BLOCK=4096
    )
    return x
