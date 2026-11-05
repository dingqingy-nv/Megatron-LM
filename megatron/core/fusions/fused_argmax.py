# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""``torch.argmax(x, dim=-1)`` over long rows (e.g. vocab logits) as a Triton kernel.

PyTorch's argmax over [4096, 1, 129280] BF16 logits reads them at under 3 TB/s; one program
per row streaming the row in blocks reads them near copy bandwidth. The result is
``torch.argmax``'s: the first index of the maximum, and a NaN counts as the maximum (the first
NaN's index is returned).
"""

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

_BLOCK = 8192


if _TRITON_AVAILABLE:

    @triton.jit
    def _argmax_rows_kernel(X, OUT, n_cols, BLOCK: tl.constexpr):
        """``OUT[row]`` = index of the first maximum of ``X[row]`` (first NaN if any)."""
        row = tl.program_id(0).to(tl.int64)
        best_val = float("-inf")
        best_idx = 0
        nan_idx = n_cols
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X + row * n_cols + cols, mask=cols < n_cols, other=float("-inf"))
            x = x.to(tl.float32)
            is_nan = x != x
            nan_idx = tl.minimum(nan_idx, tl.min(tl.where(is_nan, cols, n_cols), axis=0))
            x = tl.where(is_nan, float("-inf"), x)
            blk_max = tl.max(x, axis=0)
            blk_idx = tl.min(tl.where(x == blk_max, cols, n_cols), axis=0)
            # Strictly greater: an equal maximum in a later block keeps the earlier index.
            best_idx = tl.where(blk_max > best_val, blk_idx, best_idx)
            best_val = tl.maximum(best_val, blk_max)
        tl.store(OUT + row, tl.where(nan_idx < n_cols, nan_idx, best_idx).to(tl.int64))


def argmax_last_dim(x: Tensor) -> Tensor:
    """``torch.argmax(x, dim=-1)``."""
    if not (_TRITON_AVAILABLE and x.is_cuda) or x.numel() == 0:
        return torch.argmax(x, dim=-1)
    x = x.contiguous()
    n_cols = x.shape[-1]
    out = torch.empty(x.shape[:-1], dtype=torch.int64, device=x.device)
    _argmax_rows_kernel[(out.numel(),)](x, out, n_cols, BLOCK=_BLOCK, num_warps=8)
    return out
