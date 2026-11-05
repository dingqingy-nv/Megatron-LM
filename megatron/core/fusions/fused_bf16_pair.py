# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FP32 operands of BF16 GEMMs as BF16 pairs.

An FP32 tensor ``x`` is written as ``hi + lo`` with ``hi = bf16(x)`` and ``lo = bf16(x - hi)``,
which carries about 16 significand bits (TF32 carries 11). A GEMM of ``[hi | lo]`` against a
BF16 operand stacked twice along K, with FP32 accumulation, then matches a GEMM on the FP32
operand at least as closely as a TF32 GEMM does, without FP32 copies of the BF16 operand.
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

_BLOCK = 1024


if _TRITON_AVAILABLE:

    @triton.jit
    def _split_bf16_pair_kernel(X, OUT, n_cols, BLOCK: tl.constexpr):
        """``OUT[row] = [bf16(x) | bf16(x - bf16(x))]`` for ``x = X[row]``."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(X + row * n_cols + cols, mask=mask)
        hi = x.to(tl.bfloat16)
        lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
        tl.store(OUT + row * 2 * n_cols + cols, hi, mask=mask)
        tl.store(OUT + row * 2 * n_cols + n_cols + cols, lo, mask=mask)

    @triton.jit
    def _add_halves_kernel(OUT, X, numel, BLOCK: tl.constexpr):
        """``OUT += X[:n] + X[n:]`` over the flat ``numel`` elements of ``OUT``, in FP32."""
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < numel
        a = tl.load(X + offsets, mask=mask)
        b = tl.load(X + numel + offsets, mask=mask)
        out = tl.load(OUT + offsets, mask=mask).to(tl.float32)
        tl.store(OUT + offsets, (out + (a + b)).to(OUT.dtype.element_ty), mask=mask)


def bf16_pair_available(*tensors: Tensor) -> bool:
    """Whether the kernels here can run on these tensors."""
    return _TRITON_AVAILABLE and all(t.is_cuda for t in tensors)


def split_bf16_pair(x: Tensor) -> Tensor:
    """``[rows, n]`` FP32 -> ``[rows, 2n]`` BF16 ``[hi | lo]`` with ``hi + lo`` ~= ``x``."""
    assert x.dtype == torch.float32 and x.dim() == 2
    x = x.contiguous()
    rows, n_cols = x.shape
    out = torch.empty((rows, 2 * n_cols), dtype=torch.bfloat16, device=x.device)
    if x.numel() > 0:
        _split_bf16_pair_kernel[(rows, triton.cdiv(n_cols, _BLOCK))](x, out, n_cols, BLOCK=_BLOCK)
    return out


def add_halves_(out: Tensor, x: Tensor) -> Tensor:
    """``out += x[:n] + x[n:]`` for FP32 ``x`` of ``2n`` rows and ``out`` of ``n`` rows, in place."""
    assert x.dtype == torch.float32 and x.is_contiguous() and out.is_contiguous()
    assert x.shape[0] == 2 * out.shape[0] and x.shape[1:] == out.shape[1:]
    numel = out.numel()
    if numel > 0:
        _add_halves_kernel[(triton.cdiv(numel, _BLOCK),)](out, x, numel, BLOCK=_BLOCK)
    return out
