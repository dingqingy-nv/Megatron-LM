# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Broadcast one hidden-state stream across the n residual streams of hyper-connections.

``x[..., None, :]`` broadcast against ``[..., n, C]`` sends PyTorch's elementwise kernels
down their non-vectorized path. These autograd functions write the n streams from a single
read of ``x`` with a Triton kernel. Their backward is the sum over the streams that autograd
would compute, also as a Triton kernel: PyTorch's reduction over the stream dimension runs
at about a third of copy bandwidth.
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
    def _stream_broadcast_kernel(
        X, Y, OUT, row_numel, n_streams, HAS_Y: tl.constexpr, BLOCK: tl.constexpr
    ):
        """``OUT[row, i, :] = X[row, :] (+ Y[row, i, :])`` for each of the n streams ``i``."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < row_numel
        x = tl.load(X + row * row_numel + cols, mask=mask)
        for i in range(n_streams):
            offsets = (row * n_streams + i) * row_numel + cols
            if HAS_Y:
                # In fp32 and rounded once, as PyTorch's add computes.
                y = tl.load(Y + offsets, mask=mask)
                out = (x.to(tl.float32) + y.to(tl.float32)).to(OUT.dtype.element_ty)
            else:
                out = x
            tl.store(OUT + offsets, out, mask=mask)

    @triton.jit
    def _stream_sum_kernel(G, OUT, row_numel, n_streams, BLOCK: tl.constexpr):
        """``OUT[row, :] = sum_i G[row, i, :]``, in fp32 in stream order, rounded once."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < row_numel
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for i in range(n_streams):
            g = tl.load(G + (row * n_streams + i) * row_numel + cols, mask=mask)
            acc += g.to(tl.float32)
        tl.store(OUT + row * row_numel + cols, acc.to(OUT.dtype.element_ty), mask=mask)


def _stream_sum(grad: Tensor) -> Tensor:
    """``grad.sum(dim=-2)`` for ``grad`` of shape ``[..., n, C]``."""
    if not _use_kernel(grad):
        return grad.sum(dim=-2)
    grad = grad.contiguous()
    n, row_numel = grad.shape[-2], grad.shape[-1]
    out = torch.empty((*grad.shape[:-2], row_numel), dtype=grad.dtype, device=grad.device)
    rows = out.numel() // row_numel if row_numel > 0 else 0
    if out.numel() > 0:
        grid = (rows, triton.cdiv(row_numel, _BLOCK))
        _stream_sum_kernel[grid](grad, out, row_numel, n, BLOCK=_BLOCK)
    return out


def _launch(x: Tensor, n: int, y: Tensor | None) -> Tensor:
    shape = (*x.shape[:-1], n, x.shape[-1])
    out = torch.empty(shape, dtype=x.dtype if y is None else y.dtype, device=x.device)
    rows, row_numel = x.numel() // x.shape[-1], x.shape[-1]
    if out.numel() > 0:
        grid = (rows, triton.cdiv(row_numel, _BLOCK))
        _stream_broadcast_kernel[grid](
            x, x if y is None else y, out, row_numel, n, HAS_Y=y is not None, BLOCK=_BLOCK
        )
    return out


class _StreamExpand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, n):
        return _launch(x.contiguous(), n, None)

    @staticmethod
    def backward(ctx, grad):
        # What autograd's expand backward computes: the sum over the streams.
        return _stream_sum(grad), None


class _StreamBroadcastAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        return _launch(x.contiguous(), y.shape[-2], y.contiguous())

    @staticmethod
    def backward(ctx, grad):
        grad_x = _stream_sum(grad) if ctx.needs_input_grad[0] else None
        return grad_x, grad


def _use_kernel(*tensors: Tensor) -> bool:
    return _TRITON_AVAILABLE and all(t.is_cuda for t in tensors)


def stream_expand(x: Tensor, n: int) -> Tensor:
    """``x.unsqueeze(-2).expand(..., n, C).contiguous()``: ``[..., C]`` -> ``[..., n, C]``."""
    if not _use_kernel(x):
        return x.unsqueeze(-2).expand(*x.shape[:-1], n, x.shape[-1]).contiguous()
    return _StreamExpand.apply(x, n)


def stream_broadcast_add(x: Tensor, y: Tensor) -> Tensor:
    """``x.unsqueeze(-2) + y``, for ``x`` of shape ``[..., C]`` and ``y`` of ``[..., n, C]``."""
    assert y.shape[:-2] == x.shape[:-1] and y.shape[-1] == x.shape[-1] and x.dtype == y.dtype
    if not _use_kernel(x, y):
        return x.unsqueeze(-2) + y
    return _StreamBroadcastAdd.apply(x, y)
