# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Count a boolean routing map's selections per expert in one kernel.

``routing_map.sum(dim=0)`` on a bool map converts the whole map to int64 and then reduces it,
and the aux losses then sum the counts again for the token count. This kernel reads the map
once and writes the per-expert counts followed by the total number of selections, twice:
``[count_0, ..., count_{E-1}, selections, selections]``. One all-reduce then gives the global
per-expert counts and selections, and one floor division of the last two entries gives the
token counts as two separate tensors.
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

_ROWS = 32


if _TRITON_AVAILABLE:

    @triton.jit
    def _routing_map_count_kernel(
        MAP, OUT, num_rows, num_experts, ROWS: tl.constexpr, BLOCK_E: tl.constexpr
    ):
        """Add this program's ROWS rows of MAP to OUT[:E], and their selections to OUT[E:E + 2]."""
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK_E)
        mask = (rows[:, None] < num_rows) & (cols[None, :] < num_experts)
        offsets = rows[:, None].to(tl.int64) * num_experts + cols[None, :]
        selected = tl.load(MAP + offsets, mask=mask, other=0).to(tl.int32)
        per_expert = tl.sum(selected, axis=0)
        tl.atomic_add(OUT + cols, per_expert.to(tl.int64), mask=cols < num_experts)
        total = tl.sum(per_expert, axis=0).to(tl.int64)
        tl.atomic_add(OUT + num_experts, total)
        tl.atomic_add(OUT + num_experts + 1, total)


def routing_map_count_available(routing_map: Tensor) -> bool:
    """Whether :func:`count_routing_map` can run on this map."""
    return (
        _TRITON_AVAILABLE
        and routing_map.is_cuda
        and routing_map.dtype == torch.bool
        and routing_map.dim() == 2
    )


def count_routing_map(routing_map: Tensor) -> Tensor:
    """int64 ``[E + 2]``: ``routing_map.sum(dim=0)``, then its total twice."""
    routing_map = routing_map.contiguous()
    num_rows, num_experts = routing_map.shape
    out = torch.zeros(num_experts + 2, dtype=torch.int64, device=routing_map.device)
    if routing_map.numel() > 0:
        grid = (triton.cdiv(num_rows, _ROWS),)
        _routing_map_count_kernel[grid](
            routing_map,
            out,
            num_rows,
            num_experts,
            ROWS=_ROWS,
            BLOCK_E=triton.next_power_of_2(num_experts),
        )
    return out
