# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Head/tail ("zigzag") context-parallel layout for the DSv4 CSA/HCA path (``DSV4_ZZ=1``).

With CP size N and ``l_local`` rows per rank, the packed THD buffer is cut into 2N chunks of
``C = l_local / 2`` rows. CP rank r owns chunk r (segment A, "head") followed by chunk
2N-1-r (segment B, "tail"), so linear-in-position attention work (causal HCA, indexer
score/top-k) sums to a near-constant per rank.

Every per-row kernel of the contiguous path is written in terms of one scalar
``global_start = cp_rank * l_local``. Under head/tail each segment is exactly a contiguous
CP-2N slice: segment A is virtual rank ``vA = r`` and segment B is virtual rank
``vB = 2N-1-r``, each with ``C`` rows. The helpers here run the existing kernels once per
segment and stitch the results into this rank's physical layout:

* hidden rows ``[segA | segB]`` (the data loader's slice order);
* boundary rows ``[bA | bB]`` (``d`` rows each; bA = left neighbour rows of chunk r, bB of
  chunk 2N-1-r);
* local KV ``[bA | bB | segA | segB | compressed]``;
* compressed rows (all-gather) physical rank-major ``[p0A | p0B | p1A | p1B | ...]`` with
  ``c_cap`` slots per segment. The virtual->physical ordering lives only in
  ``seq_to_rank_row``.

Flag off (the default) leaves every existing path unchanged: nothing here is called unless
``PackedSeqParams.cp_partition_mode == "headtail"``.
"""

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.distributed as dist

HEADTAIL = "headtail"

_LOGGED = set()


def zz_env_on() -> bool:
    """Whether ``DSV4_ZZ=1`` is set in the environment."""
    return os.environ.get("DSV4_ZZ", "0") == "1"


def zz_log_once(tag: str, msg: str) -> None:
    """Print a ``[DSV4_ZZ]`` line once per process for ``tag``."""
    if tag in _LOGGED:
        return
    _LOGGED.add(tag)
    rank = dist.get_rank() if dist.is_initialized() else os.environ.get("RANK", "?")
    print(f"[DSV4_ZZ] rank {rank}: {msg}", flush=True)


def is_headtail(packed_seq_params) -> bool:
    """Whether a PackedSeqParams describes the head/tail CP layout."""
    return (
        packed_seq_params is not None
        and getattr(packed_seq_params, "cp_partition_mode", None) == HEADTAIL
    )


@dataclass(frozen=True)
class HeadTailCPLayout:
    """Static per-rank head/tail geometry (host ints only; no device state)."""

    cp_size: int
    cp_rank: int
    seg_rows: int

    @property
    def virtual_cp_size(self) -> int:
        return 2 * self.cp_size

    @property
    def v_a(self) -> int:
        return self.cp_rank

    @property
    def v_b(self) -> int:
        return 2 * self.cp_size - 1 - self.cp_rank

    @property
    def start_a(self) -> int:
        return self.v_a * self.seg_rows

    @property
    def start_b(self) -> int:
        return self.v_b * self.seg_rows

    @property
    def l_local(self) -> int:
        return 2 * self.seg_rows

    def segments(self) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """``((virtual_rank, global_start, local_offset), ...)`` for segments A and B."""
        return (
            (self.v_a, self.start_a, 0),
            (self.v_b, self.start_b, self.seg_rows),
        )


def make_layout(cp_group, l_local: int) -> HeadTailCPLayout:
    """Build the head/tail layout of this CP rank for ``l_local`` local rows."""
    l_local = int(l_local)
    if l_local % 2 != 0:
        raise RuntimeError(f"DSV4_ZZ head/tail CP needs an even local row count, got {l_local}.")
    layout = HeadTailCPLayout(int(cp_group.size()), int(cp_group.rank()), l_local // 2)
    zz_log_once(
        "layout",
        f"head/tail CP layout active: cp_size={layout.cp_size} cp_rank={layout.cp_rank} "
        f"chunks ({layout.v_a}, {layout.v_b}) of {layout.seg_rows} rows "
        f"(global rows [{layout.start_a}, {layout.start_a + layout.seg_rows}) and "
        f"[{layout.start_b}, {layout.start_b + layout.seg_rows}))",
    )
    return layout


def virtual_to_physical_block(v: torch.Tensor, cp_size: int) -> torch.Tensor:
    """Physical slot block of virtual rank ``v``: ``2v`` (head) or ``2(2N-1-v)+1`` (tail)."""
    return torch.where(v < cp_size, 2 * v, 2 * (2 * cp_size - 1 - v) + 1)


def headtail_global_rows(total_rows: int, cp_size: int, cp_rank: int) -> torch.Tensor:
    """Host index of the global rows owned by ``cp_rank`` (segment A then segment B)."""
    if total_rows % (2 * cp_size) != 0:
        raise RuntimeError(
            f"DSV4_ZZ head/tail CP needs the packed length ({total_rows}) to be divisible by "
            f"2 * cp_size ({2 * cp_size})."
        )
    c = total_rows // (2 * cp_size)
    a = torch.arange(cp_rank * c, (cp_rank + 1) * c)
    vb = 2 * cp_size - 1 - cp_rank
    b = torch.arange(vb * c, (vb + 1) * c)
    return torch.cat((a, b))


def slice_headtail(val: torch.Tensor, cp_size: int, cp_rank: int, dim: int = -1) -> torch.Tensor:
    """Head/tail slice of a packed data tensor along ``dim`` (contiguous result)."""
    dim = dim % val.dim()
    total = val.shape[dim]
    if total % (2 * cp_size) != 0:
        raise RuntimeError(
            f"DSV4_ZZ head/tail CP needs the packed length ({total}) to be divisible by "
            f"2 * cp_size ({2 * cp_size})."
        )
    c = total // (2 * cp_size)
    vb = 2 * cp_size - 1 - cp_rank
    head = val.narrow(dim, cp_rank * c, c)
    tail = val.narrow(dim, vb * c, c)
    return torch.cat((head, tail), dim=dim).contiguous()


# =============================================================================
# Debug: model-level virtual-CP oracle dump (off unless DSV4_ZZ_DUMP_DIR is set)
# =============================================================================

_DUMPED = set()


def debug_dump_wanted(layer_number) -> bool:
    """Whether to dump this attention layer's first forward (``DSV4_ZZ_DUMP_DIR``).

    Debug only (review oracle): dumps the first grad-enabled eager forward of layer
    ``DSV4_ZZ_DUMP_LAYER`` (default 1) once per process. Costs device->host copies.
    """
    if not os.environ.get("DSV4_ZZ_DUMP_DIR"):
        return False
    return (
        int(layer_number) == int(os.environ.get("DSV4_ZZ_DUMP_LAYER", "1"))
        and int(layer_number) not in _DUMPED
        and torch.is_grad_enabled()
        and not torch.cuda.is_current_stream_capturing()
    )


def debug_dump(layer_number, tensors: dict, packed_seq_params, cp_group) -> None:
    """Save ``tensors`` (CPU copies) plus the CP layout to ``$DSV4_ZZ_DUMP_DIR``."""
    _DUMPED.add(int(layer_number))
    out_dir = os.environ["DSV4_ZZ_DUMP_DIR"]
    os.makedirs(out_dir, exist_ok=True)
    rank = dist.get_rank() if dist.is_initialized() else 0
    meta = dict(
        layer_number=int(layer_number),
        cp_size=int(cp_group.size()),
        cp_rank=int(cp_group.rank()),
        mode=getattr(packed_seq_params, "cp_partition_mode", None),
        cu_seqlens=None
        if packed_seq_params is None or packed_seq_params.cu_seqlens_q is None
        else packed_seq_params.cu_seqlens_q.detach().cpu(),
    )
    payload = {k: v.detach().float().cpu() for k, v in tensors.items() if v is not None}
    torch.save(dict(meta=meta, **payload), os.path.join(out_dir, f"rank{rank}_L{layer_number}.pt"))
    zz_log_once(f"dump{layer_number}", f"debug dump of layer {layer_number} written to {out_dir}")


# =============================================================================
# Positions
# =============================================================================


def headtail_positions(
    cu_seqlens: torch.Tensor, layout: HeadTailCPLayout, boundary_rows: int = 0
) -> torch.Tensor:
    """Positions of the local KV rows ``[bA | bB | segA | segB]`` in one CuTe launch.

    The q positions are the trailing ``2 * seg_rows`` entries (a view). Same values as
    :func:`cp_utils.thd_cp_position_ids` per interval; boundary rows left of the packed
    buffer (rank 0's bA) map to position 0, as on the contiguous path.
    """
    from . import thd_layout_kernels as tlk

    d = int(boundary_rows)
    c = layout.seg_rows
    total = 2 * d + 2 * c
    out = torch.empty((total,), dtype=cu_seqlens.dtype, device=cu_seqlens.device)
    if cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_cuda:
        # Reference path (tests on CPU / int64 metadata): the per-interval helper.
        from .cp_utils import thd_cp_position_ids

        parts = []
        if d > 0:
            parts.append(thd_cp_position_ids(cu_seqlens, layout.start_a - d, d))
            parts.append(thd_cp_position_ids(cu_seqlens, layout.start_b - d, d))
        parts.append(thd_cp_position_ids(cu_seqlens, layout.start_a, c))
        parts.append(thd_cp_position_ids(cu_seqlens, layout.start_b, c))
        return torch.cat(parts)
    tlk._run_compiled_launch(
        tlk._headtail_positions_launch,
        (cu_seqlens, out),
        (cu_seqlens.shape[0] - 1, layout.start_a, layout.start_b, c, d, total),
    )
    return out


def q_positions(cu_seqlens: torch.Tensor, layout: HeadTailCPLayout) -> torch.Tensor:
    """Positions within packed sequences of this rank's local rows ``[segA | segB]``."""
    return headtail_positions(cu_seqlens, layout, 0)


def kv_positions(
    cu_seqlens: torch.Tensor,
    layout: HeadTailCPLayout,
    boundary_rows: int,
    q_pos: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Positions of the KV projection rows ``[bA | bB | segA | segB]``.

    Boundary rows left of the packed buffer (rank 0's bA) map to position 0, as the
    contiguous path does. ``q_pos`` is accepted for API compatibility and ignored: the
    single launch computes every row.
    """
    del q_pos
    return headtail_positions(cu_seqlens, layout, boundary_rows)


_POS_CACHE_ATTR = "_dsv4_zz_positions"


def cached_positions(
    packed_seq_params,
    cu_seqlens: torch.Tensor,
    layout: HeadTailCPLayout,
    boundary_rows: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(q_pos, kv_pos)`` computed once per microbatch and reused by later layers.

    The entry lives on ``packed_seq_params`` (one object per microbatch) and is keyed on
    the identity and version counter of ``cu_seqlens`` plus the layout, so an in-place
    metadata update recomputes. ``boundary_rows=None`` (CSA) accepts an entry with any
    boundary count: q positions are the trailing rows of every entry.

    CUDA graphs: an entry made while capturing is only reused while capturing and is
    consumed by its first reader (CSA, in the same attention graph); an eager entry is
    never read during capture. The hybrid attention (``boundary_rows`` given) always
    recomputes during capture, so no tensor crosses a graph boundary.
    """
    capturing = torch.cuda.is_current_stream_capturing()
    cacheable = packed_seq_params is not None and not cu_seqlens.is_inference()
    entry = getattr(packed_seq_params, _POS_CACHE_ATTR, None) if cacheable else None
    if entry is not None:
        e_cu, e_ver, e_layout, e_d, e_capt, e_q, e_kv = entry
        hit = (
            e_cu is cu_seqlens
            and e_ver == cu_seqlens._version
            and e_layout == layout
            and e_capt == capturing
            and (boundary_rows is None or (e_d == int(boundary_rows) and not capturing))
        )
        if hit:
            if capturing:
                setattr(packed_seq_params, _POS_CACHE_ATTR, None)
            return e_q, e_kv
    d = 0 if boundary_rows is None else int(boundary_rows)
    kv_pos = headtail_positions(cu_seqlens, layout, d)
    q_pos = kv_pos[2 * d :]
    if cacheable and boundary_rows is not None:
        setattr(
            packed_seq_params,
            _POS_CACHE_ATTR,
            (cu_seqlens, cu_seqlens._version, layout, d, capturing, q_pos, kv_pos),
        )
    return q_pos, kv_pos


# =============================================================================
# Boundary exchange
# =============================================================================


def _symm_p2p_on(tensor: torch.Tensor, d_window: int, cp_group) -> bool:
    from .cp_utils import _cpsym_p2p_on

    return _cpsym_p2p_on(tensor, d_window, cp_group)


class _HeadTailBoundaryExchange(torch.autograd.Function):
    """Two-neighbour boundary exchange for the head/tail layout.

    ``tensor`` is this rank's ``[segA | segB]`` rows (2C rows). Returns ``(boundary, alias)``:
    ``boundary`` is ``[bA | bB]`` (2d rows) with

    * bA = rows ``[C-d, C)`` of rank r-1 (chunk r-1); zeros on rank 0;
    * bB = rows ``[2C-d, 2C)`` of rank r+1 (chunk 2N-2-r); on rank N-1 a local copy of rows
      ``[C-d, C)`` (chunk N-1 is its own segment A).

    The backward adds the received boundary gradients into the alias gradient in place
    (``return_local`` semantics of :class:`cp_utils._LeftBoundaryExchange`).
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, d_window: int, cp_group):
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()
        rows = tensor.shape[0]
        c = rows // 2
        if rows % 2 != 0 or c < d_window:
            raise RuntimeError(
                f"DSV4_ZZ boundary exchange needs an even row count with C >= D_window: "
                f"rows={rows}, D_window={d_window}."
            )
        ctx.cp_group = cp_group
        ctx.d_window = d_window
        ctx.input_shape = tensor.shape
        ctx.input_dtype = tensor.dtype
        ctx.set_materialize_grads(False)
        last = cp_rank == cp_size - 1
        boundary = tensor.new_empty((2 * d_window,) + tuple(tensor.shape[1:]))
        b_a, b_b = boundary[:d_window], boundary[d_window:]
        head_tail = tensor[c - d_window : c]
        tail_tail = tensor[2 * c - d_window : 2 * c]
        ctx.cpsym = _symm_p2p_on(tensor, d_window, cp_group)
        if ctx.cpsym:
            from megatron.core.fusions import dsv4_symm_comm

            # One launch for both chains: head r -> r+1 (bA), tail r -> r-1 (bB).
            dsv4_symm_comm.p2p_push2(
                (
                    head_tail.contiguous() if not last else None,
                    b_a,
                    cp_rank + 1 if not last else -1,
                    cp_rank - 1 if cp_rank > 0 else -1,
                    "zz_bx_fwd_h",
                    True,
                ),
                (
                    tail_tail.contiguous() if cp_rank > 0 else None,
                    b_b if not last else None,
                    cp_rank - 1 if cp_rank > 0 else -1,
                    cp_rank + 1 if not last else -1,
                    "zz_bx_fwd_t",
                    False,
                ),
                cp_group,
            )
            zz_log_once(
                "bx_symm",
                f"symmetric-memory two-neighbour boundary push ran as one bidirectional "
                f"launch (cp_size={cp_size}, d_window={d_window})",
            )
        else:
            ops = []
            if cp_rank > 0:
                prev = dist.get_global_rank(cp_group, cp_rank - 1)
                ops.append(dist.P2POp(dist.irecv, b_a, prev, cp_group))
                ops.append(dist.P2POp(dist.isend, tail_tail.contiguous(), prev, cp_group))
            else:
                b_a.zero_()
            if not last:
                nxt = dist.get_global_rank(cp_group, cp_rank + 1)
                ops.append(dist.P2POp(dist.isend, head_tail.contiguous(), nxt, cp_group))
                ops.append(dist.P2POp(dist.irecv, b_b, nxt, cp_group))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
        if last:
            b_b.copy_(head_tail)
        return boundary, tensor

    @staticmethod
    def backward(ctx, grad_boundary: Optional[torch.Tensor], grad_local: Optional[torch.Tensor]):
        cp_group = ctx.cp_group
        cp_size = cp_group.size()
        cp_rank = cp_group.rank()
        d = ctx.d_window
        last = cp_rank == cp_size - 1
        rows = ctx.input_shape[0]
        c = rows // 2
        if grad_local is None:
            grad_input = torch.zeros(
                ctx.input_shape, dtype=ctx.input_dtype, device=torch.cuda.current_device()
            )
        else:
            grad_input = grad_local.contiguous()
        if grad_boundary is None:
            return grad_input, None, None
        grad_boundary = grad_boundary.contiguous()
        g_a, g_b = grad_boundary[:d], grad_boundary[d:]
        # recv_h: grad of this rank's head tail rows from rank r+1's bA (head chain);
        # recv_t: grad of this rank's tail tail rows from rank r-1's bB (tail chain).
        recv_h = grad_boundary.new_empty(g_a.shape) if not last else None
        recv_t = grad_boundary.new_empty(g_b.shape) if cp_rank > 0 else None
        if ctx.cpsym:
            from megatron.core.fusions import dsv4_symm_comm

            dsv4_symm_comm.p2p_push2(
                (
                    g_a if cp_rank > 0 else None,
                    recv_h,
                    cp_rank - 1 if cp_rank > 0 else -1,
                    cp_rank + 1 if not last else -1,
                    "zz_bx_bwd_h",
                    False,
                ),
                (
                    g_b if not last else None,
                    recv_t,
                    cp_rank + 1 if not last else -1,
                    cp_rank - 1 if cp_rank > 0 else -1,
                    "zz_bx_bwd_t",
                    False,
                ),
                cp_group,
            )
        else:
            ops = []
            if cp_rank > 0:
                prev = dist.get_global_rank(cp_group, cp_rank - 1)
                ops.append(dist.P2POp(dist.isend, g_a, prev, cp_group))
                ops.append(dist.P2POp(dist.irecv, recv_t, prev, cp_group))
            if not last:
                nxt = dist.get_global_rank(cp_group, cp_rank + 1)
                ops.append(dist.P2POp(dist.irecv, recv_h, nxt, cp_group))
                ops.append(dist.P2POp(dist.isend, g_b, nxt, cp_group))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
        if not last:
            grad_input[c - d : c] += recv_h
        else:
            # Rank N-1: bB is a local copy of its own head tail rows.
            grad_input[c - d : c] += g_b
        if cp_rank > 0:
            grad_input[2 * c - d : 2 * c] += recv_t
        return grad_input, None, None


def exchange_boundary_hidden_headtail(
    hidden_states: torch.Tensor, compress_ratio: int, csa_window_size: int, cp_group
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Head/tail form of ``cp_utils.exchange_cp_boundary_hidden(..., return_local=True)``.

    Returns ``(boundary_hidden [2d, ...], hidden alias)``.
    """
    d_comp = 8 if compress_ratio == 4 else compress_ratio if compress_ratio > 1 else 0
    d_window = max(int(csa_window_size), d_comp)
    hidden_flat = hidden_states.view(hidden_states.shape[0], -1)
    boundary, local_flat = _HeadTailBoundaryExchange.apply(hidden_flat, d_window, cp_group)
    zz_log_once(
        "bx",
        f"two-neighbour boundary exchange (d_window={d_window}, rows={hidden_states.shape[0]})",
    )
    return (
        boundary.reshape((2 * d_window,) + tuple(hidden_states.shape[1:])),
        local_flat.view(hidden_states.shape),
    )


# =============================================================================
# Compressor input (two launches into one compact buffer)
# =============================================================================


def compact_group_capacity(seg_rows: int, ratio: int) -> int:
    """``c_cap`` of one virtual contiguous slice of ``seg_rows`` rows (as cp_utils)."""
    d_comp = 8 if ratio == 4 else ratio
    group_alignment = 32 // math.gcd(32, ratio)
    c_cap = max(1, (seg_rows + d_comp) // ratio)
    return ((c_cap + group_alignment - 1) // group_alignment) * group_alignment


def remap_virtual_rows(
    seq_to_rank_row: torch.Tensor, c_cap: int, cp_size: int
) -> torch.Tensor:
    """Map virtual-rank-major compressed rows to physical ``[pA | pB]`` rank-major rows."""
    v = torch.div(seq_to_rank_row, c_cap, rounding_mode="floor")
    off = seq_to_rank_row - v * c_cap
    phys = virtual_to_physical_block(v, cp_size) * c_cap + off
    return torch.where(seq_to_rank_row >= 0, phys, seq_to_rank_row).to(seq_to_rank_row.dtype)


class _CompressorInputCompactHeadTail(torch.autograd.Function):
    """Head/tail form of ``thd_layout_kernels.CompressorInputCompact``.

    One CuTe launch compacts both segments (virtual contiguous CP-2N ranks ``vA`` and
    ``vB``) into one ``[2 * c_cap * ratio]`` buffer and writes the merged metadata
    directly; a second launch writes ``seq_to_rank_row`` in physical ``[pA | pB]``
    rank-major order (the virtual->physical block map is applied in-kernel):

    * token/group prefixes: segment A's prefixes, a padding pseudo-segment up to
      ``c_cap`` groups, then segment B's prefixes shifted by ``c_cap`` groups
      (``2 * (n_seq + 1)`` entries);
    * ``seq_to_rank_row`` in physical ``[pA | pB]`` rank-major order.

    The backward scatter is one launch over both segments.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_local: torch.Tensor,
        boundary_hidden: torch.Tensor,
        cu_seqlens: torch.Tensor,
        layout: HeadTailCPLayout,
        ratio: int,
        d_comp: int,
        c_cap: int,
    ):
        from . import thd_layout_kernels as tlk

        ratio, c_cap = int(ratio), int(c_cap)
        c = layout.seg_rows
        d_window = boundary_hidden.shape[0] // 2
        if hidden_local.shape[0] != 2 * c or boundary_hidden.shape[0] != 2 * d_window:
            raise RuntimeError("DSV4_ZZ compressor input: unexpected local/boundary row counts.")
        row_width = math.prod(hidden_local.shape[1:])
        compact_len = c_cap * ratio
        device = hidden_local.device
        hidden_compact = hidden_local.new_empty((2 * compact_len,) + tuple(hidden_local.shape[1:]))
        n_meta = cu_seqlens.shape[0]
        comp_ids = torch.empty((2 * c_cap,), dtype=torch.int32, device=device)
        position_ids = torch.empty_like(comp_ids)
        local_cu_seqlens = torch.empty((2 * n_meta,), dtype=torch.int32, device=device)
        local_cu_seqlens_comp = torch.empty_like(local_cu_seqlens)
        cu_seqlens_comp = torch.empty((n_meta,), dtype=torch.int32, device=device)
        tlk._run_compiled_launch(
            tlk._compressor_input_compact_ht_fwd_launch,
            (
                hidden_local.reshape(2 * c, row_width),
                boundary_hidden.reshape(2 * d_window, row_width),
                hidden_compact.view(2 * compact_len, row_width),
                cu_seqlens,
                comp_ids,
                position_ids,
                local_cu_seqlens,
                local_cu_seqlens_comp,
                cu_seqlens_comp,
            ),
            (
                n_meta - 1,
                layout.start_a,
                layout.start_b,
                int(c),
                ratio,
                int(d_comp),
                int(d_window),
                compact_len,
                c_cap,
                row_width,
            ),
            static_arg_indices=(4, 5, 6, 9),
        )

        virtual_cp = layout.virtual_cp_size
        seq_major_rows = (int(c) * virtual_cp) // ratio
        seq_to_rank_row = torch.empty((seq_major_rows,), dtype=torch.int32, device=device)
        if seq_major_rows > 0:
            tlk._run_compiled_launch(
                tlk._compressor_rank_row_ht_launch,
                (cu_seqlens, cu_seqlens_comp, seq_to_rank_row),
                (n_meta - 1, int(c), int(virtual_cp), ratio, int(d_comp), c_cap, seq_major_rows),
                static_arg_indices=(3, 4),
            )

        ctx.save_for_backward(cu_seqlens)
        ctx.args = (layout, ratio, int(d_comp), int(d_window), c_cap)
        ctx.hidden_shape = tuple(hidden_local.shape)
        ctx.boundary_shape = tuple(boundary_hidden.shape)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(
            comp_ids,
            position_ids,
            local_cu_seqlens,
            local_cu_seqlens_comp,
            cu_seqlens_comp,
            seq_to_rank_row,
        )
        return (
            hidden_compact,
            comp_ids,
            position_ids,
            local_cu_seqlens,
            local_cu_seqlens_comp,
            cu_seqlens_comp,
            seq_to_rank_row,
        )

    @staticmethod
    def backward(ctx, grad_hidden_compact, *_unused):
        from . import thd_layout_kernels as tlk

        (cu_seqlens,) = ctx.saved_tensors
        layout, ratio, d_comp, d_window, c_cap = ctx.args
        c = layout.seg_rows
        row_width = math.prod(ctx.hidden_shape[1:])
        compact_len = c_cap * ratio
        if grad_hidden_compact is None:
            return (None, None, None, None, None, None, None)
        grad_hidden = torch.empty(
            ctx.hidden_shape, dtype=grad_hidden_compact.dtype, device=grad_hidden_compact.device
        )
        grad_boundary = torch.empty(
            ctx.boundary_shape,
            dtype=grad_hidden_compact.dtype,
            device=grad_hidden_compact.device,
        )
        tlk._run_compiled_launch(
            tlk._compressor_input_compact_ht_bwd_launch,
            (
                grad_hidden_compact.contiguous().view(2 * compact_len, row_width),
                grad_hidden.view(2 * c, row_width),
                grad_boundary.view(2 * d_window, row_width),
                cu_seqlens,
            ),
            (
                cu_seqlens.shape[0] - 1,
                layout.start_a,
                layout.start_b,
                int(c),
                ratio,
                d_comp,
                d_window,
                compact_len,
                row_width,
            ),
            static_arg_indices=(4, 5, 6, 8),
        )
        return (grad_hidden, grad_boundary, None, None, None, None, None)


def prepare_cp_compressor_input_headtail(
    hidden_local: torch.Tensor,
    boundary_hidden: torch.Tensor,
    cu_seqlens: torch.Tensor,
    layout: HeadTailCPLayout,
    ratio: int,
):
    """Head/tail form of ``cp_utils.prepare_cp_compressor_input`` (same 7 outputs)."""
    ratio = int(ratio)
    d_comp = 8 if ratio == 4 else ratio
    c_cap = compact_group_capacity(layout.seg_rows, ratio)
    return _CompressorInputCompactHeadTail.apply(
        hidden_local, boundary_hidden, cu_seqlens, layout, ratio, d_comp, c_cap
    )


def build_cp_compressor_layout_headtail(
    cu_seqlens: torch.Tensor, layout: HeadTailCPLayout, ratio: int
):
    """Head/tail form of ``thd_layout_kernels.build_cp_compressor_layout``.

    Two CuTe launches, as on the contiguous path: the row maps of both segments (virtual
    contiguous CP-2N slices of ``seg_rows`` rows at ``start_a`` and ``start_b``), then
    ``seq_to_rank_row`` in physical ``[pA | pB]`` rank-major order. Source rows address the
    conceptual ``[haloA | haloB | segA | segB]`` buffer (``boundary_rows = 2 * d_comp``; see
    :func:`compressor_halo`); compact rows, group ids, positions and the local prefixes
    are segment A's followed by segment B's, exactly the order of
    :func:`prepare_cp_compressor_input_headtail`.
    """
    from . import thd_layout_kernels as tlk

    ratio = int(ratio)
    if ratio < 1:
        raise ValueError("ratio must be positive.")
    tlk._require_cute(
        "DSV4_ZZ head/tail compressor layout requires CUDA tensors and CuTeDSL.", cu_seqlens
    )
    d_comp = 8 if ratio == 4 else ratio
    c = layout.seg_rows
    if c < d_comp:
        raise RuntimeError(f"DSV4_ZZ head/tail CP needs seg_rows >= d_comp ({c} < {d_comp}).")
    c_cap = compact_group_capacity(c, ratio)
    compact_len = c_cap * ratio
    n_meta = cu_seqlens.shape[0]

    def empty(rows):
        return torch.empty(rows, dtype=torch.int32, device=cu_seqlens.device)

    compact_to_source = empty(2 * compact_len)
    source_to_compact = empty(2 * d_comp + 2 * c)
    group_ids, position_ids = empty(2 * c_cap), empty(2 * c_cap)
    local_cu, local_cuc = empty(2 * n_meta), empty(2 * n_meta)
    global_cuc = empty(n_meta)
    tlk._run_compiled_launch(
        tlk._compressor_row_maps_ht_launch,
        (
            cu_seqlens,
            compact_to_source,
            source_to_compact,
            group_ids,
            position_ids,
            local_cu,
            local_cuc,
            global_cuc,
        ),
        (n_meta - 1, layout.start_a, layout.start_b, int(c), ratio, d_comp, compact_len, c_cap),
        static_arg_indices=(4, 5),
    )
    virtual_cp = layout.virtual_cp_size
    seq_major_rows = (int(c) * virtual_cp) // ratio
    seq_to_rank_row = empty(seq_major_rows)
    if seq_major_rows:
        tlk._run_compiled_launch(
            tlk._compressor_rank_row_ht_launch,
            (cu_seqlens, global_cuc, seq_to_rank_row),
            (n_meta - 1, int(c), int(virtual_cp), ratio, d_comp, c_cap, seq_major_rows),
            static_arg_indices=(3, 4),
        )
    zz_log_once(
        f"compressor_layout_r{ratio}",
        f"head/tail compressor row maps (ratio={ratio}, c_cap={c_cap} per segment, "
        f"single launch for both segments)",
    )
    return tlk.CPCompressorLayout(
        compact_to_source,
        source_to_compact,
        group_ids,
        position_ids,
        local_cu,
        local_cuc,
        global_cuc,
        seq_to_rank_row,
        2 * d_comp,
        layout.start_a,
        layout.cp_size,
        layout,
    )


def compressor_halo(boundary_hidden: torch.Tensor, d_comp: int) -> torch.Tensor:
    """``[bA[-d_comp:] | bB[-d_comp:]]`` from the head/tail boundary ``[bA | bB]``.

    The compressor projects only these halo rows (as the contiguous path projects
    ``boundary[-d_comp:]``). When ``d_comp`` equals the boundary width (HCA) the boundary
    itself is the halo; otherwise one small copy (CSA: 2 x 8 rows).
    """
    d_window = boundary_hidden.shape[0] // 2
    if boundary_hidden.shape[0] != 2 * d_window or d_comp > d_window:
        raise RuntimeError(
            f"DSV4_ZZ compressor halo: boundary rows {boundary_hidden.shape[0]} do not hold "
            f"two halos of {d_comp} rows."
        )
    if d_comp == d_window:
        return boundary_hidden
    tail_shape = tuple(boundary_hidden.shape[1:])
    halo = boundary_hidden.reshape((2, d_window) + tail_shape)[:, d_window - d_comp :]
    return halo.reshape((2 * d_comp,) + tail_shape)


def prepare_cp_compressor_hidden(
    hidden_local: torch.Tensor,
    boundary_hidden: torch.Tensor,
    cu_seqlens: torch.Tensor,
    compressor_layout,
    ratio: int,
) -> torch.Tensor:
    """Hidden-size compact compressor input matching ``compressor_layout``'s row order.

    The single-projection fallback (deferred wgrad, FSDP, GTP weights). Contiguous layouts
    call ``cp_utils.prepare_cp_compressor_input`` with the layout's own geometry, as
    before; head/tail layouts call :func:`prepare_cp_compressor_input_headtail`.
    """
    if getattr(compressor_layout, "headtail", None) is not None:
        hidden_compact, *_ = prepare_cp_compressor_input_headtail(
            hidden_local, boundary_hidden, cu_seqlens, compressor_layout.headtail, ratio
        )
        return hidden_compact
    from .cp_utils import prepare_cp_compressor_input

    hidden_compact, *_ = prepare_cp_compressor_input(
        hidden_local,
        boundary_hidden,
        cu_seqlens,
        compressor_layout.global_start,
        compressor_layout.cp_size,
        ratio,
    )
    return hidden_compact


# =============================================================================
# Final attention indices
# =============================================================================


def remap_window_ids_(idx: torch.Tensor, seg: int, d_window: int, seg_rows: int) -> torch.Tensor:
    """Map one segment's ``[b | local | ...]`` window ids into ``[bA | bB | segA | segB | ...]``.

    The per-segment call uses boundary rows ``[0, d)`` and local rows ``[d, d+C)``; compressed
    ids (already based at ``2d + 2C``) and ``-1`` pads are unchanged.
    """
    d, c = int(d_window), int(seg_rows)
    if seg == 0:
        return torch.where((idx >= d) & (idx < d + c), idx + d, idx)
    shift = torch.where(idx < d, d, d + c).to(idx.dtype)
    return torch.where((idx >= 0) & (idx < d + c), idx + shift, idx)


def build_attention_indices_headtail(
    cu_seqlens: torch.Tensor,
    layout: HeadTailCPLayout,
    d_window: int,
    window_size: int,
    ratio: int,
    compressed_width: int,
    compressed_topk: Optional[torch.Tensor] = None,
    cu_seqlens_compressed: Optional[torch.Tensor] = None,
    seq_to_rank_row: Optional[torch.Tensor] = None,
    for_indexer_loss: bool = False,
    compressed_rows: Optional[int] = None,
    cu_seqlens_unpadded: Optional[torch.Tensor] = None,
    output_alignment: int = 1,
):
    """Head/tail form of ``thd_layout_kernels.build_attention_indices``.

    One CuTe launch over both segments (virtual contiguous slices of C rows) with
    ``compressed_base = 2d + 2C`` and the physical ``seq_to_rank_row``. Window ids are
    written directly in the head/tail local KV layout ``[bA | bB | segA | segB]``
    (the kernel's two-segment mode), so no remap or row concatenation follows.
    """
    from .thd_layout_kernels import build_attention_indices

    c = layout.seg_rows
    d = int(d_window)
    return build_attention_indices(
        cu_seqlens,
        layout.start_a,
        2 * c,
        d,
        window_size,
        ratio,
        compressed_width,
        compressed_topk,
        cu_seqlens_compressed=cu_seqlens_compressed,
        seq_to_rank_row=seq_to_rank_row,
        for_indexer_loss=for_indexer_loss,
        compressed_base=2 * d + 2 * c,
        compressed_rows=compressed_rows,
        cu_seqlens_unpadded=cu_seqlens_unpadded,
        output_alignment=output_alignment,
        headtail_start_b=layout.start_b,
        headtail_seg_rows=c,
    )


# =============================================================================
# Indexer top-k (one call per segment)
# =============================================================================


def compute_indexer_topk_headtail(
    attn,
    layout: HeadTailCPLayout,
    q_indexer: torch.Tensor,
    weights_indexer: torch.Tensor,
    k_indexer_rank_major: torch.Tensor,
    seq_to_rank_row: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_compressed: torch.Tensor,
    ratio: int,
    max_seqlen_q: int,
    return_softmax_if_fused: bool,
):
    """Per-segment contiguous top-k (head rows at startA, tail rows at startB).

    Returns ``(compressed_topk [2C, topk], logical_layout_of_A, compact_predict or None,
    k_indexer_seq_major or None)``. Each top-k entry is a logical compressed id within the
    query's sequence, exactly as the contiguous path.
    """
    from . import cp_utils

    indexer = attn.indexer
    c = layout.seg_rows
    seq_major_k_rows = seq_to_rank_row.shape[0]
    use_fused = attn.use_fused_kernels
    return_softmax = use_fused and return_softmax_if_fused
    topk_max_q, topk_max_kv = cp_utils.cp_indexer_topk_max_seqlens(max_seqlen_q, c, ratio)
    k_seq_major = None
    if not use_fused:
        k_seq_major = torch.index_select(k_indexer_rank_major, 0, seq_to_rank_row.clamp_min(0))
    topks, predicts, layouts = [], [], []
    for seg, (_, start, off) in enumerate(layout.segments()):
        q_seg = q_indexer[off : off + c]
        w_seg = weights_indexer[off : off + c]
        logical = cp_utils.build_cp_indexer_layout(
            cu_seqlens, cu_seqlens_compressed, start, c, seq_major_k_rows
        )
        topk_layout = logical
        workspace = None
        if use_fused:
            topk_layout, source_row_map = cp_utils.build_cp_compact_indexer_layout(
                logical, cu_seqlens_compressed, seq_major_k_rows, ratio
            )
            k_for_topk = cp_utils.pack_cp_compact_indexer_k_from_rank_major(
                k_indexer_rank_major, seq_to_rank_row, source_row_map
            )
            workspace = attn._get_thd_compact_indexer_workspace(
                q_seg,
                k_for_topk,
                topk=indexer.index_topk,
                ratio=ratio,
                cu_seqlens_q=topk_layout[0],
                cu_seqlens_k=topk_layout[1],
                max_seqlen_q=topk_max_q,
                max_seqlen_k=topk_max_kv + 2,
                q_causal_offsets=topk_layout[2],
                return_softmax=return_softmax,
                workspace_slot="zz_head" if seg == 0 else "zz_tail",
            )
        else:
            k_for_topk = k_seq_major
        topk, logical_out, predict = cp_utils.compute_cp_indexer_topk(
            q_seg,
            w_seg,
            k_for_topk,
            cu_seqlens,
            cu_seqlens_compressed,
            start,
            ratio,
            indexer.index_topk,
            indexer.softmax_scale,
            max_seqlen_q=topk_max_q,
            max_seqlen_kv=topk_max_kv,
            use_fused=use_fused,
            deterministic=attn.config.deterministic_mode,
            precision=attn.config.dsa_indexer_precision,
            compact_workspace=workspace,
            return_softmax=return_softmax,
            indexer_layout=topk_layout,
            logical_indexer_layout=logical,
        )
        topks.append(topk)
        predicts.append(predict)
        layouts.append(logical_out)
    if topks[0] is None:
        return None, None, None, k_seq_major
    compressed_topk = torch.cat(topks)
    compact_predict = None if predicts[0] is None else torch.cat(predicts)
    return compressed_topk, layouts[0], compact_predict, k_seq_major
