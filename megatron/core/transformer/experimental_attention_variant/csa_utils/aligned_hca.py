# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dispatch for cuDNN's aligned HCA backward."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch
from torch import Tensor

from megatron.core.packed_seq_params import PackedSeqParams


@lru_cache(maxsize=1)
def _get_aligned_hca_backward():
    """Load the optional API only for eligible calls."""
    try:
        from cudnn import AlignedHCABackward, aligned_hca_backward_wrapper
    except ImportError as exc:
        raise ImportError(
            "hca_aligned_backward requires cuDNN Frontend with "
            "aligned_hca_backward_wrapper (NVIDIA/cudnn-frontend#1198)."
        ) from exc
    return AlignedHCABackward, aligned_hca_backward_wrapper


def prepare_aligned_hca_metadata(packed_seq_params: PackedSeqParams) -> None:
    """Refresh the eager packing verdict once per microbatch, before model execution."""
    packed_seq_params._aligned_hca_sequence = None
    cu = packed_seq_params.cu_seqlens_q_padded
    if cu is None:
        cu = packed_seq_params.cu_seqlens_q
    sequence_length = packed_seq_params.max_seqlen_q
    if (
        packed_seq_params.qkv_format != "thd"
        or cu is None
        or cu.ndim != 1
        or cu.numel() < 2
        or not isinstance(sequence_length, int)
        or cu.is_inference()
        or (cu.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        return
    single_sequence = ((cu[0] == 0) & (cu[1:] == sequence_length).all()).item()
    packed_seq_params._aligned_hca_sequence = (cu, cu._version, sequence_length, single_sequence)


def _is_single_sequence(
    packed_seq_params: PackedSeqParams, cu: Tensor, sequence_length: int
) -> bool:
    """Reuse prepared metadata only while its tensor and contents are unchanged."""
    prepared = getattr(packed_seq_params, "_aligned_hca_sequence", None)
    if (
        prepared is not None
        and prepared[0] is cu
        and not cu.is_inference()
        and prepared[1] == cu._version
        and prepared[2] == sequence_length
    ):
        return prepared[3]
    return ((cu[0] == 0) & (cu[1:] == sequence_length).all()).item()


def aligned_hca_cp_rank(
    query: Tensor,
    kv: Tensor,
    packed_seq_params: PackedSeqParams,
    cp_group: torch.distributed.ProcessGroup,
    *,
    window_size: int,
    compress_ratio: int,
    boundary_rows: int,
) -> Optional[int]:
    """Select a single-sequence aligned layout supported by cuDNN."""
    if query.ndim != 3:
        return None
    local_tokens, cp_size = query.shape[0], cp_group.size()
    sequence_length = local_tokens * cp_size
    compressed_rows = cp_size * (local_tokens // 128 + 1)
    if (
        cp_size not in (4, 8, 16)
        or not 8192 <= sequence_length <= 131072
        or local_tokens % 128 != 0
        or packed_seq_params.qkv_format != "thd"
        or packed_seq_params.cp_partition_mode != "contiguous"
        or packed_seq_params.max_seqlen_q != sequence_length
        or window_size != 128
        or compress_ratio != 128
        or boundary_rows != 128
        or tuple(query.shape[1:]) != (128, 512)
        or tuple(kv.shape) != (local_tokens + 128 + compressed_rows, 512)
        or query.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or not query.is_cuda
        or kv.device != query.device
    ):
        return None
    cu = packed_seq_params.cu_seqlens_q_padded
    if cu is None:
        cu = packed_seq_params.cu_seqlens_q
    if cu is None or cu.ndim != 1 or cu.numel() < 2 or cu.device != query.device:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing and not _is_single_sequence(packed_seq_params, cu, sequence_length):
        return None
    api, _ = _get_aligned_hca_backward()
    if not api.supports_configuration(local_tokens, cp_size, query.device):
        return None
    if capturing:
        # Recheck device metadata on every replay, including reused input buffers.
        torch._assert_async(
            (cu[0] == 0) & (cu[1:] == sequence_length).all(),
            "hca_aligned_backward CUDA graphs require one aligned padded sequence; "
            "disable the flag for changing pack boundaries.",
        )
    return cp_group.rank()


@dataclass(frozen=True)
class HeadTailHCADesc:
    """DSV4_ZZ head/tail aligned-HCA geometry for one CP rank.

    The rank's queries are two virtual contiguous CP-2N slices (``v_a = r``,
    ``v_b = 2N-1-r``) of ``seg_rows`` rows each. Local KV is
    ``[bA | bB | segA | segB | compressed]`` with ``boundary_rows`` rows per boundary and
    compressed rows in physical ``[pA | pB]`` rank-major order, ``c_cap`` slots per
    segment.
    """

    cp_size: int
    cp_rank: int
    seg_rows: int
    boundary_rows: int = 128

    @property
    def virtual_cp_size(self) -> int:
        return 2 * self.cp_size

    @property
    def c_cap(self) -> int:
        return self.seg_rows // 128 + 1

    def segments(self):
        """``((virtual_rank, local_row_offset), ...)`` for segments A and B."""
        n, r = self.cp_size, self.cp_rank
        return ((r, 0), (2 * n - 1 - r, self.seg_rows))


_HEADTAIL_LOGGED = set()


def aligned_hca_headtail_desc(
    query: Tensor,
    kv: Tensor,
    packed_seq_params: PackedSeqParams,
    cp_group: torch.distributed.ProcessGroup,
    *,
    window_size: int,
    compress_ratio: int,
    boundary_rows: int,
) -> Optional[HeadTailHCADesc]:
    """Head/tail (DSV4_ZZ) form of :func:`aligned_hca_cp_rank`.

    ``boundary_rows`` is the total boundary row count ``[bA | bB]`` (2 * 128). Returns a
    descriptor for two aligned calls with ``(cp_rank = v, local_tokens = C,
    cp_size = 2N)``, or None when the layout is not supported.
    """
    if query.ndim != 3:
        return None
    local_tokens, cp_size = query.shape[0], cp_group.size()
    seg_rows = local_tokens // 2
    virtual_cp = 2 * cp_size
    sequence_length = local_tokens * cp_size
    c_cap = seg_rows // 128 + 1
    if (
        local_tokens % 2 != 0
        or virtual_cp not in (4, 8, 16, 32)
        or not 8192 <= sequence_length <= 131072
        or seg_rows % 128 != 0
        or packed_seq_params.qkv_format != "thd"
        or packed_seq_params.cp_partition_mode != "headtail"
        or packed_seq_params.max_seqlen_q != sequence_length
        or window_size != 128
        or compress_ratio != 128
        or boundary_rows != 256
        or tuple(query.shape[1:]) != (128, 512)
        or tuple(kv.shape) != (256 + local_tokens + 2 * cp_size * c_cap, 512)
        or query.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or not query.is_cuda
        or kv.device != query.device
    ):
        return None
    cu = packed_seq_params.cu_seqlens_q_padded
    if cu is None:
        cu = packed_seq_params.cu_seqlens_q
    if cu is None or cu.ndim != 1 or cu.numel() < 2 or cu.device != query.device:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing and not _is_single_sequence(packed_seq_params, cu, sequence_length):
        return None
    api, _ = _get_aligned_hca_backward()
    if not api.supports_configuration(seg_rows, virtual_cp, query.device):
        return None
    if capturing:
        torch._assert_async(
            (cu[0] == 0) & (cu[1:] == sequence_length).all(),
            "hca_aligned_backward CUDA graphs require one aligned padded sequence; "
            "disable the flag for changing pack boundaries.",
        )
    desc = HeadTailHCADesc(cp_size, cp_group.rank(), seg_rows)
    if "active" not in _HEADTAIL_LOGGED:
        _HEADTAIL_LOGGED.add("active")
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        print(
            f"[DSV4_ZZ] rank {rank}: aligned HCA backward active for both head/tail segments "
            f"(virtual ranks {desc.segments()[0][0]} and {desc.segments()[1][0]} of "
            f"{virtual_cp}, local_tokens={seg_rows})",
            flush=True,
        )
    return desc


_HEADTAIL_ORDER_CACHE = {}


def _headtail_block_order(cp_size: int, device) -> Tensor:
    """Physical compressed block of each virtual rank v: 2v (v < N) or 2(2N-1-v)+1."""
    key = (cp_size, device)
    order = _HEADTAIL_ORDER_CACHE.get(key)
    if order is None:
        n = cp_size
        order = torch.tensor(
            [2 * v if v < n else 2 * (2 * n - 1 - v) + 1 for v in range(2 * n)],
            dtype=torch.long,
            device=device,
        )
        _HEADTAIL_ORDER_CACHE[key] = order
    return order


def aligned_hca_backward_headtail(
    q: Tensor,
    kv: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    attn_sink: Tensor,
    *,
    desc: HeadTailHCADesc,
    softmax_scale: float,
    out_rot: Optional[Tensor] = None,
    dout_rot: Optional[Tensor] = None,
):
    """Aligned HCA backward for the head/tail layout: one stock aligned call per segment.

    Segment s (virtual rank v) sees ``[b_s | seg_s | compressed in virtual order]``, which
    is exactly the contiguous CP-2N geometry of virtual rank v, so the cuDNN-FE kernels run
    unchanged. Segments never attend to each other's local rows (causal), so the two calls
    decompose the backward exactly; their compressed-KV gradients are summed in FP32 and
    written back in physical order. With ``out_rot``/``dout_rot`` (X10) each call uses the
    rotated-delta plan.
    """
    n, c, d = desc.cp_size, desc.seg_rows, desc.boundary_rows
    v_cp = desc.virtual_cp_size
    cap = desc.c_cap
    width = kv.shape[-1]
    q, kv, out, dout, lse = (t.contiguous() for t in (q, kv, out, dout, lse))
    comp_base = 2 * d + 2 * c
    order = _headtail_block_order(n, kv.device)
    comp_virtual = kv[comp_base:].view(2 * n, cap, width).index_select(0, order)
    comp_virtual = comp_virtual.view(v_cp * cap, width)
    dq = torch.empty_like(q)
    dkv = torch.empty_like(kv)
    dcomp_virtual = None
    d_sink = None
    for seg, (v, off) in enumerate(desc.segments()):
        kv_s = torch.cat((kv[seg * d : (seg + 1) * d], kv[2 * d + off : 2 * d + off + c], comp_virtual))
        rows = slice(off, off + c)
        # dq rows are written in place (contiguous row slices of one dq buffer).
        if out_rot is not None:
            result = aligned_hca_backward_rotated_delta(
                q[rows],
                kv_s,
                out_rot[rows],
                dout_rot[rows],
                dout[rows],
                lse[rows],
                attn_sink,
                cp_rank=v,
                softmax_scale=softmax_scale,
                cp_size=v_cp,
                dq=dq[rows],
            )
        else:
            _, backward = _get_aligned_hca_backward()
            result = backward(
                q[rows],
                kv_s,
                out[rows],
                dout[rows],
                lse[rows],
                attn_sink.contiguous(),
                cp_rank=v,
                softmax_scale=softmax_scale,
                cp_size=v_cp,
                dq=dq[rows],
            )
        if result["dq"].data_ptr() != dq[rows].data_ptr():
            dq[rows].copy_(result["dq"])
        dkv_s = result["dkv"]
        dkv[seg * d : (seg + 1) * d].copy_(dkv_s[:d])
        dkv[2 * d + off : 2 * d + off + c].copy_(dkv_s[d : d + c])
        part = dkv_s[d + c :].float()
        dcomp_virtual = part if dcomp_virtual is None else dcomp_virtual.add_(part)
        d_sink = result["d_sink"] if d_sink is None else d_sink + result["d_sink"]
    dkv[comp_base:].view(2 * n, cap, width).index_copy_(
        0, order, dcomp_virtual.view(v_cp, cap, width).to(dkv.dtype)
    )
    return {"dq": dq, "dkv": dkv, "d_sink": d_sink}


def aligned_hca_backward(
    q: Tensor,
    kv: Tensor,
    out: Tensor,
    dout: Tensor,
    lse: Tensor,
    attn_sink: Tensor,
    *,
    cp_rank: int,
    softmax_scale: float,
    cp_size: int = 16,
):
    """Normalize strides after output RoPE and invoke the optional cuDNN API."""
    _, backward = _get_aligned_hca_backward()
    return backward(
        q.contiguous(),
        kv.contiguous(),
        out.contiguous(),
        dout.contiguous(),
        lse.contiguous(),
        attn_sink.contiguous(),
        cp_rank=cp_rank,
        softmax_scale=softmax_scale,
        cp_size=cp_size,
    )


# ---------------------------------------------------------------------------
# X10 (opt-in, DSV4_X10=1): delta from the rotated (O, dO) pair.
#
# The cuDNN-FE plan's first launch, ``normalize``, is the only consumer of ``out``: it
# computes delta = rowsum(dO * O) (plus the sink partials). Output RoPE is an orthogonal,
# row-local rotation R, so rowsum(dO_true * O_true) = rowsum((R^T dO_rot) * O_true)
# = rowsum(dO_rot * (R O_true)) = rowsum(dO_rot * O_rot). Binding ``normalize`` to the
# rotated O saved by the forward and the rotated incoming dO therefore removes the O
# un-rotation. The score kernel (``do_desc``) and the dv GEMM still read the un-rotated dO.
# Kernels are unchanged; only normalize's (out, dout) launch arguments are rebound.
# ---------------------------------------------------------------------------

_ROTATED_DELTA_PLAN_CLS = None
_ROTATED_DELTA_PLANS = {}


def _rotated_delta_plan_cls():
    """Subclass the installed cuDNN-FE ``_HcaPlan`` once (import is lazy and optional)."""
    global _ROTATED_DELTA_PLAN_CLS
    if _ROTATED_DELTA_PLAN_CLS is not None:
        return _ROTATED_DELTA_PLAN_CLS
    import importlib

    from triton.runtime.jit import MockTensor

    api, _ = _get_aligned_hca_backward()
    package = api.__module__.rsplit(".", 1)[0]
    plan_mod = importlib.import_module(package + "._plan")
    base = plan_mod._HcaPlan

    class _RotatedDeltaHcaPlan(base):
        """Stock aligned-HCA plan whose ``normalize`` reads ``(out=O_rot, dout=dO_rot)``."""

        _dout_rot = None

        def _schedule(self):
            schedule = list(super()._schedule())
            kernel, grid, names, constants, options = schedule[0]
            if kernel is not plan_mod.normalize or tuple(names[:2]) != ("out", "dout"):
                raise RuntimeError(
                    "DSV4_X10: unexpected cuDNN-FE aligned HCA plan layout "
                    f"(first launch {getattr(kernel, '__name__', kernel)} {names})"
                )
            schedule[0] = (kernel, grid, ("out", "dout_rot") + tuple(names[2:]), constants, options)
            return tuple(schedule)

        def _descriptors(self, tensors):
            super()._descriptors(tensors)
            if "dout_rot" not in tensors:
                # compile() passes mock tensors; execute_rotated() passes the real dO_rot.
                tensors["dout_rot"] = (
                    MockTensor(torch.bfloat16) if self._dout_rot is None else self._dout_rot
                )

        def execute_rotated(
            self, q, kv, out_rot, dout_rot, dout, lse, sink, dq, dkv, d_sink, workspace, *, stream
        ):
            """``execute`` with ``out`` = rotated O and an extra rotated dO for ``normalize``."""
            if (
                dout_rot.shape != dout.shape
                or dout_rot.dtype != torch.bfloat16
                or dout_rot.device != self.device
                or not dout_rot.is_contiguous()
                or dout_rot.data_ptr() % 16
            ):
                raise ValueError("DSV4_X10: unsupported rotated dO metadata or pointer alignment")
            self._dout_rot = dout_rot
            try:
                return self.execute(
                    q, kv, out_rot, dout, lse, sink, dq, dkv, d_sink, workspace, stream=stream
                )
            finally:
                self._dout_rot = None

    _ROTATED_DELTA_PLAN_CLS = _RotatedDeltaHcaPlan
    return _ROTATED_DELTA_PLAN_CLS


def aligned_hca_backward_rotated_delta(
    q: Tensor,
    kv: Tensor,
    out_rot: Tensor,
    dout_rot: Tensor,
    dout: Tensor,
    lse: Tensor,
    attn_sink: Tensor,
    *,
    cp_rank: int,
    softmax_scale: float,
    cp_size: int = 16,
    dq: Optional[Tensor] = None,
):
    """Aligned HCA backward with delta from the rotated pair (X10, ``DSV4_X10=1``).

    ``out_rot``/``dout_rot`` are the forward's rotated O and the incoming rotated dO;
    ``dout`` is the un-rotated dO used by the score kernel and the dv GEMM. Plans are
    cached per host thread and signature like ``aligned_hca_backward_wrapper``; warm the
    call before CUDA graph capture.
    """
    import threading

    tensors = [
        t.contiguous() for t in (q, kv, out_rot, dout_rot, dout, lse, attn_sink)
    ]
    q, kv, out_rot, dout_rot, dout, lse, attn_sink = tensors
    # 32 is the DSV4_ZZ head/tail virtual CP size at CP16 (needs the bundle-4 overlay).
    if type(cp_size) is not int or cp_size not in (4, 8, 16, 32):
        raise ValueError("cp_size must be 4, 8, 16, or 32")
    if type(cp_rank) is not int or not 0 <= cp_rank < cp_size:
        raise ValueError("cp_rank must be an integer in [0, cp_size)")
    stream = torch.cuda.current_stream(q.device)
    key = (
        threading.get_ident(),
        cp_rank,
        cp_size,
        float(softmax_scale),
        q.shape[0],
        q.device,
    )
    plan = _ROTATED_DELTA_PLANS.get(key)
    if plan is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DSV4_X10: warm the aligned HCA backward before CUDA graph capture")
        plan = _rotated_delta_plan_cls()(cp_rank, softmax_scale, q.device, q.shape[0], cp_size)
        plan.compile()
        _ROTATED_DELTA_PLANS[key] = plan
    with torch.cuda.device(q.device):
        if dq is None:
            dq = torch.empty_like(q)
        dkv = torch.empty_like(kv)
        d_sink = torch.empty_like(attn_sink)
        workspace = torch.empty(plan.workspace_size, device=q.device, dtype=torch.uint8)
        result = plan.execute_rotated(
            q, kv, out_rot, dout_rot, dout, lse, attn_sink, dq, dkv, d_sink, workspace, stream=stream
        )
    return result
