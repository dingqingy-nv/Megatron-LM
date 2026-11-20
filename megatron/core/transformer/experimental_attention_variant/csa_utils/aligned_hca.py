# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Dispatch for cuDNN's aligned HCA backward."""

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
    if type(cp_size) is not int or cp_size not in (4, 8, 16):
        raise ValueError("cp_size must be 4, 8, or 16")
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
        dq = torch.empty_like(q)
        dkv = torch.empty_like(kv)
        d_sink = torch.empty_like(attn_sink)
        workspace = torch.empty(plan.workspace_size, device=q.device, dtype=torch.uint8)
        result = plan.execute_rotated(
            q, kv, out_rot, dout_rot, dout, lse, attn_sink, dq, dkv, d_sink, workspace, stream=stream
        )
    return result
