# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Low-overhead CUDA-event timeline of the interleaved pipeline schedule.

Enabled only through environment variables. When ``DSV4_PP_TIMELINE`` is unset the
schedule calls :func:`maybe_begin_step` once per step, it returns ``None``, and nothing
else runs.

Environment
-----------
``DSV4_PP_TIMELINE=<dir>``
    Enable recording and write one JSON file per rank and recorded step to
    ``<dir>/rank{global_rank}_iter{n}.json``.
``DSV4_PP_TIMELINE_STEPS="a-b"``
    Training iterations to record (inclusive, default ``"6-7"``). Comma lists such as
    ``"6,9-10"`` also work. ``n`` counts the training calls (``forward_only=False``) of
    ``forward_backward_pipelining_with_interleaving`` in this process, starting at 1. For a
    run started from scratch this is the logged iteration number. After a checkpoint resume
    it counts from the resumed start, not from the checkpoint iteration.

What is recorded (all on the current, i.e. compute, stream of the rank)
-----------------------------------------------------------------------
* ``step_start``: after one ``torch.cuda.synchronize()``. The host wall clock
  (``time.time_ns()``) is taken right after that sync, so the GPU timestamps of all ranks
  can be placed on a common host clock (NTP-level skew).
* ``F_start``/``F_end`` and ``B_start``/``B_end`` around every ``forward_step`` and
  ``backward_step`` call, with the virtual chunk id and microbatch id.
* ``p2p_issue`` just before a P2P call is issued and ``p2p_wait`` right after the schedule
  waits on its handle (that is where the compute stream may proceed past the transfer). For
  the blocking (non-overlapped) P2P path the wait is recorded right after the call returns.
  Each row carries the transfer kind (``send_next``, ``recv_prev``, ``send_prev``,
  ``recv_next``), a per-kind sequence number and the peer pipeline stage. The n-th
  ``send_next`` of stage s pairs with the n-th ``recv_prev`` of stage (s+1) mod PP, and the
  n-th ``send_prev`` of stage s with the n-th ``recv_next`` of stage (s-1) mod PP. For P2P
  rows, ``chunk``/``mb`` are those of the compute pass that started last on this rank.
* ``finalize_start``/``finalize_end`` around the schedule's embedding wgrad flush and
  ``config.finalize_model_grads_func`` call (DP grad sync finish, layernorm and embedding
  all-reduces).
* ``step_end`` when the schedule returns. The optimizer step runs after this in the training
  loop and is not covered.

Overhead
--------
During the step only ``Event.record()`` is called (no host syncs). A recorded step adds one
``torch.cuda.synchronize()`` at its start and one at its end, where all
``elapsed_time`` values are read and the file is written. Events are not recorded while
the current stream is capturing a CUDA graph. The combined 1F1B path
(``overlap_moe_expert_parallel_comm``) bypasses the forward/backward helpers and is not
timed. Unrecorded steps pay one environment lookup.

Analysis: ``python -m megatron.core.pipeline_parallel.pp_timeline_analyze <dir> --iter 6``.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional

import torch

ENV_DIR = "DSV4_PP_TIMELINE"
ENV_STEPS = "DSV4_PP_TIMELINE_STEPS"
DEFAULT_STEPS = "6-7"

# Training calls of the interleaved schedule seen while recording was enabled.
_train_calls = 0

_P2P_PEER_OFFSET = {"send_next": 1, "recv_next": 1, "send_prev": -1, "recv_prev": -1}


def parse_steps(spec: str) -> set:
    """Parse ``"6-7"``, ``"6"`` or ``"6,9-10"`` into a set of iteration numbers."""
    steps = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            steps.update(range(int(lo), int(hi) + 1))
        else:
            steps.add(int(part))
    return steps


# Indirections so CPU tests can substitute fake events.
def _new_event():
    return torch.cuda.Event(enable_timing=True)


def _synchronize():
    torch.cuda.synchronize()


def _is_capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _global_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _group_rank_size(group):
    try:
        return group.rank(), group.size()
    except Exception:  # pylint: disable=broad-except
        return None, None


class _TimedWork:
    """Wraps a P2P handle and records an event after the first ``wait()``."""

    def __init__(self, work, timeline, kind, seq):
        self._work = work
        self._timeline = timeline
        self._kind = kind
        self._seq = seq
        self._waited = False

    def wait(self, *args, **kwargs):
        """Wait on the wrapped handle, then record the wait point once."""
        result = self._work.wait(*args, **kwargs)
        if not self._waited:
            self._waited = True
            self._timeline._p2p_row("p2p_wait", self._kind, self._seq)
        return result

    def __getattr__(self, name):
        return getattr(self._work, name)


class _TimedCommunicator:
    """Delegates to a P2P communicator and times the calls the interleaved schedule makes."""

    def __init__(self, comm, timeline):
        self._comm = comm
        self._timeline = timeline

    def __getattr__(self, name):
        return getattr(self._comm, name)

    def recv_forward(self, tensor_shapes, is_first_stage):
        """Blocking receive from the previous stage."""
        kinds = [] if is_first_stage else ["recv_prev"]
        return self._timeline._timed_call(
            self._comm.recv_forward, kinds, False, tensor_shapes, is_first_stage
        )

    def recv_backward(self, tensor_shapes, is_last_stage):
        """Blocking receive from the next stage."""
        kinds = [] if is_last_stage else ["recv_next"]
        return self._timeline._timed_call(
            self._comm.recv_backward, kinds, False, tensor_shapes, is_last_stage
        )

    def send_forward_recv_forward(
        self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm=False
    ):
        """Forward send to the next stage and receive from the previous stage."""
        kinds = []
        if output_tensor is not None:
            kinds.append("send_next")
        if recv_prev:
            kinds.append("recv_prev")
        return self._timeline._timed_call(
            self._comm.send_forward_recv_forward,
            kinds,
            overlap_p2p_comm,
            output_tensor,
            recv_prev,
            tensor_shape,
            overlap_p2p_comm=overlap_p2p_comm,
        )

    def send_backward_recv_backward(
        self, input_tensor_grad, recv_next, tensor_shape, overlap_p2p_comm=False
    ):
        """Backward send to the previous stage and receive from the next stage."""
        kinds = []
        if input_tensor_grad is not None:
            kinds.append("send_prev")
        if recv_next:
            kinds.append("recv_next")
        return self._timeline._timed_call(
            self._comm.send_backward_recv_backward,
            kinds,
            overlap_p2p_comm,
            input_tensor_grad,
            recv_next,
            tensor_shape,
            overlap_p2p_comm=overlap_p2p_comm,
        )

    def send_forward_backward_recv_forward_backward(
        self, output_tensor, input_tensor_grad, recv_prev, recv_next, tensor_shape
    ):
        """Blocking exchange with both neighbours."""
        kinds = []
        if output_tensor is not None:
            kinds.append("send_next")
        if input_tensor_grad is not None:
            kinds.append("send_prev")
        if recv_prev:
            kinds.append("recv_prev")
        if recv_next:
            kinds.append("recv_next")
        return self._timeline._timed_call(
            self._comm.send_forward_backward_recv_forward_backward,
            kinds,
            False,
            output_tensor,
            input_tensor_grad,
            recv_prev,
            recv_next,
            tensor_shape,
        )


class PPTimeline:
    """Records CUDA events for one training step of one rank."""

    def __init__(self, out_dir: str, iteration: int, info: Dict[str, Any]):
        self.out_dir = out_dir
        self.iteration = iteration
        self.info = info
        self._rows: List[Dict[str, Any]] = []
        self._events: List[Any] = []
        self._seq = {k: 0 for k in _P2P_PEER_OFFSET}
        self._ctx_chunk = None
        self._ctx_mb = None
        self.pp_rank = info.get("pp_rank") or 0
        self.pp_size = info.get("pp_size") or 1

        _synchronize()
        self.host_t0_ns = time.time_ns()
        self._start = _new_event()
        self._start.record()

    # -- recording --------------------------------------------------------------------
    def _record(self, row: Dict[str, Any], event=None) -> None:
        if event is None:
            if _is_capturing():
                return
            event = _new_event()
            event.record()
        self._rows.append(row)
        self._events.append(event)

    def mark(self, name: str, kind: str, chunk=None, mb=None) -> None:
        """Record a schedule boundary (``F_start``, ``B_end``, ``finalize_start``, ...)."""
        if name in ("F_start", "B_start"):
            self._ctx_chunk, self._ctx_mb = chunk, mb
        self._record({"name": name, "kind": kind, "chunk": chunk, "mb": mb})

    def _p2p_row(self, name, kind, seq, event=None):
        peer = (self.pp_rank + _P2P_PEER_OFFSET[kind]) % self.pp_size
        self._record(
            {
                "name": name,
                "kind": kind,
                "chunk": self._ctx_chunk,
                "mb": self._ctx_mb,
                "seq": seq,
                "peer": peer,
            },
            event,
        )

    def _timed_call(self, fn, kinds, overlap, *args, **kwargs):
        if _is_capturing():
            return fn(*args, **kwargs)
        issue = _new_event()
        issue.record()
        result = fn(*args, **kwargs)
        if overlap:
            handles = result[1] if isinstance(result, tuple) and len(result) == 2 else None
            if isinstance(handles, dict):
                # The handles say which transfers were actually issued.
                for kind in list(handles.keys()):
                    if kind not in self._seq:
                        continue
                    seq = self._seq[kind]
                    self._seq[kind] += 1
                    self._p2p_row("p2p_issue", kind, seq, issue)
                    handles[kind] = _TimedWork(handles[kind], self, kind, seq)
            return result
        done = _new_event()
        done.record()
        for kind in kinds:
            seq = self._seq[kind]
            self._seq[kind] += 1
            self._p2p_row("p2p_issue", kind, seq, issue)
            self._p2p_row("p2p_wait", kind, seq, done)
        return result

    def wrap_communicator(self, comm):
        """Return a communicator that times the P2P calls of the interleaved schedule."""
        return _TimedCommunicator(comm, self)

    # -- readback ---------------------------------------------------------------------
    def finish(self) -> Optional[str]:
        """Record step end, synchronize once, and write this rank's JSON. Returns its path."""
        self.mark("step_end", "step")
        _synchronize()
        host_t1_ns = time.time_ns()
        times = {}
        rows = [{"name": "step_start", "kind": "step", "chunk": None, "mb": None, "t_ms": 0.0}]
        for row, event in zip(self._rows, self._events):
            key = id(event)
            if key not in times:
                times[key] = float(self._start.elapsed_time(event))
            rows.append(dict(row, t_ms=times[key]))
        payload = {
            "version": 1,
            "iteration": self.iteration,
            "host_t0_ns": self.host_t0_ns,
            "host_t1_ns": host_t1_ns,
            "rank_info": self.info,
            "events": rows,
        }
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(
            self.out_dir, f"rank{self.info['global_rank']}_iter{self.iteration}.json"
        )
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
        return path


def maybe_begin_step(
    p2p_communicator, pg_collection, config, num_microbatches, num_model_chunks, forward_only
) -> Optional[PPTimeline]:
    """Start recording this step if enabled and selected, else return ``None``."""
    out_dir = os.environ.get(ENV_DIR)
    if not out_dir or forward_only:
        return None
    global _train_calls
    _train_calls += 1
    if _train_calls not in parse_steps(os.environ.get(ENV_STEPS, DEFAULT_STEPS)):
        return None

    pp_rank, pp_size = _group_rank_size(p2p_communicator.pp_group)
    info: Dict[str, Any] = {
        "global_rank": _global_rank(),
        "pp_rank": pp_rank,
        "pp_size": pp_size,
        "vp_size": num_model_chunks,
        "num_microbatches": num_microbatches,
        "microbatch_group_size_per_vp_stage": getattr(
            config, "microbatch_group_size_per_vp_stage", None
        ),
        "overlap_p2p_comm": getattr(config, "overlap_p2p_comm", None),
        "overlap_p2p_comm_warmup_flush": getattr(config, "overlap_p2p_comm_warmup_flush", None),
        "defer_pipeline_output_deallocation": getattr(
            config, "defer_pipeline_output_deallocation", None
        ),
    }
    for name in ("tp", "cp", "dp", "dp_cp", "ep", "expt_dp"):
        group = getattr(pg_collection, name, None) if pg_collection is not None else None
        rank, size = _group_rank_size(group) if group is not None else (None, None)
        info[f"{name}_rank"], info[f"{name}_size"] = rank, size
    return PPTimeline(out_dir, _train_calls, info)
