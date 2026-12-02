# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Low-overhead CUDA-event timeline of the optimizer window (diagnostic, env-gated).

Covers what ``DSV4_PP_TIMELINE`` does not: from the outer ``ChainedOptimizer.step`` to the start
of the next pipeline schedule (Bridge post-step all-reduces, ``zero_grad_buffer`` with the
DSV4_MUONR gather wait and copy-back, the MXFP8 param copy).

Environment
-----------
``DSV4_OPT_TIMELINE=<dir>``
    Enable and write ``<dir>/rank{global_rank}_opt{n}.json`` per recorded window.
``DSV4_OPT_TIMELINE_STEPS="a-b"``
    Optimizer steps to record (inclusive, default ``"16-17"``). ``n`` counts outer
    ``ChainedOptimizer.step`` calls in this process, starting at 1 (= logged iteration for a
    run started from scratch).

Rows
----
Each :func:`mark` records a CUDA event on the current stream plus the host
``perf_counter_ns`` just before the record. GPU times ``t_ms`` are relative to the first row
(``opt_start``; its GPU time is when the compute stream finished the schedule's work). Host times
``h_ms`` are relative to the host time of that same row. No host synchronization is added: the
window already contains host syncs (the grad-norm ``.item()`` calls); rows right after them let
the analyzer align the two clocks (``t >= h - offset`` for every row).

``gather_done`` is recorded on a side stream made to wait on the last DSV4_MUONR dense
all-gather work handle (NCCL completes in order per communicator), so it gives the gather's
completion time without stalling the compute stream.

Overhead: one ``Event.record`` + ``perf_counter_ns`` + small dict per row (~40 rows), events from
a pool created at the window start (``cudaEventCreate`` x 96, well under 1 ms host). Results are
read lazily at the next optimizer step (``Event.synchronize`` on events that completed long
before), so no sync is added in the timed window. Unrecorded steps pay one environment lookup.
Nothing is recorded during CUDA graph capture.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional

import torch

ENV_DIR = "DSV4_OPT_TIMELINE"
ENV_STEPS = "DSV4_OPT_TIMELINE_STEPS"
DEFAULT_STEPS = "16-17"
_POOL = 96

_steps_seen = 0
_active: Optional["_Window"] = None  # window currently being recorded
_pending: Optional["_Window"] = None  # recorded window waiting to be read and written
_side_stream = None


def _parse_steps(spec: str) -> set:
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


def _global_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


class _Window:
    def __init__(self, out_dir: str, step: int):
        self.out_dir = out_dir
        self.step = step
        self.rows: List[Dict[str, Any]] = []
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(_POOL)]
        self.used = 0
        self.fallbacks = 0
        self.host_t0_ns = time.time_ns()
        self.h0 = time.perf_counter_ns()
        self.pp_rank = None
        self.closed = False

    def take(self):
        if self.used < len(self.events):
            ev = self.events[self.used]
        else:
            ev = torch.cuda.Event(enable_timing=True)
            self.events.append(ev)
            self.fallbacks += 1
        self.used += 1
        return ev

    def mark(self, name: str, stream=None, **extra) -> None:
        h = time.perf_counter_ns()
        ev = self.take()
        if stream is None:
            ev.record()
        else:
            ev.record(stream)
        row = {"name": name, "h_ns": h - self.h0, "_ev": ev}
        if extra:
            row.update(extra)
        self.rows.append(row)

    def write(self) -> Optional[str]:
        if not self.rows:
            return None
        origin = self.rows[0]["_ev"]
        for r in self.rows:
            r["_ev"].synchronize()
        out = []
        for r in self.rows:
            ev = r.pop("_ev")
            r["t_ms"] = origin.elapsed_time(ev)
            r["h_ms"] = r.pop("h_ns") / 1e6
            out.append(r)
        os.makedirs(self.out_dir, exist_ok=True)
        rank = _global_rank()
        path = os.path.join(self.out_dir, f"rank{rank}_opt{self.step}.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(
                {
                    "version": 1,
                    "step": self.step,
                    "global_rank": rank,
                    "pp_rank": self.pp_rank,
                    "host_t0_ns": self.host_t0_ns,
                    "event_pool_fallbacks": self.fallbacks,
                    "rows": out,
                },
                f,
            )
        os.replace(tmp, path)
        return path


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def begin_step() -> None:
    """Call at the start of the outer optimizer step. Writes any finished window first."""
    global _steps_seen, _active, _pending
    out_dir = os.environ.get(ENV_DIR)
    if not out_dir or _capturing():
        return
    if _pending is not None:
        _pending.write()
        _pending = None
    if _active is not None:
        # The previous window never saw a schedule start (e.g. last step); close it here.
        _active.mark("window_end_at_next_step")
        _active.write()
        _active = None
    _steps_seen += 1
    if _steps_seen not in _parse_steps(os.environ.get(ENV_STEPS, DEFAULT_STEPS)):
        return
    _active = _Window(out_dir, _steps_seen)
    _active.mark("opt_start")


def mark(name: str, **extra) -> None:
    """Record a row on the current stream if a window is being recorded."""
    if _active is not None and not _capturing():
        _active.mark(name, **extra)


def active() -> bool:
    return _active is not None


def mark_after_work(name: str, work) -> None:
    """Record ``name`` on a side stream once ``work`` (an async collective handle) completes."""
    global _side_stream
    if _active is None or work is None or _capturing():
        return
    if _side_stream is None:
        _side_stream = torch.cuda.Stream()
    with torch.cuda.stream(_side_stream):
        work.wait()
        _active.mark(name, stream=_side_stream)


def on_schedule_start(pp_rank=None) -> None:
    """Close the current window at the start of the next training schedule."""
    global _active, _pending
    if _active is None or _capturing():
        return
    _active.pp_rank = pp_rank
    _active.mark("sched_start")
    _pending, _active = _active, None


def flush() -> None:
    """Write a finished window (also safe to call at exit)."""
    global _pending
    if _pending is not None:
        _pending.write()
        _pending = None
