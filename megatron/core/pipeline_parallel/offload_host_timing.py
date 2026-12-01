# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Host (CPU) time spent in fine-grained activation offload hooks (diagnostic, env-gated).

``DSV4_OFFLOAD_HOST_TIMING=1`` wraps the offload hook methods of ``ChunkOffloadHandler`` and
``PipelineOffloadManager`` with ``time.perf_counter`` and, at the offload manager's reset (the
end of every training step), prints per rank the host time of the step's hooks:
``total`` counts only outermost hook calls (nested hooks are not double counted), and each
method's own line is inclusive. ``DSV4_OFFLOAD_HOST_TIMING_STEPS`` (default ``"10-11"``) picks
the resets (counted from 1) to print. Host time matters when the schedule is host-bound (eager
pipeline-parallel runs): it adds to the step if the GPU waits on the host. No GPU work, no
synchronization. Off (default): nothing is wrapped.
"""

import functools
import os
import time
from collections import defaultdict

ENV = "DSV4_OFFLOAD_HOST_TIMING"
ENV_STEPS = "DSV4_OFFLOAD_HOST_TIMING_STEPS"

_HANDLER_METHODS = (
    "tensor_push",
    "tensor_pop",
    "on_group_start_forward",
    "on_group_commit_forward",
    "on_group_start_backward",
    "on_group_commit_backward",
    "bulk_offload_group",
    "bulk_reload_group",
    "bulk_reload",
)
_MANAGER_METHODS = (
    "on_save_for_backward",
    "on_get_saved_tensor",
    "pop_forward_chunk",
    "pop_backward_chunk",
    "__enter__",
    "__exit__",
)

_state = {"installed": False, "depth": 0, "total": 0.0, "calls": 0, "resets": 0}
_inclusive = defaultdict(float)
_counts = defaultdict(int)


def enabled() -> bool:
    """Whether DSV4_OFFLOAD_HOST_TIMING=1."""
    return os.environ.get(ENV, "0") == "1"


def _parse_steps(text):
    steps = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            steps.update(range(int(lo), int(hi) + 1))
        else:
            steps.add(int(part))
    return steps


def _wrap(cls, name):
    original = getattr(cls, name)
    label = f"{cls.__name__}.{name}"

    @functools.wraps(original)
    def timed(*args, **kwargs):
        outer = _state["depth"] == 0
        _state["depth"] += 1
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            _state["depth"] -= 1
            _inclusive[label] += elapsed
            _counts[label] += 1
            if outer:
                _state["total"] += elapsed
                _state["calls"] += 1

    timed._offload_host_timing_original = original
    setattr(cls, name, timed)


def install(handler_cls, manager_cls) -> None:
    """Wrap the hook methods once per process (no-op when disabled or already installed)."""
    if _state["installed"] or not enabled():
        return
    _state["installed"] = True
    for name in _HANDLER_METHODS:
        if hasattr(handler_cls, name):
            _wrap(handler_cls, name)
    for name in _MANAGER_METHODS:
        if hasattr(manager_cls, name):
            _wrap(manager_cls, name)


def on_reset(rank: int) -> None:
    """End of a step: print the selected steps' totals, then start a new step."""
    if not _state["installed"]:
        return
    _state["resets"] += 1
    step = _state["resets"]
    if step in _parse_steps(os.environ.get(ENV_STEPS, "10-11")):
        top = sorted(_inclusive.items(), key=lambda kv: kv[1], reverse=True)
        detail = ", ".join(f"{k.split('.', 1)[1]} {v * 1e3:.1f} ms/{_counts[k]}" for k, v in top)
        print(
            f"[DSV4_OFFLOAD_HOST_TIMING] rank {rank} reset {step}: offload hooks "
            f"{_state['total'] * 1e3:.1f} ms host in {_state['calls']} outer calls; {detail}",
            flush=True,
        )
    _state["total"] = 0.0
    _state["calls"] = 0
    _inclusive.clear()
    _counts.clear()
