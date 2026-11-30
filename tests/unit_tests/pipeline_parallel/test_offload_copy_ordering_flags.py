# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU logic tests of the fine-grained offload copy-ordering switches.

DSV4_OFFLOAD_PRECISE_RELOAD, DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH and DSV4_OFFLOAD_SEPARATE_STREAMS
only change which stream or event a captured copy waits on, where it is issued, and which slot
a backward graph reloads. Those decisions are host-side bookkeeping, checked here with recording
stand-ins for streams and chunks (no GPU). The numerical (bitwise) check with slowed-down copies
is tests/unit_tests/models/test_hybrid_mhc_split_attention_offload.py.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.extensions.te_cuda_graphs import (
    TECudaGraphBackwardReloadSyncFunction,
    TECudaGraphOffloadingInterface,
)
from megatron.core.pipeline_parallel import fine_grained_activation_offload as off_module
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    ChunkOffloadHandler,
    OffloadTensorGroup,
    PipelineOffloadManager,
    _DeferredGroupOffload,
)


class _Stream:
    """Records wait_stream/wait_event calls in a shared log."""

    def __init__(self, name, log):
        self.name = name
        self.log = log

    def wait_stream(self, other):
        self.log.append((self.name, "wait_stream", other.name))

    def wait_event(self, event):
        self.log.append((self.name, "wait_event", event))

    def record_event(self, event):
        self.log.append((self.name, "record_event", event))

    def __repr__(self):
        return f"_Stream({self.name})"


def _group(name, capture_unit=None):
    group = OffloadTensorGroup.__new__(OffloadTensorGroup)
    group._name = name
    group._tensors = {}
    group.capture_unit = capture_unit
    group._offload_graph_task_id = None
    group._offload_event = f"offload-event-{name}"
    group.debug_deferral_cancelled = False
    group.debug_stats = None
    return group


def _manager(log, *, precise=False, cross_chunk=False, reload_ahead=1):
    manager = PipelineOffloadManager.__new__(PipelineOffloadManager)
    manager._d2h_stream = _Stream("d2h", log)
    manager._h2d_stream = _Stream("h2d", log)
    manager._graph_d2h_stream = None
    manager._graph_h2d_stream = None
    manager._precise_reload = precise
    manager._cross_chunk_prefetch = cross_chunk
    manager._backward_d2h_join_pending = False
    manager._reload_ahead = reload_ahead
    manager._deferred_offloads = []
    manager._unit_chunks = {}
    manager._cached_chunks_backward = []
    manager._graph_capture_unit = None
    manager._reload_ahead_graph_task_id = None
    manager._deferral_cancel_warned = False
    manager.do_offload = True
    return manager


class _Chunk:
    """Stand-in for a ChunkOffloadHandler in a deferred copy entry."""

    _debug_level = 0

    def __init__(self, name, log):
        self.name = name
        self.log = log

    def bulk_offload_group(self, group):
        self.log.append(("copy", group._name))

    def release_forced_tensors(self, group, tensors):
        self.log.append(("release", group._name))

    def reload_ahead(self, capture_unit, depth):
        self.log.append(("reload_ahead", self.name, capture_unit, depth))


@pytest.fixture
def capture_task(monkeypatch):
    """Pretend a backward capture with GraphTask id 7 is underway."""
    task = {"id": 7}
    monkeypatch.setattr(off_module, "_capturing_graph_task_id", lambda: task["id"])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    return task


@pytest.mark.parametrize("precise", [False, True])
def test_flush_deferred_offloads_h2d_join(monkeypatch, capture_task, precise):
    """Default: H2D waits for the whole D2H stream. Precise: tag groups, join D2H at the tail."""
    log = []
    manager = _manager(log, precise=precise)
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    chunk = _Chunk("other", log)
    groups = [_group("core_attn", 3), _group("attn_proj", 3)]
    entries = [_DeferredGroupOffload(chunk, group, [], 0) for group in groups]

    manager._flush_deferred_offloads(entries, join_h2d=True)

    assert log[0] == ("d2h", "wait_stream", "compute")
    # Every copy before any release.
    assert log[1:5] == [
        ("copy", "core_attn"),
        ("copy", "attn_proj"),
        ("release", "core_attn"),
        ("release", "attn_proj"),
    ]
    joined = ("h2d", "wait_stream", "d2h") in log
    if precise:
        assert not joined
        assert manager.backward_d2h_join_pending
        assert all(group._offload_graph_task_id == 7 for group in groups)
    else:
        assert joined
        assert not manager.backward_d2h_join_pending
        assert all(group._offload_graph_task_id is None for group in groups)


def test_flush_in_forward_capture_is_unchanged_by_precise(monkeypatch, capture_task):
    """A forward capture's flush (join_h2d=False) never tags groups or asks for a tail join."""
    log = []
    manager = _manager(log, precise=True)
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    group = _group("core_attn", 3)
    manager._flush_deferred_offloads(
        [_DeferredGroupOffload(_Chunk("c", log), group, [], 0)], join_h2d=False
    )
    assert not manager.backward_d2h_join_pending
    assert group._offload_graph_task_id is None
    assert ("h2d", "wait_stream", "d2h") not in log


def test_join_backward_d2h_runs_once():
    log = []
    manager = _manager(log, precise=True)
    tail = _Stream("tail", log)
    manager.join_backward_d2h(tail)
    assert log == []
    manager._backward_d2h_join_pending = True
    manager.join_backward_d2h(tail)
    manager.join_backward_d2h(tail)
    assert log == [("tail", "wait_stream", "d2h")]
    assert not manager.backward_d2h_join_pending


def test_backward_tail_joins_d2h_after_event_and_h2d(monkeypatch):
    """The GraphTask-tail callback releases the caller first, then joins H2D, then D2H."""
    log = []
    manager = _manager(log, precise=True)
    manager._backward_d2h_join_pending = True
    tail = _Stream("tail", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: tail)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_interface = SimpleNamespace(cuda_graph_event=lambda: "graph-event", _manager=manager)
    monkeypatch.setattr(
        TECudaGraphOffloadingInterface, "get_instance", staticmethod(lambda: fake_interface)
    )
    hidden = torch.tensor(2.0, requires_grad=True)
    TECudaGraphBackwardReloadSyncFunction.apply(hidden).backward()
    assert log == [
        ("tail", "record_event", "graph-event"),
        ("tail", "wait_stream", "h2d"),
        ("tail", "wait_stream", "d2h"),
    ]


def test_offload_copied_in_this_capture(capture_task):
    group = _group("core_attn", 3)
    assert not ChunkOffloadHandler._offload_copied_in_this_capture(group)
    group._offload_graph_task_id = 7
    assert ChunkOffloadHandler._offload_copied_in_this_capture(group)
    capture_task["id"] = 8
    assert not ChunkOffloadHandler._offload_copied_in_this_capture(group)
    capture_task["id"] = None
    assert not ChunkOffloadHandler._offload_copied_in_this_capture(group)


@pytest.mark.parametrize("precise", [False, True])
def test_graph_backward_start_issue_order(monkeypatch, capture_task, precise):
    """Precise reload: cancel own copies, issue own reloads, then the other chunks' copies."""
    log = []
    manager = _manager(log, precise=precise)
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    own_chunk, other_chunk = _Chunk("own", log), _Chunk("other", log)
    own_group, other_group = _group("own_attn", 5), _group("other_attn", 9)
    manager._unit_chunks = {5: own_chunk}
    manager._deferred_offloads = [
        _DeferredGroupOffload(own_chunk, own_group, [], 0),
        _DeferredGroupOffload(other_chunk, other_group, [], 0),
    ]

    manager.on_graph_backward_start(5)

    order = [entry for entry in log if entry[0] in ("copy", "reload_ahead")]
    if precise:
        assert order == [("reload_ahead", "own", 5, 1), ("copy", "other_attn")]
        assert manager.backward_d2h_join_pending
        assert other_group._offload_graph_task_id == 7
    else:
        assert order == [("copy", "other_attn"), ("reload_ahead", "own", 5, 1)]
        assert ("h2d", "wait_stream", "d2h") in log
    # The own chunk's copy is cancelled either way (its backward consumes it next).
    assert own_group.debug_deferral_cancelled
    assert ("copy", "own_attn") not in log
    assert manager._deferred_offloads == []


def _reload_chunk(units, slot_units):
    """A chunk with captured units and a reload stack (top last) whose bulk reload pops."""
    chunk = ChunkOffloadHandler.__new__(ChunkOffloadHandler)
    chunk._capture_units = list(units)
    chunk._groups_to_reload = [_group(f"g{i}", unit) for i, unit in enumerate(slot_units)]
    chunk._max_group_size = len(slot_units) or 1
    chunk._cross_chunk_prefetched = False
    chunk.reloaded = []

    def bulk_reload_group(reason="marker"):
        group = chunk._groups_to_reload.pop()
        chunk.reloaded.append((group.capture_unit, reason))

    chunk.bulk_reload_group = bulk_reload_group
    return chunk


def test_cross_chunk_prefetch_reloads_next_chunks_last_unit(capture_task):
    log = []
    manager = _manager(log, cross_chunk=True)
    # Backward order: A then B. A's forward ran units 3, 4; B's ran units 1, 2 (two slots each).
    chunk_a = _reload_chunk([3, 4], [])
    chunk_b = _reload_chunk([1, 2], [1, 1, 2, 2])
    manager._cached_chunks_backward = [chunk_a, chunk_b]

    # Not A's last backward graph (unit 4 is its first): nothing.
    manager._prefetch_next_backward_chunk(chunk_a, 4)
    assert chunk_b.reloaded == []

    # A's last backward graph (unit 3): B's last unit (both of its slots), not unit 1.
    manager._prefetch_next_backward_chunk(chunk_a, 3)
    assert chunk_b.reloaded == [(2, "ahead"), (2, "ahead")]
    assert [group.capture_unit for group in chunk_b._groups_to_reload] == [1, 1]
    assert chunk_b._cross_chunk_prefetched

    # B's own first backward graph (unit 2) with depth 1 then reloads unit 1 only.
    chunk_b.reload_ahead(2, 1)
    assert chunk_b.reloaded[2:] == [(1, "ahead"), (1, "ahead")]


@pytest.mark.parametrize("case", ["no-forward-yet", "eager-top-slot", "no-next-chunk"])
def test_cross_chunk_prefetch_skips(capture_task, case):
    manager = _manager([], cross_chunk=True)
    chunk_a = _reload_chunk([3], [])
    if case == "no-forward-yet":
        chunk_b = _reload_chunk([], [])
    elif case == "eager-top-slot":
        chunk_b = _reload_chunk([1], [1, None])
    else:
        chunk_b = None
    manager._cached_chunks_backward = [chunk_a] + ([chunk_b] if chunk_b else [])
    manager._prefetch_next_backward_chunk(chunk_a, 3)
    if chunk_b is not None:
        assert chunk_b.reloaded == []
        assert not chunk_b._cross_chunk_prefetched


def test_cross_chunk_prefetch_off_by_default(monkeypatch, capture_task):
    log = []
    manager = _manager(log)
    chunk_a = _Chunk("a", log)
    manager._unit_chunks = {3: chunk_a}
    called = []
    monkeypatch.setattr(manager, "_prefetch_next_backward_chunk", lambda *args: called.append(args))
    manager.on_graph_backward_start(3)
    assert called == []
    manager._cross_chunk_prefetch = True
    manager.on_graph_backward_start(3)
    assert called == [(chunk_a, 3)]


@pytest.mark.parametrize("capturing", [False, True])
def test_separate_streams_select_by_capture(monkeypatch, capturing):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    log = []
    manager = _manager(log)
    # Off: always the eager pair.
    assert manager.d2h_stream is manager._d2h_stream
    assert manager.h2d_stream is manager._h2d_stream
    manager._graph_d2h_stream = _Stream("graph_d2h", log)
    manager._graph_h2d_stream = _Stream("graph_h2d", log)
    chunk = ChunkOffloadHandler.__new__(ChunkOffloadHandler)
    chunk.d2h_stream = manager._d2h_stream
    chunk.h2d_stream = manager._h2d_stream
    chunk._graph_d2h_stream = manager._graph_d2h_stream
    chunk._graph_h2d_stream = manager._graph_h2d_stream
    for owner in (manager, chunk):
        if capturing:
            assert owner.d2h_stream is manager._graph_d2h_stream
            assert owner.h2d_stream is manager._graph_h2d_stream
        else:
            assert owner.d2h_stream is manager._d2h_stream
            assert owner.h2d_stream is manager._h2d_stream


def test_pre_reload_skips_cross_chunk_prefetched_chunk(monkeypatch):
    """The marker pre-reload must not take the slot after a cross-chunk prefetched unit."""
    chunk_a = _reload_chunk([3], [])
    chunk_b = _reload_chunk([1, 2], [1, 2])
    chunk_b._offloaded_group_index = chunk_b._max_group_size
    calls = []
    chunk_b.pre_reload_last_layer = lambda: calls.append("pre_reload")
    fake_manager = SimpleNamespace(front_backward_chunk=lambda name=None: chunk_b)
    monkeypatch.setattr(PipelineOffloadManager, "get_instance", staticmethod(lambda: fake_manager))
    chunk_a.bulk_reload()
    assert calls == ["pre_reload"]
    chunk_b._cross_chunk_prefetched = True
    chunk_a.bulk_reload()
    assert calls == ["pre_reload"]
