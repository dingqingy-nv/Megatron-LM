# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU logic tests of the fine-grained offload copy-ordering switches.

DSV4_OFFLOAD_PRECISE_RELOAD, DSV4_OFFLOAD_CROSS_CHUNK_PREFETCH and DSV4_OFFLOAD_SEPARATE_STREAMS
only change which stream or event a captured copy waits on, where it is issued, and which slot
a backward graph reloads. Those decisions are host-side bookkeeping, checked here with recording
stand-ins for streams and chunks (no GPU). The numerical (bitwise) check with slowed-down copies
is tests/unit_tests/models/test_hybrid_mhc_split_attention_offload.py.
"""

from collections import defaultdict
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
    manager._cross_chunk_prefetch_warned = False
    manager._cross_chunk_prefetch_baked = False
    manager._cross_chunk_prefetch_count = 0
    manager._cross_chunk_prefetch_skips = defaultdict(int)
    manager._precise_tagged_groups = []
    manager._defer_to_backward = 0
    manager._backward_flush_budget = 1
    manager._backward_flush_count = {}
    manager._defer_captured_offloads = True
    manager._graph_capture_unit_count = 0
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
def schedule_ok(monkeypatch):
    """The TE graph helper reported one graph slot per microbatch (cross-chunk prefetch ok)."""
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_replays_capture_order", True)
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_num_microbatches", None)


@pytest.fixture
def capture_task(monkeypatch):
    """Pretend a backward capture with GraphTask id 7 is underway."""
    task = {"id": 7}
    monkeypatch.setattr(off_module, "_capturing_graph_task_id", lambda: task["id"])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    return task


@pytest.mark.parametrize("cross_chunk", [False, True])
@pytest.mark.parametrize("precise", [False, True])
def test_flush_deferred_offloads_h2d_join(monkeypatch, capture_task, precise, cross_chunk):
    """Default: H2D waits for the whole D2H stream. Precise: tag groups, no H2D wait.

    With either switch the backward tail must cover and join the copies (pending join).
    """
    log = []
    manager = _manager(log, precise=precise, cross_chunk=cross_chunk)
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
    assert joined == (not precise)
    assert manager.backward_d2h_join_pending == (precise or cross_chunk)
    expected_tag = 7 if precise else None
    assert all(group._offload_graph_task_id == expected_tag for group in groups)
    assert manager._precise_tagged_groups == (groups if precise else [])


def test_precise_tags_cleared_at_tail_join(monkeypatch, capture_task):
    """A copy joined at its capture's tail no longer orders a later capture's reloads.

    Regression (profile 189585): the tag was cleared only at the group's next offload, so a
    later backward capture that also flushed deferred copies (join pending) reloading a group
    tagged by an earlier capture waited for its whole D2H stream.
    """
    log = []
    manager = _manager(log, precise=True)
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(PipelineOffloadManager, "get_instance", staticmethod(lambda: manager))
    early = _group("core_attn", 3)
    manager._flush_deferred_offloads(
        [_DeferredGroupOffload(_Chunk("other", log), early, [], 0)], join_h2d=True
    )
    assert early._offload_graph_task_id == 7
    # Before its tail join, a reload of it in another GraphTask still waits for the D2H stream.
    chunk = ChunkOffloadHandler.__new__(ChunkOffloadHandler)
    chunk.d2h_stream = manager._d2h_stream
    chunk.h2d_stream = manager._h2d_stream
    chunk._graph_d2h_stream = None
    chunk._graph_h2d_stream = None
    capture_task["id"] = 8
    log.clear()
    chunk._order_captured_reload_after_offload(early, manager._h2d_stream)
    assert log == [("h2d", "wait_stream", "d2h")]
    # Capture 7's tail joins its copies; then capture 8 flushes its own deferred copies.
    capture_task["id"] = 7
    assert manager.join_backward_d2h(_Stream("tail", log))
    assert early._offload_graph_task_id is None and manager._precise_tagged_groups == []
    capture_task["id"] = 8
    late = _group("attn_proj", 4)
    manager._flush_deferred_offloads(
        [_DeferredGroupOffload(_Chunk("other", log), late, [], 0)], join_h2d=True
    )
    assert manager.backward_d2h_join_pending
    log.clear()
    chunk._order_captured_reload_after_offload(early, manager._h2d_stream)
    assert log == []
    chunk._order_captured_reload_after_offload(late, manager._h2d_stream)
    assert log == [("h2d", "wait_event", "offload-event-attn_proj")]


def test_reset_clears_precise_tags():
    manager = _manager([], precise=True)
    group = _group("core_attn", 3)
    group._offload_graph_task_id = 7
    manager._precise_tagged_groups = [group]
    manager._clear_precise_tags()
    assert group._offload_graph_task_id is None and manager._precise_tagged_groups == []


def test_flush_in_forward_capture_is_unchanged_by_precise(monkeypatch, capture_task):
    """A forward capture's flush (join_h2d=False) never tags groups or asks for a tail join."""
    log = []
    manager = _manager(log, precise=True, cross_chunk=True)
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
    assert not manager.join_backward_d2h(tail, "bwd-d2h-event")
    assert log == []
    manager._backward_d2h_join_pending = True
    assert manager.join_backward_d2h(tail, "bwd-d2h-event")
    assert not manager.join_backward_d2h(tail, "bwd-d2h-event")
    # The event is recorded on the D2H stream before the join, so the join covers it.
    assert log == [("d2h", "record_event", "bwd-d2h-event"), ("tail", "wait_stream", "d2h")]
    assert not manager.backward_d2h_join_pending


def _interface(manager, log):
    interface = TECudaGraphOffloadingInterface.__new__(TECudaGraphOffloadingInterface)
    interface._manager = manager
    interface._cuda_graph_stream = _Stream("graph", log)
    interface._cuda_graph_event = "graph-event"
    interface._forward_d2h_join_event = "fwd-d2h-event"
    interface._backward_d2h_join_event = "bwd-d2h-event"
    interface._offload_graph_forward_recorded = True
    interface._offload_graph_backward_d2h_recorded = False
    return interface


@pytest.mark.parametrize("pending", [False, True])
def test_backward_tail_joins_d2h_after_event_and_h2d(monkeypatch, pending):
    """The GraphTask-tail callback releases the caller first, then joins H2D, then covers the
    deferred D2H copies with the backward D2H event and joins D2H."""
    log = []
    manager = _manager(log, precise=True)
    manager._backward_d2h_join_pending = pending
    tail = _Stream("tail", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: tail)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    interface = _interface(manager, log)
    monkeypatch.setattr(
        TECudaGraphOffloadingInterface, "get_instance", staticmethod(lambda: interface)
    )
    hidden = torch.tensor(2.0, requires_grad=True)
    TECudaGraphBackwardReloadSyncFunction.apply(hidden).backward()
    expected = [("tail", "record_event", "graph-event"), ("tail", "wait_stream", "h2d")]
    if pending:
        expected += [("d2h", "record_event", "bwd-d2h-event"), ("tail", "wait_stream", "d2h")]
    assert log == expected
    assert interface._offload_graph_backward_d2h_recorded == pending


@pytest.mark.parametrize("backward_recorded", [False, True])
def test_boundaryless_replay_waits_for_backward_d2h_event(monkeypatch, backward_recorded):
    """A caller-stream replay waits on the forward D2H join and, once a backward graph issued
    deferred copies under the switches, on the backward D2H event too."""
    log = []
    interface = _interface(_manager(log), log)
    interface._offload_graph_backward_d2h_recorded = backward_recorded
    caller = _Stream("caller", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: caller)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    interface.order_after_offload_graphs()
    expected = [("caller", "wait_event", "fwd-d2h-event")]
    if backward_recorded:
        expected.append(("caller", "wait_event", "bwd-d2h-event"))
    assert log == expected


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
    """Cancel own copies, issue the other chunks' copies, then own reloads (both modes).

    Precise reload only drops the H2D stream's wait on the copies.
    """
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
    assert order == [("copy", "other_attn"), ("reload_ahead", "own", 5, 1)]
    if precise:
        assert manager.backward_d2h_join_pending
        assert other_group._offload_graph_task_id == 7
        assert ("h2d", "wait_stream", "d2h") not in log
    else:
        assert ("h2d", "wait_stream", "d2h") in log
    # The own chunk's copy is cancelled either way (its backward consumes it next).
    assert own_group.debug_deferral_cancelled
    assert ("copy", "own_attn") not in log
    assert manager._deferred_offloads == []


@pytest.mark.parametrize("precise", [False, True])
def test_graph_backward_start_never_hands_reloaded_host_buffer_to_a_copy(
    monkeypatch, capture_task, precise
):
    """No pinned buffer a reload frees in a capture is handed to a D2H copy in that capture.

    A reload returns its host backup to the (default, deque) pool without a stream fence, and
    the D2H copy of a deferred group only waits for the capture stream, never for the H2D
    stream. Pool keys match across chunks, so a copy issued after the reload could be given
    the buffer the reload is still reading.
    """
    log = []
    manager = _manager(log, precise=precise)
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    pool = off_module.OffloadTensorPool(device="cpu", pin_memory=False)
    shape = (16,)
    own_backup = pool.allocate(shape, dtype=torch.float32)
    freed, allocated = [], []

    class _PoolChunk(_Chunk):
        def bulk_offload_group(self, group):
            allocated.append(pool.allocate(shape, dtype=torch.float32))

        def reload_ahead(self, capture_unit, depth):
            pool.free(own_backup)
            freed.append(own_backup)

    own_chunk, other_chunk = _PoolChunk("own", log), _PoolChunk("other", log)
    manager._unit_chunks = {5: own_chunk}
    manager._deferred_offloads = [
        _DeferredGroupOffload(other_chunk, _group("other_attn", 9), [], 0)
    ]

    manager.on_graph_backward_start(5)

    assert len(freed) == 1 and len(allocated) == 1
    assert allocated[0] is not freed[0]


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


def test_cross_chunk_prefetch_reloads_next_chunks_last_unit(capture_task, schedule_ok):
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
    assert manager._cross_chunk_prefetch_baked
    assert manager._cross_chunk_prefetch_count == 1

    # B's own first backward graph (unit 2) with depth 1 then reloads unit 1 only.
    chunk_b.reload_ahead(2, 1)
    assert chunk_b.reloaded[2:] == [(1, "ahead"), (1, "ahead")]


@pytest.mark.parametrize("case", ["no-forward-yet", "eager-top-slot", "no-next-chunk"])
def test_cross_chunk_prefetch_skips(capture_task, schedule_ok, case):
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
    assert manager._cross_chunk_prefetch_count == 0
    assert sum(manager._cross_chunk_prefetch_skips.values()) == 1


@pytest.mark.parametrize("replays_capture_order", [None, False])
def test_cross_chunk_prefetch_needs_one_slot_per_microbatch(
    monkeypatch, capture_task, capsys, replays_capture_order
):
    """Unknown schedule or modulo slot reuse: no cross-chunk prefetch (printed once: this
    module's logger warnings did not reach the training log in job 189585)."""
    monkeypatch.setattr(
        PipelineOffloadManager, "_graph_schedule_replays_capture_order", replays_capture_order
    )
    manager = _manager([], cross_chunk=True)
    chunk_a = _reload_chunk([3], [])
    chunk_b = _reload_chunk([1], [1])
    manager._cached_chunks_backward = [chunk_a, chunk_b]
    manager._prefetch_next_backward_chunk(chunk_a, 3)
    manager._prefetch_next_backward_chunk(chunk_a, 3)
    assert chunk_b.reloaded == []
    assert not chunk_b._cross_chunk_prefetched
    assert not manager._cross_chunk_prefetch_baked
    assert capsys.readouterr().out.count("CROSS_CHUNK_PREFETCH") == 1
    assert manager._cross_chunk_prefetch_skips["schedule"] == 2


def test_set_graph_schedule_info_is_class_level(monkeypatch):
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_replays_capture_order", None)
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_num_microbatches", None)
    PipelineOffloadManager.set_graph_schedule_info(True, 8)
    assert PipelineOffloadManager._graph_schedule_replays_capture_order is True
    assert PipelineOffloadManager._graph_schedule_num_microbatches == 8


@pytest.mark.parametrize("baked", [False, True])
@pytest.mark.parametrize("current", [8, 4])
def test_cross_chunk_prefetch_checks_microbatch_count(monkeypatch, current, baked):
    """A baked cross-chunk prefetch fails before a schedule runs another microbatch count (the
    count the schedule runs, e.g. after sequence packing, not the source-batch count)."""
    monkeypatch.setattr(PipelineOffloadManager, "_graph_schedule_num_microbatches", 8)
    manager = _manager([], cross_chunk=True)
    manager._cross_chunk_prefetch_baked = baked
    if current == 8 or not baked:
        manager.check_graph_schedule(current)
    else:
        with pytest.raises(RuntimeError, match="captured for 8 microbatches"):
            manager.check_graph_schedule(current)


def test_captured_reload_ordering_after_precise_copy(monkeypatch, capture_task):
    """Same GraphTask: wait on the group's D2H event. Another GraphTask while a precise copy is
    still unjoined: wait for the whole D2H stream. Untagged or already joined: nothing."""
    log = []
    manager = _manager(log, precise=True)
    monkeypatch.setattr(PipelineOffloadManager, "get_instance", staticmethod(lambda: manager))
    chunk = ChunkOffloadHandler.__new__(ChunkOffloadHandler)
    chunk.d2h_stream = manager._d2h_stream
    chunk.h2d_stream = manager._h2d_stream
    chunk._graph_d2h_stream = None
    chunk._graph_h2d_stream = None
    h2d = manager._h2d_stream
    group = _group("core_attn", 3)

    chunk._order_captured_reload_after_offload(group, h2d)
    assert log == []

    group._offload_graph_task_id = 7
    chunk._order_captured_reload_after_offload(group, h2d)
    assert log == [("h2d", "wait_event", "offload-event-core_attn")]

    log.clear()
    capture_task["id"] = 8
    manager._backward_d2h_join_pending = True
    chunk._order_captured_reload_after_offload(group, h2d)
    assert log == [("h2d", "wait_stream", "d2h")]

    log.clear()
    manager._backward_d2h_join_pending = False
    chunk._order_captured_reload_after_offload(group, h2d)
    assert log == []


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


class _HoldChunk(_Chunk):
    """Chunk stand-in recording issued eager copies (DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH)."""

    def __init__(self, name, log, num_groups=2, index=1, warmup=False):
        super().__init__(name, log)
        self.offload_groups = [object()] * num_groups
        self._offloaded_group_index = index
        self.is_warmup = warmup
        self.d2h_stream = _Stream(f"d2h-{name}", log)
        self.h2d_stream = _Stream(f"h2d-{name}", log)

    def offload_and_release(self, group, forced_released_tensors):
        self.log.append(("issue", self.name, group._name))


def _hold_manager(log, monkeypatch, *, enabled=True, replay_seen=True, capturing=False):
    manager = _manager(log)
    manager._eager_d2h_after_graph = enabled
    manager._held_eager_offloads = []
    manager._offload_graph_replay_seen = replay_seen
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    return manager


@pytest.mark.parametrize(
    "case,expected",
    [
        ("held", True),
        ("off", False),
        ("no-replay-yet", False),
        ("warmup", False),
        ("capturing", False),
        ("last-group-of-chunk", False),
    ],
)
def test_holds_eager_offload_conditions(monkeypatch, case, expected):
    log = []
    manager = _hold_manager(
        log,
        monkeypatch,
        enabled=case != "off",
        replay_seen=case != "no-replay-yet",
        capturing=case == "capturing",
    )
    chunk = _HoldChunk(
        "a", log, index=2 if case == "last-group-of-chunk" else 1, warmup=case == "warmup"
    )
    assert manager.holds_eager_offload(chunk, _group("cgg_moe")) == expected


def test_held_eager_copy_issued_after_graph_replay_in_order(monkeypatch):
    """Held copies are issued in commit order, each forked from the current stream at issue
    time (after the replay), and a new hold first issues the previous one."""
    log = []
    manager = _hold_manager(log, monkeypatch)
    chunk = _HoldChunk("a", log)
    manager.hold_eager_offload(chunk, _group("moe0"), [])
    assert log == []
    manager.hold_eager_offload(chunk, _group("moe1"), [])
    assert log == [("d2h-a", "wait_stream", "compute"), ("issue", "a", "moe0")]
    log.clear()
    manager.on_offload_graph_replayed()
    assert log == [("d2h-a", "wait_stream", "compute"), ("issue", "a", "moe1")]
    assert manager._held_eager_offloads == []


def test_settle_held_eager_offloads_cancels_own_chunk(monkeypatch):
    """A backward hook keeps its own chunk's held group on GPU and issues the others."""
    log = []
    manager = _hold_manager(log, monkeypatch)
    own, other = _HoldChunk("own", log), _HoldChunk("other", log)
    own_group, other_group = _group("moe_own"), _group("moe_other")
    own_group.debug_stats = {"x": 1}
    manager._held_eager_offloads = [
        off_module._HeldEagerOffload(own, own_group, []),
        off_module._HeldEagerOffload(other, other_group, []),
    ]
    manager.settle_held_eager_offloads(own)
    assert ("issue", "other", "moe_other") in log
    # Issued from a backward hook: after every reload issued so far (pinned buffer reuse).
    issue = log.index(("issue", "other", "moe_other"))
    assert ("d2h-other", "wait_stream", "h2d-other") in log[:issue]
    assert all(entry[:2] != ("issue", "own") for entry in log)
    assert own_group.debug_stats is None
    assert manager._held_eager_offloads == []


def test_held_eager_copies_never_issued_inside_a_capture(monkeypatch):
    log = []
    manager = _hold_manager(log, monkeypatch, capturing=True)
    manager._held_eager_offloads = [
        off_module._HeldEagerOffload(_HoldChunk("a", log), _group("moe0"), [])
    ]
    manager.flush_held_eager_offloads()
    assert log == []
    assert manager._held_eager_offloads == []


@pytest.mark.parametrize("reserve", [False, True])
def test_pool_keeps_graph_owned_buffers_from_uncaptured_allocations(monkeypatch, reserve):
    """A pinned buffer handed out during a capture is reused by later captures, but with
    DSV4_OFFLOAD_GRAPH_PINNED_RESERVE never by an uncaptured (eager) allocation, which would
    overwrite what the graph copies on every replay. Off: unchanged (counted as a conflict)."""
    monkeypatch.setenv("DSV4_OFFLOAD_GRAPH_PINNED_RESERVE", "1" if reserve else "0")
    captured = {"on": False}
    monkeypatch.setattr(off_module, "_pool_allocation_is_captured", lambda: captured["on"])
    pool = off_module.OffloadTensorPool(device="cpu", pin_memory=False)
    shape = (8,)
    eager = pool.allocate(shape, dtype=torch.float32)
    pool.free(eager)
    captured["on"] = True
    graph = pool.allocate(shape, dtype=torch.float32)
    assert graph is eager  # a capture may take any free buffer (unchanged)
    pool.free(graph)
    again = pool.allocate(shape, dtype=torch.float32)
    assert again is graph  # captures still reuse among themselves
    captured["on"] = False
    pool.reset()
    other = pool.allocate(shape, dtype=torch.float32)
    assert pool._stats["graph_owned_conflicts"] == 1
    if reserve:
        assert other is not graph
        pool.free(other)
        pool.reset()
        # Both are free: the uncaptured allocation picks the non-graph one even if second.
        assert pool.allocate(shape, dtype=torch.float32) is other
    else:
        assert other is graph


@pytest.mark.parametrize("offload_bearing", [False, True])
def test_graph_replay_calls_after_offload_graph_replay(monkeypatch, offload_bearing):
    """TECudaGraphMixin._te_cuda_graph_replay_graph tells the offload interface after an
    offload-bearing forward replay (DSV4_OFFLOAD_EAGER_D2H_AFTER_GRAPH flushes there), and only
    then; a boundary-less replay orders itself after offload graphs instead."""
    from megatron.core.extensions.te_cuda_graphs import TECudaGraphMixin

    calls = []

    class _Interface:
        _offload_graph_forward_recorded = False

        def after_offload_graph_replay(self):
            calls.append("after_replay")

        def order_after_offload_graphs(self):
            calls.append("order_after")

    interface = _Interface()

    def graph(*args, **kwargs):
        calls.append("replay")
        return torch.zeros(1)

    kwargs = {"cuda_graph_stream": "s", "cuda_graph_event": "e"} if offload_bearing else {}
    layer = SimpleNamespace(
        _te_cuda_graph_replay_microbatch=lambda: 0,
        _te_cuda_graph_index=lambda microbatch: 0,
        _get_te_cuda_graph_replay_args=lambda *a, **k: ((torch.zeros(1),), dict(kwargs)),
        te_cuda_graph_manual_hooks=[],
        get_offload_interface=lambda: interface,
        te_cuda_graphs=[graph],
    )
    TECudaGraphMixin._te_cuda_graph_replay_graph(layer, torch.zeros(1))
    if offload_bearing:
        assert calls == ["replay", "after_replay"]
    else:
        assert calls == ["order_after", "replay"]


def _entry(chunk, name, to_backward):
    return _DeferredGroupOffload(chunk, _group(name, 1), [], 0, to_backward)


def test_defer_to_backward_forward_capture_keeps_newest(monkeypatch):
    """A forward capture issues every deferred copy except the newest k backward-deferrable."""
    log = []
    manager = _manager(log)
    manager._defer_to_backward = 2
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    chunk = _Chunk("x", log)
    a, b, c, d = (
        _entry(chunk, "a", True),
        _entry(chunk, "b", False),
        _entry(chunk, "c", True),
        _entry(chunk, "d", True),
    )
    manager._deferred_offloads = [a, b, c, d]
    manager.begin_graph_forward_capture()
    assert [e for e in log if e[0] == "copy"] == [("copy", "a"), ("copy", "b")]
    assert manager._deferred_offloads == [c, d]


def test_defer_to_backward_off_issues_all(monkeypatch):
    log = []
    manager = _manager(log)
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    chunk = _Chunk("x", log)
    manager._deferred_offloads = [_entry(chunk, "a", False), _entry(chunk, "b", False)]
    manager.begin_graph_forward_capture()
    assert [e for e in log if e[0] == "copy"] == [("copy", "a"), ("copy", "b")]
    assert manager._deferred_offloads == []


def test_defer_to_backward_backward_budget(monkeypatch, capture_task):
    """Each backward GraphTask issues at most the budget (oldest first), across every resolve
    call in that capture; own-chunk copies are cancelled; non-deferrable ones are issued."""
    log = []
    manager = _manager(log)
    manager._defer_to_backward = 4
    current = _Stream("compute", log)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    own, other = _Chunk("own", log), _Chunk("other", log)
    e1, e2, e3 = _entry(other, "o1", True), _entry(other, "o2", True), _entry(other, "o3", True)
    mine, last = _entry(own, "mine", True), _entry(other, "last", False)
    manager._deferred_offloads = [e1, e2, mine, e3, last]
    manager.resolve_deferred_offloads(own)
    assert [e for e in log if e[0] == "copy"] == [("copy", "o1"), ("copy", "last")]
    assert mine.group.debug_deferral_cancelled
    assert manager._deferred_offloads == [e2, e3]
    log.clear()
    manager.resolve_deferred_offloads(own)  # same capture: budget used up
    assert [e for e in log if e[0] == "copy"] == []
    capture_task["id"] = 8  # next backward capture
    manager.resolve_deferred_offloads(own)
    assert [e for e in log if e[0] == "copy"] == [("copy", "o2")]
    assert manager._deferred_offloads == [e3]
