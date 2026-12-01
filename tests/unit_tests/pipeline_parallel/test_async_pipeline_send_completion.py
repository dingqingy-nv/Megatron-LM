# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Tests for ModelParallelConfig.async_pipeline_send_completion.

With the flag, the interleaved schedule (overlap_p2p_comm=True) keeps every P2P send handle
in a FIFO per direction and waits on it only once a non-blocking query says it completed.
The compute stream waits on an in-flight send only when the FIFO is full, when a forward
output must be pseudo-freed before its own backward pass, and at the end of the schedule.
"""

from types import SimpleNamespace

import pytest
import torch

import megatron.core.pipeline_parallel.schedules as schedule
from megatron.core import ModelParallelConfig
from megatron.core.enums import ModelType
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.test_utilities import Utils

# ---------------------------------------------------------------------------
# CPU-level ordering tests: one PP rank in isolation with fake p2p handles.
# ---------------------------------------------------------------------------

_SEQ, _MBS, _HIDDEN = 4, 1, 2


class _FakeGroup:
    def __init__(self, rank, size):
        self._rank, self._size = rank, size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


class _FakeWork:
    """A P2P handle whose completion the fake communicator controls."""

    def __init__(self, log, name, issue_call):
        self.log, self.name, self.issue_call = log, name, issue_call
        self.num_waits = 0
        self.completed = False

    @property
    def is_send(self):
        return self.name.startswith("send_")

    def is_completed(self):
        self.log.append(("query", self.name))
        return self.completed

    def wait(self):
        self.num_waits += 1
        self.log.append(("wait", self.name, self.completed))


class _FakeCommunicator:
    """Records sends and hands out fake handles.

    A send completes ``complete_after`` communicator calls after the one that issued it
    (the peer posts its receive at a later pass boundary); ``None`` means never on its own.
    Receives complete at once.
    """

    def __init__(self, config, rank, size, log, complete_after):
        self.config = config
        self.pp_group = _FakeGroup(rank, size)
        self.virtual_pipeline_model_parallel_size = config.virtual_pipeline_model_parallel_size
        self.log = log
        self.complete_after = complete_after
        self.num_calls = 0
        self.works = []
        # tensor id -> (tensor, work or None for a blocking send)
        self.sent_outputs = {}
        self.sent_grads = {}

    def _advance(self):
        self.num_calls += 1
        if self.complete_after is None:
            return
        for work in self.works:
            if work.is_send and self.num_calls >= work.issue_call + self.complete_after:
                work.completed = True

    def _work(self, kind):
        work = _FakeWork(self.log, f"{kind}{len(self.works)}", self.num_calls)
        if not work.is_send or self.complete_after == 0:
            work.completed = True
        self.works.append(work)
        return work

    def recv_forward(self, tensor_shape, is_first_stage):
        self._advance()
        return None if is_first_stage else torch.ones(tensor_shape)

    def recv_backward(self, tensor_shape, is_last_stage):
        self._advance()
        return None if is_last_stage else torch.ones(tensor_shape)

    def send_forward_recv_forward(
        self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm=False
    ):
        self._advance()
        handles = {}
        self.log.append(("fsr",))
        if output_tensor is not None:
            work = self._work("send_next") if overlap_p2p_comm else None
            self.sent_outputs[id(output_tensor)] = (output_tensor, work)
            self.log.append(("send", id(output_tensor), work.name if work else None))
            if work is not None:
                handles["send_next"] = work
        recv = torch.ones(tensor_shape) if recv_prev else None
        if recv_prev and overlap_p2p_comm:
            handles["recv_prev"] = self._work("recv_prev")
        if not overlap_p2p_comm:
            return recv
        return recv, handles

    def send_backward_recv_backward(
        self, input_tensor_grad, recv_next, tensor_shape, overlap_p2p_comm=False
    ):
        self._advance()
        handles = {}
        if input_tensor_grad is not None:
            work = self._work("send_prev") if overlap_p2p_comm else None
            self.sent_grads[id(input_tensor_grad)] = (input_tensor_grad, work)
            self.log.append(("gsend", id(input_tensor_grad), work.name if work else None))
            if work is not None:
                handles["send_prev"] = work
        recv = torch.ones(tensor_shape) if recv_next else None
        if recv_next and overlap_p2p_comm:
            handles["recv_next"] = self._work("recv_next")
        if not overlap_p2p_comm:
            return recv
        return recv, handles


def _run_fake_interleaved_schedule(
    monkeypatch,
    *,
    pp_rank,
    warmup_flush,
    forward_only,
    async_send,
    complete_after=1,
    max_pending=2,
    deallocate=True,
    pass_flag=True,
):
    pp_size, vpp_size, num_microbatches = 2, 2, 4
    log = []
    kwargs = {}
    if pass_flag:
        kwargs = dict(
            async_pipeline_send_completion=async_send, async_pipeline_send_max_pending=max_pending
        )
    config = ModelParallelConfig(
        pipeline_model_parallel_size=pp_size,
        virtual_pipeline_model_parallel_size=vpp_size,
        pipeline_dtype=torch.float32,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        overlap_p2p_comm_warmup_flush=warmup_flush,
        deallocate_pipeline_outputs=deallocate,
        **kwargs,
    )
    config.hidden_size = _HIDDEN
    comm = _FakeCommunicator(config, pp_rank, pp_size, log, complete_after)

    # Keep every forward output alive so the ids in the log stay unique.
    forward_outputs = []

    def fake_forward_step(*args, is_last_stage=False, **kwargs):
        log.append(("forward",))
        # The loss on the last virtual stage is a scalar and is never sent.
        out = torch.ones(()) if is_last_stage else torch.ones(_SEQ, _MBS, _HIDDEN)
        forward_outputs.append(out)
        return out, torch.tensor(1)

    backward_numels = []
    grads = []

    def fake_backward_step(input_tensor, output_tensor, output_tensor_grad, config):
        log.append(("backward", id(output_tensor)))
        # Mirrors custom_backward(): the output must already be pseudo-freed.
        backward_numels.append(output_tensor.numel())
        if input_tensor is None:
            return None
        grad = torch.ones(_SEQ, _MBS, _HIDDEN)
        grads.append(grad)
        return grad

    real_dealloc = schedule.deallocate_output_tensor

    def spy_dealloc(out, deallocate_pipeline_outputs=False):
        if deallocate_pipeline_outputs and out is not None:
            log.append(("dealloc", id(out)))
        return real_dealloc(out, deallocate_pipeline_outputs)

    real_zeros = torch.zeros
    monkeypatch.setattr(
        schedule.torch,
        "zeros",
        lambda *a, **kw: real_zeros(*a, **{k: v for k, v in kw.items() if k != "device"}),
    )
    monkeypatch.setattr(schedule, "forward_step", fake_forward_step)
    monkeypatch.setattr(schedule, "backward_step", fake_backward_step)
    monkeypatch.setattr(schedule, "deallocate_output_tensor", spy_dealloc)
    monkeypatch.setattr(schedule, "is_pp_first_stage", lambda group: group.rank() == 0)
    monkeypatch.setattr(
        schedule, "is_pp_last_stage", lambda group: group.rank() == group.size() - 1
    )

    chunks = []
    for _ in range(vpp_size):
        chunk = torch.nn.Module()
        chunk.config = config
        chunk.model_type = ModelType.encoder_or_decoder
        chunks.append(chunk)
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = SimpleNamespace(size=lambda: 1)
    pg_collection.cp = SimpleNamespace(size=lambda: 1)

    schedule.forward_backward_pipelining_with_interleaving(
        forward_step_func=None,
        data_iterator=[None] * vpp_size,
        model=chunks,
        num_microbatches=num_microbatches,
        seq_length=_SEQ,
        micro_batch_size=_MBS,
        forward_only=forward_only,
        p2p_communicator=comm,
        pg_collection=pg_collection,
    )
    return log, comm, backward_numels


def _normalized(log):
    """Replace tensor ids with their order of first appearance, so two runs compare."""
    ids = {}
    out = []
    for event in log:
        if event[0] in ("send", "gsend", "dealloc", "backward"):
            event = (event[0], ids.setdefault(event[1], len(ids))) + event[2:]
        out.append(event)
    return out


def _compute_order(log):
    """Forward/backward passes and the tensors sent, without handle names or waits."""
    return [e[:2] for e in _normalized(log) if e[0] in ("forward", "backward", "send", "gsend")]


def _last_compute_index(log):
    return max(i for i, e in enumerate(log) if e[0] in ("forward", "backward"))


def _max_pending_at_compute(log, prefix):
    """Largest number of issued but not yet waited sends of one direction at any pass."""
    issued, waited, worst = set(), set(), 0
    for event in log:
        if event[0] in ("send", "gsend") and event[2] and event[2].startswith(prefix):
            issued.add(event[2])
        elif event[0] == "wait" and event[1].startswith(prefix):
            waited.add(event[1])
        elif event[0] in ("forward", "backward"):
            worst = max(worst, len(issued - waited))
    return worst


def _check_async_invariants(log, comm, backward_numels, *, deallocate=True):
    sends = [w for w in comm.works if w.is_send]
    assert sends, "the schedule should issue overlapped sends"
    # Every send of the step is issued asynchronously, so blocking sends never happen.
    assert all(w is not None for _, w in comm.sent_outputs.values())
    assert all(w is not None for _, w in comm.sent_grads.values())

    # Every send handle is waited on exactly once before the schedule returns.
    for work in sends:
        assert work.num_waits == 1, (work.name, work.num_waits)

    for tensor, work in comm.sent_outputs.values():
        wait_idx = next(i for i, e in enumerate(log) if e[0] == "wait" and e[1] == work.name)
        if deallocate:
            # Pseudo-freed exactly once, only after its send was waited on.
            assert tensor.numel() == 1, tuple(tensor.shape)
            dealloc_idx = [i for i, e in enumerate(log) if e[0] == "dealloc" and e[1] == id(tensor)]
            assert len(dealloc_idx) == 1, dealloc_idx
            assert wait_idx < dealloc_idx[0], work.name
        else:
            assert tensor.numel() > 1

    if deallocate:
        # Backward only sees pseudo-freed outputs (custom_backward requirement).
        assert all(numel == 1 for numel in backward_numels), backward_numels


_CASES = [
    (pp_rank, warmup_flush, forward_only)
    for pp_rank in (0, 1)
    for warmup_flush in (False, True)
    for forward_only in (False, True)
]


@pytest.mark.parametrize("pp_rank,warmup_flush,forward_only", _CASES)
def test_async_sends_never_wait_in_flight_on_compute_path(
    monkeypatch, pp_rank, warmup_flush, forward_only
):
    """Sends complete one communicator call later: no in-flight wait before step end."""
    max_pending = 16  # large enough that overflow never forces a wait
    with monkeypatch.context() as m:
        log, comm, numels = _run_fake_interleaved_schedule(
            m,
            pp_rank=pp_rank,
            warmup_flush=warmup_flush,
            forward_only=forward_only,
            async_send=True,
            complete_after=1,
            max_pending=max_pending,
        )
    _check_async_invariants(log, comm, numels)

    last_compute = _last_compute_index(log)
    send_names = {w.name for w in comm.works if w.is_send}
    for i, event in enumerate(log):
        if event[0] == "wait" and event[1] in send_names and not event[2]:
            # Only the step-end drain may wait on a send still in flight.
            assert i > last_compute, (i, event, last_compute)

    # Outputs are released when the poll sees completion, not only at step end.
    if not forward_only:
        completed_waits = [e for e in log if e[0] == "wait" and e[1] in send_names and e[2]]
        assert completed_waits, "polling should release completed sends during the step"


@pytest.mark.parametrize("pp_rank,warmup_flush,forward_only", _CASES)
def test_async_sends_completed_immediately(monkeypatch, pp_rank, warmup_flush, forward_only):
    """Sends that complete at once are never waited on while in flight."""
    with monkeypatch.context() as m:
        log, comm, numels = _run_fake_interleaved_schedule(
            m,
            pp_rank=pp_rank,
            warmup_flush=warmup_flush,
            forward_only=forward_only,
            async_send=True,
            complete_after=0,
        )
    _check_async_invariants(log, comm, numels)
    assert not [e for e in log if e[0] == "wait" and not e[2]], log


@pytest.mark.parametrize("max_pending", [1, 2])
@pytest.mark.parametrize("pp_rank,warmup_flush,forward_only", _CASES)
def test_async_sends_bounded_queue(monkeypatch, pp_rank, warmup_flush, forward_only, max_pending):
    """Sends that never complete on their own: the queue bound and backward force waits."""
    with monkeypatch.context() as m:
        log, comm, numels = _run_fake_interleaved_schedule(
            m,
            pp_rank=pp_rank,
            warmup_flush=warmup_flush,
            forward_only=forward_only,
            async_send=True,
            complete_after=None,
            max_pending=max_pending,
        )
    _check_async_invariants(log, comm, numels)
    assert _max_pending_at_compute(log, "send_next") <= max_pending
    assert _max_pending_at_compute(log, "send_prev") <= max_pending


@pytest.mark.parametrize("pp_rank,warmup_flush,forward_only", _CASES)
def test_async_sends_without_output_deallocation(monkeypatch, pp_rank, warmup_flush, forward_only):
    with monkeypatch.context() as m:
        log, comm, numels = _run_fake_interleaved_schedule(
            m,
            pp_rank=pp_rank,
            warmup_flush=warmup_flush,
            forward_only=forward_only,
            async_send=True,
            complete_after=1,
            deallocate=False,
        )
    _check_async_invariants(log, comm, numels, deallocate=False)
    assert not [e for e in log if e[0] == "dealloc"]


@pytest.mark.parametrize("pp_rank,warmup_flush,forward_only", _CASES)
def test_async_flag_keeps_compute_order_and_off_is_default(
    monkeypatch, pp_rank, warmup_flush, forward_only
):
    logs = {}
    for name, async_send, pass_flag in (
        ("default", False, False),
        ("off", False, True),
        ("on", True, True),
    ):
        with monkeypatch.context() as m:
            logs[name], _, _ = _run_fake_interleaved_schedule(
                m,
                pp_rank=pp_rank,
                warmup_flush=warmup_flush,
                forward_only=forward_only,
                async_send=async_send,
                complete_after=1,
                pass_flag=pass_flag,
            )
    # Flag off: the very same events as without the flag, and no completion queries.
    assert _normalized(logs["off"]) == _normalized(logs["default"])
    assert not [e for e in logs["off"] if e[0] == "query"]
    # Flag on: the same passes and the same tensors sent, in the same order.
    assert _compute_order(logs["on"]) == _compute_order(logs["off"])


def test_async_send_queue_unit():
    log = []

    class Work:
        def __init__(self, name, done=False):
            self.name, self.done = name, done

        def is_completed(self):
            return self.done

        def wait(self):
            log.append(("wait", self.name, self.done))

    released = []
    queue = schedule._AsyncSendQueue(2, released.append)
    a, b, c = Work("a"), Work("b"), Work("c")
    queue.push(a, "A")
    queue.push(b, "B")
    assert len(queue) == 2 and not log
    # Full: the oldest is waited on even though it is in flight.
    queue.push(c, "C")
    assert log == [("wait", "a", False)] and released == ["A"]
    # Only completed heads are released by a poll.
    c.done = True
    queue.poll()
    assert released == ["A"]
    b.done = True
    queue.poll()
    assert released == ["A", "B", "C"] and len(queue) == 0
    # No handle: released at once.
    queue.push(None, "D")
    assert released[-1] == "D"
    # release_through stops at the buffer; drain empties the rest.
    d, e = Work("d"), Work("e")
    queue.push(d, "D2")
    queue.push(e, "E")
    queue.release_through("D2")
    assert released[-1] == "D2" and len(queue) == 1
    queue.release_through("not pending")
    assert len(queue) == 1
    queue.drain()
    assert released[-1] == "E" and len(queue) == 0
    # A handle without is_completed counts as in flight.
    assert not schedule._send_handle_completed(object())


# ---------------------------------------------------------------------------
# Multi-GPU test: real interleaved schedule, flag off vs on.
# ---------------------------------------------------------------------------


class _Chunk(torch.nn.Module):
    def __init__(self, config, hidden):
        super().__init__()
        self.config = config
        self.model_type = ModelType.encoder_or_decoder
        self.linear = torch.nn.Linear(hidden, hidden)
        self.input_tensor = None

    def set_input_tensor(self, input_tensor):
        if isinstance(input_tensor, list):
            input_tensor = input_tensor[0]
        self.input_tensor = input_tensor

    def forward(self, batch):
        x = batch if self.input_tensor is None else self.input_tensor
        return torch.tanh(self.linear(x))


class _TrackedWork:
    def __init__(self, work):
        self.work, self.num_waits = work, 0

    def is_completed(self):
        return self.work.is_completed()

    def wait(self):
        self.num_waits += 1
        return self.work.wait()


def _run_real_interleaved_schedule(monkeypatch, *, async_send, warmup_flush, max_pending):
    from megatron.core.pipeline_parallel import get_forward_backward_func
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator

    pp_size, vpp_size, num_microbatches = 2, 2, 4
    seq, mbs, hidden = 8, 2, 16
    config = ModelParallelConfig(
        pipeline_model_parallel_size=pp_size,
        virtual_pipeline_model_parallel_size=vpp_size,
        pipeline_dtype=torch.float32,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        overlap_p2p_comm_warmup_flush=warmup_flush,
        deallocate_pipeline_outputs=True,
        async_pipeline_send_completion=async_send,
        async_pipeline_send_max_pending=max_pending,
    )
    config.hidden_size = hidden

    torch.manual_seed(1234 + Utils.rank)
    chunks = [_Chunk(config, hidden).cuda() for _ in range(vpp_size)]
    generator = torch.Generator(device="cuda").manual_seed(4321)
    batches = [
        [torch.randn(seq, mbs, hidden, device="cuda", generator=generator) for _ in range(4)]
        for _ in range(vpp_size)
    ]

    def forward_step_func(data_iterator, model):
        output = model(next(data_iterator))

        def loss_func(output_tensor):
            loss = output_tensor.float().pow(2).mean()
            return loss, {"loss": loss.detach().clone()}

        return output, loss_func

    sent, works = [], []
    real_fwd = P2PCommunicator.send_forward_recv_forward
    real_bwd = P2PCommunicator.send_backward_recv_backward

    def track(result, overlap_p2p_comm, key):
        if overlap_p2p_comm:
            _, handles = result
            if handles and key in handles:
                handles[key] = _TrackedWork(handles[key])
                works.append(handles[key])
        return result

    def tracking_fwd(self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm=False):
        result = real_fwd(self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm)
        if output_tensor is not None:
            sent.append(output_tensor)
        return track(result, overlap_p2p_comm, "send_next")

    def tracking_bwd(self, input_tensor_grad, recv_next, tensor_shape, overlap_p2p_comm=False):
        result = real_bwd(self, input_tensor_grad, recv_next, tensor_shape, overlap_p2p_comm)
        return track(result, overlap_p2p_comm, "send_prev")

    monkeypatch.setattr(P2PCommunicator, "send_forward_recv_forward", tracking_fwd)
    monkeypatch.setattr(P2PCommunicator, "send_backward_recv_backward", tracking_bwd)

    losses = get_forward_backward_func()(
        forward_step_func=forward_step_func,
        data_iterator=[iter(b) for b in batches],
        model=chunks,
        num_microbatches=num_microbatches,
        seq_length=seq,
        micro_batch_size=mbs,
        forward_only=False,
    )
    torch.cuda.synchronize()

    assert sent, "the schedule should send forward outputs"
    assert all(t.numel() == 1 for t in sent), [tuple(t.shape) for t in sent]
    assert works, "the schedule should issue overlapped sends"
    assert all(w.num_waits == 1 for w in works), [w.num_waits for w in works]
    grads = [p.grad.detach().clone() for c in chunks for p in c.parameters()]
    return [d["loss"] for d in losses], grads


@pytest.mark.skipif(
    Utils.world_size < 2 or Utils.world_size % 2 != 0,
    reason="Needs an even number of GPUs for PP=2.",
)
@pytest.mark.parametrize("max_pending", [1, 2])
@pytest.mark.parametrize("warmup_flush", [False, True])
def test_async_send_completion_matches_default(monkeypatch, warmup_flush, max_pending):
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
    )
    try:
        results = {}
        for async_send in (False, True):
            with monkeypatch.context() as m:
                results[async_send] = _run_real_interleaved_schedule(
                    m, async_send=async_send, warmup_flush=warmup_flush, max_pending=max_pending
                )
        losses_off, grads_off = results[False]
        losses_on, grads_on = results[True]
        assert len(losses_off) == len(losses_on)
        for a, b in zip(losses_off, losses_on):
            assert torch.equal(a, b)
        assert len(grads_off) == len(grads_on)
        for a, b in zip(grads_off, grads_on):
            assert torch.equal(a, b)
    finally:
        Utils.destroy_model_parallel()
