# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Tests for ModelParallelConfig.defer_pipeline_output_deallocation.

The interleaved schedule with overlap_p2p_comm=True and deallocate_pipeline_outputs=True
normally waits on every forward send right after issuing it. The deferred mode skips that
wait. It frees each sent output after the wait on its send that already precedes the next
forward send.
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
# CPU-level ordering test: one PP rank in isolation with fake p2p handles.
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
    def __init__(self, log, name):
        self.log, self.name, self.num_waits = log, name, 0

    def wait(self):
        self.num_waits += 1
        self.log.append(("wait", self.name))


class _FakeCommunicator:
    """Records every send and hands out fake handles. Receives return fresh tensors."""

    def __init__(self, config, rank, size, log):
        self.config = config
        self.pp_group = _FakeGroup(rank, size)
        self.virtual_pipeline_model_parallel_size = config.virtual_pipeline_model_parallel_size
        self.log = log
        self.works = []
        # tensor id -> (tensor, work or None for a blocking send)
        self.sent_outputs = {}

    def _work(self, kind):
        work = _FakeWork(self.log, f"{kind}{len(self.works)}")
        self.works.append(work)
        return work

    def recv_forward(self, tensor_shape, is_first_stage):
        return None if is_first_stage else torch.ones(tensor_shape)

    def recv_backward(self, tensor_shape, is_last_stage):
        return None if is_last_stage else torch.ones(tensor_shape)

    def send_forward_recv_forward(
        self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm=False
    ):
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
        handles = {}
        if input_tensor_grad is not None and overlap_p2p_comm:
            handles["send_prev"] = self._work("send_prev")
        recv = torch.ones(tensor_shape) if recv_next else None
        if recv_next and overlap_p2p_comm:
            handles["recv_next"] = self._work("recv_next")
        if not overlap_p2p_comm:
            return recv
        return recv, handles


def _run_fake_interleaved_schedule(
    monkeypatch, *, pp_rank, warmup_flush, forward_only, deallocate, defer
):
    pp_size, vpp_size, num_microbatches = 2, 2, 4
    log = []
    config = ModelParallelConfig(
        pipeline_model_parallel_size=pp_size,
        virtual_pipeline_model_parallel_size=vpp_size,
        pipeline_dtype=torch.float32,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        overlap_p2p_comm_warmup_flush=warmup_flush,
        deallocate_pipeline_outputs=deallocate,
        defer_pipeline_output_deallocation=defer,
    )
    config.hidden_size = _HIDDEN
    comm = _FakeCommunicator(config, pp_rank, pp_size, log)

    # Keep every forward output alive so the ids in the log stay unique.
    forward_outputs = []

    def fake_forward_step(*args, is_last_stage=False, **kwargs):
        log.append(("forward",))
        # The loss on the last virtual stage is a scalar and is never sent.
        out = torch.ones(()) if is_last_stage else torch.ones(_SEQ, _MBS, _HIDDEN)
        forward_outputs.append(out)
        return out, torch.tensor(1)

    backward_numels = []

    def fake_backward_step(input_tensor, output_tensor, output_tensor_grad, config):
        log.append(("backward", id(output_tensor)))
        # Mirrors custom_backward(): the output must already be pseudo-freed.
        backward_numels.append(output_tensor.numel())
        return None if input_tensor is None else torch.ones(_SEQ, _MBS, _HIDDEN)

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
        if event[0] in ("send", "dealloc", "backward"):
            event = (event[0], ids.setdefault(event[1], len(ids))) + event[2:]
        out.append(event)
    return out


_CASES = [
    (pp_rank, warmup_flush, forward_only)
    for pp_rank in (0, 1)
    for warmup_flush in (False, True)
    for forward_only in (False, True)
]


@pytest.mark.parametrize("pp_rank,warmup_flush,forward_only", _CASES)
def test_deferred_output_dealloc_ordering(monkeypatch, pp_rank, warmup_flush, forward_only):
    results = {}
    for defer in (False, True):
        with monkeypatch.context() as m:
            results[defer] = _run_fake_interleaved_schedule(
                m,
                pp_rank=pp_rank,
                warmup_flush=warmup_flush,
                forward_only=forward_only,
                deallocate=True,
                defer=defer,
            )

    for defer, (log, comm, backward_numels) in results.items():
        overlapped = [(t, w) for t, w in comm.sent_outputs.values() if w is not None]
        assert comm.sent_outputs, "the schedule should send forward outputs"

        # Every send handle is waited exactly once: none is left pending at the end.
        for work in comm.works:
            if work.name.startswith("send_next"):
                assert work.num_waits == 1, (defer, work.name, work.num_waits)

        # Every sent output ends up pseudo-freed, and never before its send was waited on.
        for tensor, work in comm.sent_outputs.values():
            assert tensor.numel() == 1, (defer, tuple(tensor.shape))
            dealloc_idx = log.index(("dealloc", id(tensor)))
            if work is not None:
                assert log.index(("wait", work.name)) < dealloc_idx, (defer, work.name)

        # Backward only sees pseudo-freed outputs (custom_backward requirement).
        assert all(numel == 1 for numel in backward_numels), (defer, backward_numels)

        # Where each send is waited on.
        for tensor, work in overlapped:
            send_idx = log.index(("send", id(tensor), work.name))
            wait_idx = log.index(("wait", work.name))
            between = [event[0] for event in log[send_idx + 1 : wait_idx]]
            later_forward = any(event[0] == "forward" for event in log[send_idx + 1 :])
            if not defer:
                # Today's behaviour: the wait comes right after the send.
                assert "forward" not in between and "backward" not in between, between
            elif later_forward:
                # Deferred: the next forward runs and the next forward send is issued
                # before this send is waited on.
                assert "forward" in between, between
                first_forward = between.index("forward")
                assert "fsr" in between[first_forward + 1 :], between
            # The last forward send of the step is waited on after the steady loop. The
            # dealloc and backward-numel checks above cover that it is freed before its
            # backward runs.

    # The flag changes only when sends are waited on and outputs are freed.
    def compute_order(log):
        return [e for e in _normalized(log) if e[0] in ("forward", "backward", "send")]

    assert compute_order(results[False][0]) == compute_order(results[True][0])


@pytest.mark.parametrize("pp_rank,warmup_flush,forward_only", _CASES)
def test_defer_flag_is_noop_without_output_deallocation(
    monkeypatch, pp_rank, warmup_flush, forward_only
):
    logs = {}
    for defer in (False, True):
        with monkeypatch.context() as m:
            logs[defer], _, _ = _run_fake_interleaved_schedule(
                m,
                pp_rank=pp_rank,
                warmup_flush=warmup_flush,
                forward_only=forward_only,
                deallocate=False,
                defer=defer,
            )
    assert _normalized(logs[False]) == _normalized(logs[True])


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
    def __init__(self, work, events, index):
        self.work, self.num_waits = work, 0
        self.events, self.index = events, index

    def wait(self):
        self.num_waits += 1
        self.events.append(("wait", self.index))
        return self.work.wait()


def _run_real_interleaved_schedule(monkeypatch, *, defer, warmup_flush):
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
        defer_pipeline_output_deallocation=defer,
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

    sent, works, events = [], [], []
    real_send = P2PCommunicator.send_forward_recv_forward

    def tracking_send(self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm=False):
        events.append(("fsr",))
        result = real_send(self, output_tensor, recv_prev, tensor_shape, overlap_p2p_comm)
        if output_tensor is not None:
            sent.append(output_tensor)
        if overlap_p2p_comm:
            recv, handles = result
            if handles and "send_next" in handles:
                work = _TrackedWork(handles["send_next"], events, len(works))
                handles["send_next"] = work
                works.append(work)
                events.append(("send", work.index))
            return recv, handles
        return result

    monkeypatch.setattr(P2PCommunicator, "send_forward_recv_forward", tracking_send)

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
    assert all(w.num_waits == 1 for w in works), [w.num_waits for w in works]

    # Check that the flag actually moves each send wait. A forward send call ("fsr") is
    # issued for every forward pass of a non-first virtual stage, sending or not.
    assert works, "the schedule should issue overlapped forward sends"
    for work in works:
        send_idx = events.index(("send", work.index))
        wait_idx = events.index(("wait", work.index))
        later_fsr = [i for i, e in enumerate(events) if e[0] == "fsr" and i > send_idx]
        if not defer:
            # Today's behaviour: waited on before the next forward send call.
            assert not later_fsr or wait_idx < later_fsr[0], (work.index, events)
        elif later_fsr:
            # Deferred: waited on only after the next forward send call was issued.
            assert wait_idx > later_fsr[0], (work.index, events)
    grads = [p.grad.detach().clone() for c in chunks for p in c.parameters()]
    return [d["loss"] for d in losses], grads


@pytest.mark.skipif(
    Utils.world_size < 2 or Utils.world_size % 2 != 0,
    reason="Needs an even number of GPUs for PP=2.",
)
@pytest.mark.parametrize("warmup_flush", [False, True])
def test_deferred_output_dealloc_matches_default(monkeypatch, warmup_flush):
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
    )
    try:
        results = {}
        for defer in (False, True):
            with monkeypatch.context() as m:
                results[defer] = _run_real_interleaved_schedule(
                    m, defer=defer, warmup_flush=warmup_flush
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
