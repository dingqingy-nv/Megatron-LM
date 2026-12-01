# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the DSV4_PP_TIMELINE schedule recorder (CPU, fake P2P and fake CUDA events)."""

import json

import pytest

from megatron.core.pipeline_parallel import pp_timeline, pp_timeline_analyze
from tests.unit_tests.pipeline_parallel.test_deferred_pipeline_output_dealloc import (
    _FakeWork,
    _run_fake_interleaved_schedule,
)


def test_parse_steps():
    assert pp_timeline.parse_steps("6-7") == {6, 7}
    assert pp_timeline.parse_steps("3") == {3}
    assert pp_timeline.parse_steps("1, 4-5") == {1, 4, 5}


@pytest.mark.parametrize("pp_rank", [0, 1])
def test_noop_when_env_unset(monkeypatch, pp_rank):
    monkeypatch.delenv(pp_timeline.ENV_DIR, raising=False)

    def fail(*args, **kwargs):
        raise AssertionError("recorder must not be created when DSV4_PP_TIMELINE is unset")

    monkeypatch.setattr(pp_timeline, "PPTimeline", fail)
    monkeypatch.setattr(pp_timeline, "_new_event", fail)
    monkeypatch.setattr(pp_timeline, "_synchronize", fail)
    calls_before = pp_timeline._train_calls

    log, comm, _ = _run_fake_interleaved_schedule(
        monkeypatch,
        pp_rank=pp_rank,
        warmup_flush=False,
        forward_only=False,
        deallocate=True,
        defer=True,
    )
    assert pp_timeline._train_calls == calls_before
    assert comm.works and all(type(w) is _FakeWork for w in comm.works)
    assert all(w.num_waits == 1 for w in comm.works if w.name.startswith("send_next"))


def test_not_recorded_under_capture(monkeypatch, tmp_path):
    monkeypatch.setenv(pp_timeline.ENV_DIR, str(tmp_path))
    monkeypatch.setenv(pp_timeline.ENV_STEPS, "1")
    monkeypatch.setattr(pp_timeline, "_train_calls", 0)
    monkeypatch.setattr(pp_timeline, "_is_capturing", lambda: True)

    def fail(*args, **kwargs):
        raise AssertionError("no sync or event while the schedule is being captured")

    monkeypatch.setattr(pp_timeline, "_synchronize", fail)
    monkeypatch.setattr(pp_timeline, "_new_event", fail)
    assert pp_timeline.maybe_begin_step(None, None, None, 4, 2, forward_only=False) is None


class _FakeEvent:
    clock = [0.0]

    def __init__(self, *args, **kwargs):
        self.t = None

    def record(self, stream=None):
        _FakeEvent.clock[0] += 1.0
        self.t = _FakeEvent.clock[0]

    def elapsed_time(self, other):
        return other.t - self.t


@pytest.mark.parametrize("warmup_flush", [False, True])
def test_records_one_step(monkeypatch, tmp_path, warmup_flush):
    monkeypatch.setenv(pp_timeline.ENV_DIR, str(tmp_path))
    monkeypatch.setenv(pp_timeline.ENV_STEPS, "2")
    monkeypatch.setattr(pp_timeline, "_train_calls", 0)
    monkeypatch.setattr(pp_timeline, "_new_event", _FakeEvent)
    monkeypatch.setattr(pp_timeline, "_synchronize", lambda: None)
    monkeypatch.setattr(pp_timeline, "_is_capturing", lambda: False)

    def run(forward_only=False):
        with monkeypatch.context() as m:
            return _run_fake_interleaved_schedule(
                m,
                pp_rank=1,
                warmup_flush=warmup_flush,
                forward_only=forward_only,
                deallocate=True,
                defer=True,
            )

    run()  # iteration 1: not selected
    assert not list(tmp_path.iterdir())
    run(forward_only=True)  # evaluation does not count
    _, comm, _ = run()  # iteration 2: recorded
    # The rank number is 0 unless another test initialized torch.distributed.
    files = list(tmp_path.glob("rank*_iter*.json"))
    assert len(files) == 1 and files[0].name.endswith("_iter2.json"), files

    # The wrapped handles still wait the real ones exactly once.
    assert all(w.num_waits == 1 for w in comm.works if w.name.startswith("send_next"))

    payload = json.loads(files[0].read_text())
    # Events come from the pre-allocated pool; every row carries its host enqueue time.
    assert payload["event_pool_fallbacks"] == 0
    assert payload["event_pool_size"] >= 4 * 2 * 12
    assert all(e["h_ms"] is not None for e in payload["events"])
    info = payload["rank_info"]
    assert (info["pp_rank"], info["pp_size"], info["vp_size"]) == (1, 2, 2)
    assert info["num_microbatches"] == 4
    events = payload["events"]
    names = [e["name"] for e in events]
    assert names[0] == "step_start" and names[-1] == "step_end"
    starts = {
        (e["kind"], e["chunk"], e["mb"]) for e in events if e["name"] in ("F_start", "B_start")
    }
    assert starts == {(k, c, m) for k in "FB" for c in (0, 1) for m in range(4)}
    assert names.count("F_end") == 8 and names.count("B_end") == 8

    issues = {(e["kind"], e["seq"]): e for e in events if e["name"] == "p2p_issue"}
    waits = [e for e in events if e["name"] == "p2p_wait"]
    assert {e["kind"] for e in issues.values()} == {
        "send_next",
        "recv_prev",
        "send_prev",
        "recv_next",
    }
    assert waits
    for w in waits:
        issue = issues[(w["kind"], w["seq"])]
        assert w["t_ms"] >= issue["t_ms"]
        assert w["peer"] == 0  # both neighbours of stage 1 are stage 0 for PP=2
    # Every receive, and every forward send, is waited on.
    waited = {(w["kind"], w["seq"]) for w in waits}
    for key in issues:
        if key[0] != "send_prev":
            assert key in waited, key

    rep = pp_timeline_analyze.analyze(str(tmp_path), 2)
    (stage,) = rep["stages"]
    assert abs(stage["check"]) < 1e-9
