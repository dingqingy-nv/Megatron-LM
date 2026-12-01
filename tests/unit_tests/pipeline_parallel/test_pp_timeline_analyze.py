# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU test of pp_timeline_analyze on a synthetic two-stage timeline (no torch needed)."""

import importlib.util
import json
import os

import pytest

_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "megatron",
    "core",
    "pipeline_parallel",
    "pp_timeline_analyze.py",
)
_spec = importlib.util.spec_from_file_location("pp_timeline_analyze", _PATH)
pta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pta)


def _ev(name, t, kind="step", chunk=None, mb=None, seq=None, peer=None):
    row = {"name": name, "kind": kind, "chunk": chunk, "mb": mb, "t_ms": t}
    if seq is not None:
        row.update(seq=seq, peer=peer)
    return row


def _span(kind, mb, t0, t1):
    return [_ev(f"{kind}_start", t0, kind, 0, mb), _ev(f"{kind}_end", t1, kind, 0, mb)]


def _write(tmp_path, rank, pp_rank, events, host_t0_ns=1_000_000_000):
    payload = {
        "version": 1,
        "iteration": 6,
        "host_t0_ns": host_t0_ns,
        "host_t1_ns": host_t0_ns,
        "rank_info": {
            "global_rank": rank,
            "pp_rank": pp_rank,
            "pp_size": 2,
            "vp_size": 1,
            "num_microbatches": 2,
            "tp_rank": 0,
            "cp_rank": 0,
            "dp_rank": 0,
            "ep_rank": 0,
        },
        "events": events,
    }
    with open(tmp_path / f"rank{rank}_iter6.json", "w") as f:
        json.dump(payload, f)


@pytest.fixture
def timeline_dir(tmp_path):
    # Stage 0: F0 F1, waits for stage 1's grads, B0 B1, finalize.
    s0 = [_ev("step_start", 0.0)]
    s0 += _span("F", 0, 0.0, 10.0) + [_ev("p2p_issue", 10.0, "send_next", seq=0, peer=1)]
    s0 += _span("F", 1, 10.0, 20.0) + [_ev("p2p_issue", 20.0, "send_next", seq=1, peer=1)]
    s0 += [_ev("p2p_issue", 20.0, "recv_next", seq=0, peer=1)]
    s0 += [_ev("p2p_wait", 32.0, "recv_next", seq=0, peer=1)]
    s0 += _span("B", 0, 33.0, 53.0)
    s0 += [_ev("p2p_issue", 33.0, "recv_next", seq=1, peer=1)]
    s0 += [_ev("p2p_wait", 53.5, "recv_next", seq=1, peer=1)]
    s0 += _span("B", 1, 54.0, 74.0)
    s0 += [_ev("finalize_start", 74.0, "finalize"), _ev("finalize_end", 78.0, "finalize")]
    s0 += [_ev("step_end", 80.0)]
    # Stage 1: waits for stage 0's activations, F0 B0, F1 B1, finalize.
    s1 = [_ev("step_start", 0.0), _ev("p2p_issue", 0.0, "recv_prev", seq=0, peer=0)]
    s1 += [_ev("p2p_wait", 11.0, "recv_prev", seq=0, peer=0)]
    s1 += _span("F", 0, 12.0, 22.0) + _span("B", 0, 22.0, 30.0)
    s1 += [_ev("p2p_issue", 30.0, "send_prev", seq=0, peer=0)]
    s1 += [_ev("p2p_wait", 30.5, "recv_prev", seq=1, peer=0)]
    s1 += _span("F", 1, 31.0, 41.0) + _span("B", 1, 41.0, 49.0)
    s1 += [_ev("p2p_issue", 49.0, "send_prev", seq=1, peer=0)]
    s1 += [_ev("finalize_start", 49.0, "finalize"), _ev("finalize_end", 55.0, "finalize")]
    s1 += [_ev("step_end", 56.0)]
    _write(tmp_path, 0, 0, s0)
    _write(tmp_path, 1, 1, s1)
    return tmp_path


def test_stage_breakdown_sums_to_step(timeline_dir):
    rep = pta.analyze(str(timeline_dir), 6)
    assert rep["stage_ranks"] == {0: 0, 1: 1}
    st0, st1 = rep["stages"]
    for st in (st0, st1):
        assert abs(st["check"]) < 1e-9
    assert st0["step_ms"] == pytest.approx(80.0)
    assert st0["busy_F"] == pytest.approx(20.0)
    assert st0["busy_B"] == pytest.approx(40.0)
    assert st0["idle"] == pytest.approx(14.0)
    assert st0["tail"]["total"] == pytest.approx(6.0)
    assert st0["tail"]["finalize"] == pytest.approx(4.0)
    assert st0["tail"]["after_finalize"] == pytest.approx(2.0)

    # Stage 0's long gap waited on stage 1's first gradient.
    big = max(st0["gaps"], key=lambda g: g["dur"])
    assert big["cause"] == "recv_next#0<-stage1"
    assert big["wait"] == pytest.approx(12.0)
    assert big["launch"] == pytest.approx(1.0)
    assert big["phase"] == "fill"
    assert big["late"] == pytest.approx(10.0)  # stage 1 sent 10 ms after stage 0 was ready

    # Stage 1's head gap waited on stage 0's first activation.
    head = st1["gaps"][0]
    assert head["cause"] == "recv_prev#0<-stage0"
    assert head["wait"] == pytest.approx(11.0)
    causes = st1["idle_by_cause"]
    assert causes["wait recv_prev (peer stage 0)"] == pytest.approx(11.5)
    assert causes["launch after wait"] == pytest.approx(1.5)
    assert st1["busy"] + st1["idle"] == pytest.approx(49.0)
    assert st1["tail"]["total"] == pytest.approx(7.0)


def test_critical_path_sums_to_global_step(timeline_dir):
    rep = pta.analyze(str(timeline_dir), 6)
    cp = rep["critical_path"]
    assert rep["step_ms_global"] == pytest.approx(80.0)
    assert sum(cp["totals"].values()) == pytest.approx(80.0)
    totals = cp["totals"]
    assert totals["compute F"] == pytest.approx(20.0)  # stage0 F0 + stage1 F0
    assert totals["compute B"] == pytest.approx(48.0)  # stage1 B0 + stage0 B0, B1
    assert totals["p2p recv_prev"] == pytest.approx(1.0)
    assert totals["p2p recv_next"] == pytest.approx(2.5)
    assert totals["launch"] == pytest.approx(2.5)
    assert totals["tail"] == pytest.approx(6.0)
    labels = [s["label"] for s in cp["segments"]]
    assert "compute F stage1" in labels and "p2p recv_next stage1->stage0" in labels
    # Segments are contiguous.
    segs = cp["segments"]
    for a, b in zip(segs, segs[1:]):
        assert a["end"] == pytest.approx(b["start"])


def test_host_clock_alignment_and_report(timeline_dir, capsys):
    # Shift stage 1's host clock by +2 ms; its events move later on the common clock.
    path = timeline_dir / "rank1_iter6.json"
    payload = json.loads(path.read_text())
    payload["host_t0_ns"] += 2_000_000
    path.write_text(json.dumps(payload))
    rep = pta.analyze(str(timeline_dir), 6)
    assert rep["step_ms_global"] == pytest.approx(80.0)
    assert rep["stages"][0]["gaps"][0]["late"] == pytest.approx(12.0)
    assert pta.main([str(timeline_dir), "--iter", "6"]) == 0
    out = capsys.readouterr().out
    assert "critical path" in out and "stage 1 (rank 1)" in out


def _ev_h(name, t, h, **kw):
    row = _ev(name, t, **kw)
    row["h_ms"] = h
    return row


@pytest.fixture
def two_wait_dir(tmp_path):
    """Stage 1's steady gap holds a send wait (long) followed by a receive wait (short)."""
    s0 = [_ev("step_start", 0.0)]
    s0 += _span("F", 0, 0.0, 10.0) + [_ev("p2p_issue", 10.0, "send_next", seq=0, peer=1)]
    s0 += _span("F", 1, 10.0, 20.0) + [_ev("p2p_issue", 20.0, "send_next", seq=1, peer=1)]
    s0 += [_ev("step_end", 30.0)]
    s1 = [_ev("step_start", 0.0), _ev("p2p_issue", 0.0, "recv_prev", seq=0, peer=0)]
    s1 += [_ev("p2p_wait", 11.0, "recv_prev", seq=0, peer=0)]
    s1 += _span("F", 0, 12.0, 17.0)
    s1 += [_ev("p2p_issue", 17.0, "send_next", seq=0, peer=0)]
    s1 += [_ev("p2p_issue", 17.0, "recv_prev", seq=1, peer=0)]
    s1 += [_ev("p2p_wait", 28.0, "send_next", seq=0, peer=0)]
    s1 += [_ev("p2p_wait", 28.01, "recv_prev", seq=1, peer=0)]
    s1 += _span("F", 1, 28.5, 35.0)
    s1 += [_ev("step_end", 36.0)]
    _write(tmp_path, 0, 0, s0)
    _write(tmp_path, 1, 1, s1)
    return tmp_path


def test_gap_split_across_waits(two_wait_dir):
    rep = pta.analyze(str(two_wait_dir), 6)
    st1 = rep["stages"][1]
    assert abs(st1["check"]) < 1e-9
    gap = [g for g in st1["gaps"] if g["start"] == pytest.approx(17.0)][0]
    assert gap["cause"] == "send_next#0->stage0"
    assert "producer" not in gap  # sends have no producer
    waits = {w["wait"]: w["ms"] for w in gap["waits"]}
    assert waits["send_next#0->stage0"] == pytest.approx(11.0)
    assert waits["recv_prev#1<-stage0"] == pytest.approx(0.01)
    assert gap["launch"] == pytest.approx(0.49)
    causes = st1["idle_by_cause"]
    assert causes["wait send_next (to stage 0)"] == pytest.approx(11.0)
    assert causes["wait recv_prev (peer stage 0)"] == pytest.approx(11.01)

    cp = rep["critical_path"]
    assert sum(cp["totals"].values()) == pytest.approx(rep["step_ms_global"])
    # The long send wait keeps the path on stage 1; no edge to stage 0's send_next#1.
    assert cp["totals"]["p2p send_next (send wait)"] == pytest.approx(11.0)
    assert cp["totals"]["p2p recv_prev"] == pytest.approx(1.01)
    late_edges = [
        s for s in cp["segments"] if "stage0->stage1" in s["label"] and s["start"] >= 17.0
    ]
    assert not late_edges


def test_host_bound_gap_not_charged_to_p2p(two_wait_dir):
    # The host enqueued the send wait's record only at 27.99 ms: the GPU waited on the host.
    path = two_wait_dir / "rank1_iter6.json"
    payload = json.loads(path.read_text())
    for e in payload["events"]:
        if e["name"] == "p2p_wait" and e["kind"] == "send_next":
            e["h_ms"] = 27.99
        else:
            e["h_ms"] = min(e["t_ms"], 0.0) if e["name"] != "step_start" else 0.0
    path.write_text(json.dumps(payload))
    rep = pta.analyze(str(two_wait_dir), 6)
    st1 = rep["stages"][1]
    assert abs(st1["check"]) < 1e-9
    gap = [g for g in st1["gaps"] if g["start"] == pytest.approx(17.0)][0]
    assert gap["host"] == pytest.approx(10.99)
    assert gap["wait"] == pytest.approx(0.02)
    assert gap["host_frac"] > 0.9
    assert st1["idle_host_bound"] == pytest.approx(10.99)
    assert st1["idle_by_cause"]["host-bound (GPU waited on host enqueue)"] == pytest.approx(10.99)
    cp = rep["critical_path"]
    assert sum(cp["totals"].values()) == pytest.approx(rep["step_ms_global"])
    assert cp["totals"]["host"] == pytest.approx(10.99)
    assert "p2p send_next (send wait)" in cp["totals"]
    assert cp["totals"]["p2p send_next (send wait)"] == pytest.approx(0.01)


def test_skew_warning(two_wait_dir):
    path = two_wait_dir / "rank0_iter6.json"
    payload = json.loads(path.read_text())
    payload["host_t0_ns"] += 2_000_000  # stage 0's send_next#0 now issues at 12 > wait at 11
    path.write_text(json.dumps(payload))
    rep = pta.analyze(str(two_wait_dir), 6)
    assert rep["skew"]["violations"] >= 1
    assert rep["skew"]["max_ms"] == pytest.approx(1.0)
    assert any("clock skew" in w for w in rep["warnings"])


def test_zero_span_warning(tmp_path):
    _write(tmp_path, 0, 0, [_ev("step_start", 0.0), _ev("step_end", 5.0)])
    rep = pta.analyze(str(tmp_path), 6)
    assert any("no forward/backward spans" in w for w in rep["warnings"])
