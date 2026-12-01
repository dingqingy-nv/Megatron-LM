# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Analyze the per-rank JSON timelines written by ``pp_timeline`` (stdlib only, no torch).

Usage::

    python -m megatron.core.pipeline_parallel.pp_timeline_analyze <dir> [--iter N]
        [--key tp_rank=0,cp_rank=3] [--json out.json] [--max-gaps 10]

or run the file directly with ``python pp_timeline_analyze.py <dir>``.

One rank per pipeline stage is analyzed. By default these are the ranks whose non-PP
coordinates (tp/cp/dp/ep ranks) equal those of the lowest global rank in stage 0, so the
chosen ranks are P2P peers of each other. ``--key`` picks other coordinates. A one-line
summary of every rank of the iteration is printed as well.

Clocks: each rank's GPU timestamps are offsets from its ``step_start`` event, which was
recorded right after a device sync and paired with the host wall clock. Stages are placed
on that host clock (NTP-level skew, fine for ms-scale analysis).

Per stage the report gives:

* busy: the sum of forward and backward spans (``F_start``..``F_end``,
  ``B_start``..``B_end``);
* idle: every gap before or between passes, split in program order. Each event recorded
  inside the gap (P2P issues and waits) closes the time since the previous one, and the next
  pass start closes the last piece. Each piece is split with the closing event's host
  enqueue time: the part before it is ``host`` (the GPU had nothing queued and waited on the
  host: launch lag, Python, allocator), the rest is charged to the event: ``wait`` for a P2P
  wait (stream blocked on the transfer), ``launch`` for the pass start (GPU work after the
  last wait that is not inside a span), ``untimed`` for other events. Several waits in one
  gap (in the steady state the previous ``send_next`` wait and then the ``recv_next`` wait)
  are therefore charged separately. ``host_frac`` is the host-bound fraction of a gap. The
  gap's ``cause`` is the wait with the largest charged time (``recv_prev#n<-stageK`` for a
  receive, ``send_next#n->stageK`` for a send). For a receive the matching send on the peer
  stage is shown, with its issue time relative to the gap start (``late``: the producer
  issued after this stage became ready). Files without host times (format version 1) charge
  everything to the events, as if the host were never behind;
* phases: ``fill`` (until the first backward starts), ``steady``, ``drain`` (after the last
  forward ends);
* tail: last backward end to step end, split into cooldown leftovers (last backward end to
  ``finalize_start``), finalize (``finalize_start``..``finalize_end``, DP grad sync etc.) and
  the rest (to ``step_end``).

busy + idle + tail equals the stage's step time.

Critical path: starting from the latest end of a compute pass over all stages, the path
walks backwards. Before each pass the gap is split as above, and the wait with the largest
charged time decides the edge: if it is a receive whose matching send was issued after this
stage's previous pass ended, and its charged time exceeds the gap's host-bound time, the path
jumps to the sending stage; otherwise it stays on the stage. Segments are labeled compute, p2p (send issue to the receiver's wait point, or the
charged wait time), launch, host, untimed and head/tail. They sum to the global step time
(earliest step start to latest step end). p2p time is issue-to-wait on the compute stream,
not wire time.

Clock skew: stages are aligned by NTP host clocks. Receives released before their send was
issued are reported as a skew warning with the worst amount; decisions closer than that are
uncertain. Stages without spans are reported as well.

P2P pairing: the n-th ``send_next`` of stage s pairs with the n-th ``recv_prev`` of stage
(s+1) mod PP; the n-th ``send_prev`` of stage s with the n-th ``recv_next`` of stage
(s-1) mod PP.
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

_PAIR = {"recv_prev": ("send_next", -1), "recv_next": ("send_prev", 1)}
_EPS = 1e-6
# Causality violations smaller than this are treated as event-record jitter.
_SKEW_TOL_MS = 0.005


def load_iteration(directory, iteration=None):
    """Load ``rank*_iter{iteration}.json`` files. Returns (iteration, list of payloads)."""
    files = glob.glob(os.path.join(directory, "rank*_iter*.json"))
    by_iter = defaultdict(list)
    for path in files:
        m = re.search(r"rank(\d+)_iter(\d+)\.json$", path)
        if m:
            by_iter[int(m.group(2))].append(path)
    if not by_iter:
        raise SystemExit(f"no rank*_iter*.json files in {directory}")
    if iteration is None:
        iteration = min(by_iter)
    if iteration not in by_iter:
        raise SystemExit(f"iteration {iteration} not found; have {sorted(by_iter)}")
    payloads = []
    for path in sorted(by_iter[iteration]):
        with open(path) as f:
            payloads.append(json.load(f))
    return iteration, payloads


_COORDS = ("tp_rank", "cp_rank", "dp_rank", "ep_rank")


def _coords(info):
    return tuple(info.get(k) for k in _COORDS)


def select_stage_ranks(payloads, key=None):
    """Pick one payload per pp stage whose non-PP coordinates match ``key``."""
    by_stage = defaultdict(list)
    for p in payloads:
        by_stage[p["rank_info"].get("pp_rank") or 0].append(p)
    for stage in by_stage:
        by_stage[stage].sort(key=lambda p: p["rank_info"]["global_rank"])
    if key is None:
        key = dict(zip(_COORDS, _coords(by_stage[min(by_stage)][0]["rank_info"])))
    chosen = {}
    for stage, plist in sorted(by_stage.items()):
        match = [p for p in plist if all(p["rank_info"].get(k) == v for k, v in key.items())]
        chosen[stage] = (match or plist)[0]
    return chosen


class Stage:
    """Timeline of one stage on the common clock (ms)."""

    def __init__(self, payload, origin_ms):
        self.info = payload["rank_info"]
        self.stage = self.info.get("pp_rank") or 0
        offset = payload["host_t0_ns"] / 1e6 - origin_ms
        self.has_host = False
        events = []
        for e in payload["events"]:
            h = e.get("h_ms")
            if h is not None:
                self.has_host = True
            events.append(dict(e, t=e["t_ms"] + offset, h=None if h is None else h + offset))
        # Stable sort: equal GPU times keep the file (program) order.
        self.events = sorted(events, key=lambda e: e["t"])
        for i, e in enumerate(self.events):
            e["_i"] = i
        self.start = self._first("step_start")
        self.end = self._first("step_end", default=self.events[-1]["t"])
        self.fin_start = self._first("finalize_start")
        self.fin_end = self._first("finalize_end")
        self.spans = []
        open_spans = {}
        for e in self.events:
            if e["name"] in ("F_start", "B_start"):
                open_spans[e["kind"]] = e
            elif e["name"] in ("F_end", "B_end") and e["kind"] in open_spans:
                s = open_spans.pop(e["kind"])
                self.spans.append(
                    {
                        "kind": e["kind"],
                        "chunk": s["chunk"],
                        "mb": s["mb"],
                        "start": s["t"],
                        "end": max(e["t"], s["t"]),
                        "start_event": s,
                    }
                )
        self.spans.sort(key=lambda s: s["start"])
        self.waits = [e for e in self.events if e["name"] == "p2p_wait"]
        self.issues = {}
        for e in self.events:
            if e["name"] == "p2p_issue":
                self.issues[(e["kind"], e["seq"])] = e
        self.wait_by_kind_seq = {(e["kind"], e["seq"]): e for e in self.waits}

    def _first(self, name, default=None):
        for e in self.events:
            if e["name"] == name:
                return e["t"]
        return default

    def first_b_start(self):
        """Start of the first backward pass."""
        return min((s["start"] for s in self.spans if s["kind"] == "B"), default=None)

    def last_f_end(self):
        """End of the last forward pass."""
        return max((s["end"] for s in self.spans if s["kind"] == "F"), default=None)

    def phase(self, t):
        """fill / steady / drain phase of time t."""
        fb, lf = self.first_b_start(), self.last_f_end()
        if fb is not None and t < fb - _EPS:
            return "fill"
        if lf is not None and t > lf + _EPS:
            return "drain"
        return "steady"

    def last_span_ending_by(self, t):
        """Latest pass that ended at or before t."""
        best = None
        for s in self.spans:
            if s["end"] <= t + _EPS and (best is None or s["end"] > best["end"]):
                best = s
        return best


def _producer(stages, stage, wait):
    """The send on the peer stage that fed ``wait`` (a receive), or None."""
    if wait is None or wait["kind"] not in _PAIR:
        return None
    send_kind, _ = _PAIR[wait["kind"]]
    peer = stages.get(wait.get("peer"))
    if peer is None:
        return None
    issue = peer.issues.get((send_kind, wait["seq"]))
    if issue is None:
        return None
    return peer.stage, issue


def _wait_label(e):
    """``recv_prev#3<-stage0`` for receives, ``send_next#3->stage1`` for sends."""
    arrow = "<-" if e["kind"].startswith("recv") else "->"
    return f"{e['kind']}#{e['seq']}{arrow}stage{e.get('peer')}"


def _wait_cause(e):
    if e["kind"].startswith("recv"):
        return f"wait {e['kind']} (peer stage {e.get('peer')})"
    return f"wait {e['kind']} (to stage {e.get('peer')})"


_SPAN_MARKS = ("F_start", "F_end", "B_start", "B_end")


def decompose_gap(st, g0, g1, closer):
    """Split the idle gap (g0, g1] of a stage into ordered pieces.

    Every event recorded in the gap (P2P issues and waits, other marks) closes the delta
    since the previous one; the pass start ``closer`` closes the last delta. Each delta is
    split with the closing event's host enqueue time ``h``: the part before ``h`` is
    ``host`` (the GPU had nothing queued, it waited on the host), the rest is charged to the
    event: ``wait`` for a P2P wait, ``launch`` for the pass start, ``untimed`` otherwise
    (GPU work that is not covered by a span). Without host times nothing is ``host``.

    Returns a list of dicts ``{start, end, cat, event}`` in time order.
    """
    # Events after the gap start and before the closing pass start in stream order.
    inside = [
        e
        for e in st.events
        if g0 < e["t"] and e["_i"] < closer["_i"] and e["name"] not in _SPAN_MARKS
    ]
    pieces = []
    prev = g0
    for e in inside + [closer]:
        t = min(max(e["t"], prev), g1) if e is not closer else g1
        d = t - prev
        h = e.get("h")
        host = min(max(h - prev, 0.0), d) if h is not None else 0.0
        if e is closer:
            cat = "launch"
        elif e["name"] == "p2p_wait":
            cat = "wait"
        else:
            cat = "untimed"
        if host > _EPS:
            pieces.append({"start": prev, "end": prev + host, "cat": "host", "event": e})
        if d - host > _EPS:
            pieces.append({"start": prev + host, "end": t, "cat": cat, "event": e})
        prev = t
    return pieces


def _dominant_wait(pieces):
    waits = [p for p in pieces if p["cat"] == "wait"]
    return max(waits, key=lambda p: p["end"] - p["start"]) if waits else None


def analyze_stage(stages, st):
    """Per-stage busy/idle/tail breakdown. Returns a dict."""
    gaps = []
    prev_end = st.start
    for span in st.spans:
        if span["start"] > prev_end + _EPS:
            gaps.append((prev_end, span["start"], span))
        prev_end = max(prev_end, span["end"])
    busy = {"F": 0.0, "B": 0.0}
    busy_phase = defaultdict(float)
    for s in st.spans:
        busy[s["kind"]] += s["end"] - s["start"]
        busy_phase[st.phase(s["start"])] += s["end"] - s["start"]
    idle_rows = []
    idle_by_cause = defaultdict(float)
    idle_phase = defaultdict(float)
    for g0, g1, nxt in gaps:
        pieces = decompose_gap(st, g0, g1, nxt["start_event"])
        had_wait = any(p["cat"] == "wait" for p in pieces)
        row = {
            "start": g0,
            "end": g1,
            "dur": g1 - g0,
            "phase": st.phase(g0),
            "next": f"{nxt['kind']}(c{nxt['chunk']},m{nxt['mb']})",
            "wait": 0.0,
            "host": 0.0,
            "launch": 0.0,
            "untimed": 0.0,
            "waits": [],
        }
        for p in pieces:
            d = p["end"] - p["start"]
            if p["cat"] == "wait":
                row["wait"] += d
                row["waits"].append({"wait": _wait_label(p["event"]), "ms": d})
                idle_by_cause[_wait_cause(p["event"])] += d
            elif p["cat"] == "host":
                row["host"] += d
                idle_by_cause["host-bound (GPU waited on host enqueue)"] += d
            elif p["cat"] == "launch":
                row["launch"] += d
                if had_wait:
                    idle_by_cause["launch after wait"] += d
                elif st.has_host:
                    idle_by_cause["untimed GPU work before pass (no P2P wait)"] += d
                else:
                    idle_by_cause["host (no P2P wait)"] += d
            else:
                row["untimed"] += d
                idle_by_cause[f"untimed GPU work before {p['event']['name']}"] += d
        row["host_frac"] = row["host"] / row["dur"] if row["dur"] > 0 else 0.0
        dom = _dominant_wait(pieces)
        if dom is not None:
            row["cause"] = _wait_label(dom["event"])
            prod = _producer(stages, st.stage, dom["event"])
            if prod is not None:
                peer_stage, issue = prod
                row["producer"] = f"stage{peer_stage} issue {issue['t'] - g0:+.3f}ms"
                row["late"] = issue["t"] - g0
        else:
            row["cause"] = "host" if row["host"] >= row["launch"] + row["untimed"] else "untimed"
        idle_phase[row["phase"]] += g1 - g0
        idle_rows.append(row)
    last_end = max((s["end"] for s in st.spans), default=st.start)
    last_b = max((s["end"] for s in st.spans if s["kind"] == "B"), default=last_end)
    tail = {"total": st.end - last_end}
    if st.fin_start is not None and st.fin_end is not None:
        tail["cooldown_leftover"] = max(st.fin_start - last_end, 0.0)
        tail["finalize"] = max(st.fin_end - st.fin_start, 0.0)
        tail["after_finalize"] = max(st.end - st.fin_end, 0.0)
    idle_total = sum(r["dur"] for r in idle_rows)
    return {
        "stage": st.stage,
        "global_rank": st.info.get("global_rank"),
        "step_ms": st.end - st.start,
        "busy_F": busy["F"],
        "busy_B": busy["B"],
        "busy": busy["F"] + busy["B"],
        "idle": idle_total,
        "idle_host_bound": sum(r["host"] for r in idle_rows),
        "has_host_times": st.has_host,
        "idle_by_cause": dict(idle_by_cause),
        "busy_by_phase": dict(busy_phase),
        "idle_by_phase": dict(idle_phase),
        "tail": tail,
        "last_backward_end": last_b,
        "gaps": idle_rows,
        "check": (busy["F"] + busy["B"] + idle_total + tail["total"]) - (st.end - st.start),
    }


def _piece_label(p, stage):
    if p["cat"] == "wait":
        e = p["event"]
        if e["kind"].startswith("recv"):
            return f"p2p {e['kind']} (in flight) ->stage{stage}"
        return f"p2p {e['kind']} (send wait) stage{stage}->stage{e.get('peer')}"
    return f"{p['cat']} stage{stage}"


def critical_path(stages):
    """Walk back from the latest pass end. Returns (segments, totals by label, length)."""
    g_start = min(s.start for s in stages.values())
    g_end = max(s.end for s in stages.values())
    end_stage = max(stages.values(), key=lambda s: max((x["end"] for x in s.spans), default=-1))
    span = end_stage.last_span_ending_by(float("inf"))
    segs = []
    if span is None:
        return [(g_start, g_end, "head")], {"head": g_end - g_start}, g_end - g_start

    t = span["end"]
    segs.append((t, g_end, f"tail (last pass end on stage{end_stage.stage} to global step end)"))
    st = end_stage
    guard = 0
    while span is not None and guard < 100000:
        guard += 1
        s0 = min(span["start"], t)
        segs.append((s0, t, f"compute {span['kind']} stage{st.stage}"))
        t = s0
        prev = None
        for x in st.spans:
            if x["end"] <= span["start"] + _EPS and x is not span:
                if prev is None or x["end"] > prev["end"]:
                    prev = x
        prev_end = prev["end"] if prev is not None else st.start
        pieces = []
        if span["start"] > prev_end + _EPS:
            pieces = decompose_gap(st, prev_end, span["start"], span["start_event"])
        # The wait that held the stage longest decides whom this stage waited on.
        dom = _dominant_wait(pieces)
        prod = _producer(stages, st.stage, dom["event"]) if dom is not None else None
        # Follow the producer only if the transfer, not the host, held this stage longer.
        host_ms = sum(p["end"] - p["start"] for p in pieces if p["cat"] == "host")
        blocked = dom is not None and dom["end"] - dom["start"] > host_ms
        if blocked and prod is not None and prod[1]["t"] > prev_end + _EPS:
            # Local pieces after the dominant wait, then the transfer back to the producer.
            dom_i = next(i for i, p in enumerate(pieces) if p is dom)
            for p in reversed(pieces[dom_i + 1 :]):
                a = min(p["start"], t)
                segs.append((a, t, _piece_label(p, st.stage)))
                t = a
            peer_stage, issue = prod
            ti = min(issue["t"], t)
            segs.append((ti, t, f"p2p {dom['event']['kind']} stage{peer_stage}->stage{st.stage}"))
            t = ti
            st = stages[peer_stage]
            span = st.last_span_ending_by(t)
            if span is None:
                t0 = max(min(st.start, t), g_start)
                segs.append((t0, t, f"head stage{st.stage}"))
                t = t0
                break
            te = min(span["end"], t)
            segs.append((te, t, f"host stage{st.stage}"))
            t = te
            continue
        for p in reversed(pieces):
            a = max(min(p["start"], t), prev_end if prev is not None else g_start)
            segs.append((a, t, _piece_label(p, st.stage)))
            t = a
        if prev is None:
            t0 = max(min(st.start, t), g_start)
            segs.append((t0, t, f"head stage{st.stage}"))
            t = t0
            break
        span = prev
    segs.append((g_start, t, "head (before path start)"))
    totals = defaultdict(float)
    for a, b, label in segs:
        if label.startswith("p2p"):
            key = "p2p " + label.split(" ")[1]
            if "(send wait)" in label:
                key += " (send wait)"
        else:
            key = label.split(" ")[0]
            if key == "compute":
                key = label.split(" stage")[0]
        totals[key] += max(b - a, 0.0)
    segs.reverse()
    return segs, dict(totals), g_end - g_start


def check_skew(stages):
    """Causality check of the cross-stage alignment.

    A receive cannot be released before its matching send was issued. Returns
    ``{"violations": n, "max_ms": worst amount, "pairs": n_checked}``; violations mean the
    host clocks of the stages are skewed by at least ``max_ms``.
    """
    n, worst, pairs = 0, 0.0, 0
    for st in stages.values():
        for w in st.waits:
            prod = _producer(stages, st.stage, w)
            if prod is None:
                continue
            pairs += 1
            early = prod[1]["t"] - w["t"]
            if early > _SKEW_TOL_MS:
                n += 1
                worst = max(worst, early)
    return {"violations": n, "max_ms": worst, "pairs": pairs}


def per_rank_summary(payloads):
    """One line per rank: step, busy, idle, tail (each rank on its own clock)."""
    rows = []
    for p in sorted(payloads, key=lambda p: p["rank_info"]["global_rank"]):
        st = Stage(p, p["host_t0_ns"] / 1e6)
        busy = sum(s["end"] - s["start"] for s in st.spans)
        last_end = max((s["end"] for s in st.spans), default=st.start)
        step = st.end - st.start
        rows.append(
            {
                "global_rank": st.info["global_rank"],
                "pp_rank": st.stage,
                "step_ms": step,
                "busy_ms": busy,
                "idle_ms": last_end - st.start - busy,
                "tail_ms": st.end - last_end,
            }
        )
    return rows


def analyze(directory, iteration=None, key=None):
    """Load and analyze one iteration. Returns a JSON-serializable report."""
    iteration, payloads = load_iteration(directory, iteration)
    chosen = select_stage_ranks(payloads, key)
    origin = min(p["host_t0_ns"] / 1e6 for p in chosen.values())
    stages = {s: Stage(p, origin) for s, p in chosen.items()}
    per_stage = [analyze_stage(stages, stages[s]) for s in sorted(stages)]
    segs, totals, length = critical_path(stages)
    warnings = []
    for st in stages.values():
        if not st.spans:
            warnings.append(
                f"stage {st.stage}: no forward/backward spans recorded (combined 1F1B / EP-overlap"
                " path is not timed); its idle time is not attributable"
            )
        if not st.has_host:
            warnings.append(
                f"stage {st.stage}: no host enqueue times (old format); host lag is not separated"
                " from P2P waits"
            )
    skew = check_skew(stages)
    if skew["violations"]:
        warnings.append(
            f"clock skew: {skew['violations']} of {skew['pairs']} receives released before their"
            f" send was issued (up to {skew['max_ms']:.3f} ms); cross-stage 'late' values and"
            " critical-path edges are uncertain by about that much"
        )
    return {
        "iteration": iteration,
        "num_ranks": len(payloads),
        "stage_ranks": {s: p["rank_info"]["global_rank"] for s, p in chosen.items()},
        "step_ms_global": length,
        "stages": per_stage,
        "critical_path": {
            "totals": totals,
            "segments": [{"start": a, "end": b, "label": lab} for a, b, lab in segs],
        },
        "per_rank": per_rank_summary(payloads),
        "skew": skew,
        "warnings": warnings,
    }


def format_report(rep, max_gaps=10):
    """Human-readable text report."""
    out = []
    for w in rep.get("warnings", []):
        out.append(f"WARNING: {w}")
    out.append(
        f"iteration {rep['iteration']}: {rep['num_ranks']} rank files, stage ranks "
        f"{rep['stage_ranks']}, global step {rep['step_ms_global']:.3f} ms"
    )
    for s in rep["stages"]:
        out.append("")
        out.append(
            f"stage {s['stage']} (rank {s['global_rank']}): step {s['step_ms']:.3f} ms = "
            f"busy {s['busy']:.3f} (F {s['busy_F']:.3f}, B {s['busy_B']:.3f}) + idle "
            f"{s['idle']:.3f} + tail {s['tail']['total']:.3f}   [check {s['check']:+.4f}]"
        )
        out.append(f"  idle host-bound {s['idle_host_bound']:.3f} ms of {s['idle']:.3f} ms")
        phases = ", ".join(
            f"{ph}: busy {s['busy_by_phase'].get(ph, 0.0):.3f} idle "
            f"{s['idle_by_phase'].get(ph, 0.0):.3f}"
            for ph in ("fill", "steady", "drain")
        )
        out.append(f"  phases  {phases}")
        tail = ", ".join(f"{k} {v:.3f}" for k, v in s["tail"].items() if k != "total")
        if tail:
            out.append(f"  tail    {tail}")
        for cause, ms in sorted(s["idle_by_cause"].items(), key=lambda kv: -kv[1]):
            out.append(f"  idle    {ms:9.3f} ms  {cause}")
        top = sorted(s["gaps"], key=lambda g: -g["dur"])[:max_gaps]
        for g in top:
            extra = f" producer {g['producer']}" if "producer" in g else ""
            waits = "; ".join(f"{w['wait']} {w['ms']:.3f}" for w in g["waits"] if w["ms"] > 0)
            waits = f" [{waits}]" if waits else ""
            out.append(
                f"  gap {g['dur']:8.3f} ms [{g['phase']}] before {g['next']}: {g['cause']} "
                f"wait {g['wait']:.3f} host {g['host']:.3f} ({100 * g['host_frac']:.0f}%) "
                f"launch {g['launch']:.3f} untimed {g['untimed']:.3f}{waits}{extra}"
            )
    out.append("")
    cp = rep["critical_path"]
    out.append(f"critical path ({rep['step_ms_global']:.3f} ms):")
    for k, v in sorted(cp["totals"].items(), key=lambda kv: -kv[1]):
        out.append(f"  {v:9.3f} ms  {k}")
    out.append(f"  sum {sum(cp['totals'].values()):.3f} ms")
    out.append("")
    out.append("per rank (own clock): rank pp step busy idle tail")
    for r in rep["per_rank"]:
        out.append(
            f"  {r['global_rank']:5d} {r['pp_rank']:3d} {r['step_ms']:9.3f} {r['busy_ms']:9.3f} "
            f"{r['idle_ms']:9.3f} {r['tail_ms']:9.3f}"
        )
    return "\n".join(out)


def _parse_key(text):
    if not text:
        return None
    key = {}
    for part in text.split(","):
        k, v = part.split("=", 1)
        key[k.strip()] = int(v)
    return key


def main(argv=None):
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("directory")
    ap.add_argument("--iter", type=int, default=None, help="iteration (default: smallest)")
    ap.add_argument("--key", default=None, help="stage rank selector, e.g. cp_rank=0,dp_rank=0")
    ap.add_argument("--json", default=None, help="also write the full report as JSON")
    ap.add_argument("--max-gaps", type=int, default=10, help="largest gaps listed per stage")
    args = ap.parse_args(argv)
    rep = analyze(args.directory, args.iter, _parse_key(args.key))
    print(format_report(rep, args.max_gaps))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rep, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
