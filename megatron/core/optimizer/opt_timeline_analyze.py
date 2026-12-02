# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Summarize DSV4_OPT_TIMELINE files.

``python -m megatron.core.optimizer.opt_timeline_analyze <dir> --step 16 [--ranks 0,15,64]``

Per rank: the GPU interval between consecutive compute-stream rows (what the GPU spent between
two marks), the host interval, and ``slack`` = how far the GPU ran behind the host at each row
(0 means the GPU had caught up and waited for the host to enqueue work). The host/GPU clock offset
is the smallest one with ``t >= h`` for every row, so it is exact at a host-sync row.
Side-stream rows (``muonr_gathers_done``) are reported separately. Cross-rank, windows are aligned
on the first ``norm_allreduce_done`` (a world all-reduce that completes almost simultaneously on
every rank) to show how long each pipeline stage's schedule ended before that point.
"""

import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict

SIDE = {"muonr_gathers_done"}


def load(d, step):
    out = {}
    for p in glob.glob(os.path.join(d, f"rank*_opt{step}.json")):
        r = json.load(open(p))
        out[r["global_rank"]] = r
    return out


def per_rank(r):
    rows = r["rows"]
    comp = [x for x in rows if x["name"] not in SIDE]
    off = max(x["h_ms"] - x["t_ms"] for x in comp)  # GPU time + off >= host time
    segs = []
    for a, b in zip(comp, comp[1:]):
        segs.append(
            {
                "from": a["name"],
                "to": b["name"],
                "gpu_ms": b["t_ms"] - a["t_ms"],
                "host_ms": b["h_ms"] - a["h_ms"],
                "slack_ms": b["t_ms"] + off - b["h_ms"],
                **{k: v for k, v in b.items() if k not in ("name", "t_ms", "h_ms")},
            }
        )
    named = {}
    for x in rows:
        named.setdefault(x["name"], x)
    info = {"total_ms": comp[-1]["t_ms"] - comp[0]["t_ms"], "segs": segs}
    g = named.get("muonr_gathers_done")
    dsp = named.get("muonr_gathers_dispatched")
    exp = named.get("muonr_expert_done")
    if g and dsp:
        info["gather_ms_after_dispatch"] = g["t_ms"] - dsp["t_ms"]
        if exp:
            info["gather_done_minus_expert_done_ms"] = g["t_ms"] - exp["t_ms"]
    zs = [x for x in rows if x["name"] == "zgb_start"]
    zc = named.get("zgb_muonr_copyback_done")
    if zc:
        prev = max((x for x in zs if x["t_ms"] <= zc["t_ms"]), key=lambda x: x["t_ms"])
        info["zgb_wait_plus_copyback_ms"] = zc["t_ms"] - prev["t_ms"]
    na = named.get("norm_allreduce_done")
    if na:
        info["opt_start_before_first_norm_ar_ms"] = na["t_ms"]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--ranks", default="", help="comma list to print in detail (default: lowest)")
    a = ap.parse_args()
    data = load(a.dir, a.step)
    if not data:
        raise SystemExit("no files")
    infos = {k: per_rank(v) for k, v in data.items()}
    show = [int(x) for x in a.ranks.split(",") if x] or [min(data)]
    for rk in show:
        if rk not in infos:
            continue
        i = infos[rk]
        print(f"rank {rk} (pp {data[rk].get('pp_rank')}) step {a.step}: window {i['total_ms']:.3f} ms")
        print(f"  {'gpu_ms':>9} {'host_ms':>9} {'slack':>8}  segment")
        for s in i["segs"]:
            extra = {k: v for k, v in s.items() if k not in ("from", "to", "gpu_ms", "host_ms", "slack_ms")}
            print(
                f"  {s['gpu_ms']:9.3f} {s['host_ms']:9.3f} {s['slack_ms']:8.3f}  "
                f"{s['from']} -> {s['to']} {extra if extra else ''}"
            )
        for k in (
            "gather_ms_after_dispatch",
            "gather_done_minus_expert_done_ms",
            "zgb_wait_plus_copyback_ms",
            "opt_start_before_first_norm_ar_ms",
        ):
            if k in i:
                print(f"  {k}: {i[k]:.3f}")
    # Aggregate per pipeline stage.
    by_pp = defaultdict(list)
    for rk, r in data.items():
        by_pp[r.get("pp_rank")].append(rk)
    print("\nper stage (median over ranks; max in brackets)")
    for pp in sorted(by_pp, key=lambda x: (x is None, x)):
        ks = by_pp[pp]
        line = [f"pp {pp} n={len(ks)}"]
        for k in (
            "total_ms",
            "opt_start_before_first_norm_ar_ms",
            "gather_ms_after_dispatch",
            "gather_done_minus_expert_done_ms",
            "zgb_wait_plus_copyback_ms",
        ):
            v = [infos[r][k] for r in ks if k in infos[r]]
            if v:
                line.append(f"{k}={statistics.median(v):.1f} [{max(v):.1f}]")
        print("  " + "  ".join(line))


if __name__ == "__main__":
    main()
