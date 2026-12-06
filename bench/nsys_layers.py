#!/usr/bin/env python3
"""Per-layer wall time versus GPU busy time, from an nsys SQLite export of `model_eval.py profile`.

Each GPU activity (kernel, memset, memcpy) is given to the NVTX range whose thread made the API
call that launched it, found through the CUPTI correlation id; launch time, not run time, decides.
For a range:
  wall      end - start of the range, on the CPU
  gpu_busy  the union of the intervals of the GPU work it launched
  kernel    the sum of its kernel durations
  overhead  wall - gpu_busy: Python, framework and launch time, and GPU idle gaps
In `model_eval.py profile` the routed-expert ranges begin and end with a device sync, so all
their GPU work also runs inside the range.

  python bench/nsys_layers.py step.sqlite --meta model_profile.json --out nsys_decode_step.json
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_json  # noqa: E402


def union(iv):
    total, end = 0, None
    for a, b in sorted(iv):
        if end is None or a > end:
            total, end = total + b - a, b
        elif b > end:
            total, end = total + b - end, b
    return total


def load(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    s = dict(c.execute("select id, value from StringIds"))
    cols = {r[1] for r in c.execute("pragma table_info(NVTX_EVENTS)")}
    text = "coalesce(text, '')" + (", textId" if "textId" in cols else ", null")
    ranges = [(a, b, t or s.get(tid, ""), g) for a, b, t, tid, g in c.execute(
        f"select start, end, {text}, globalTid from NVTX_EVENTS where end is not null")]
    calls = {cid: (a, g, s.get(n, ""), b) for a, b, g, cid, n in c.execute(
        "select start, end, globalTid, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}
    work = [(a, b, cid, "kernel", s.get(n, str(n))) for a, b, cid, n in c.execute(
        "select start, end, correlationId, shortName from CUPTI_ACTIVITY_KIND_KERNEL")]
    for t, kind in (("CUPTI_ACTIVITY_KIND_MEMSET", "memset"),
                    ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy")):
        if t in tables:
            work += [(a, b, cid, kind, kind) for a, b, cid in c.execute(
                f"select start, end, correlationId from {t}")]
    return ranges, calls, work


def measure(rng, calls, work):
    a, b, _, g = rng
    mine = [w for w in work if w[2] in calls and calls[w[2]][1] == g and a <= calls[w[2]][0] <= b]
    api = sorted(v for v in calls.values() if v[1] == g and a <= v[0] <= b)
    launches = sum(1 for v in api if re.match(
        r"(cuda|cu)(LaunchKernel|LaunchCooperative|GraphLaunch|Memset|Memcpy)", v[2]))
    kern = [w for w in mine if w[3] == "kernel"]
    out = {"wall_us": (b - a) / 1e3, "gpu_busy_us": union([(w[0], w[1]) for w in mine]) / 1e3,
           "kernel_us": sum(w[1] - w[0] for w in kern) / 1e3, "kernels": len(kern),
           "gpu_ops": len(mine), "launch_calls": launches,
           "gpu_work_after_range_us": max([0] + [(w[1] - b) / 1e3 for w in mine])}
    out["overhead_us"] = out["wall_us"] - out["gpu_busy_us"]
    # CPU timeline: each API call, with the CPU time since the previous call (or the range start)
    # and the time spent inside the call. The gaps are Python and framework work.
    prev, tl = a, []
    for t, _, name, t_end in api:
        tl.append({"api": name, "since_previous_us": (t - prev) / 1e3,
                   "in_call_us": (t_end - t) / 1e3})
        prev = t_end
    tl.append({"api": "range end", "since_previous_us": (b - prev) / 1e3, "in_call_us": 0.0})
    out["cpu_timeline"] = tl
    out["api_us"] = sum(x["in_call_us"] for x in tl)
    names = {}
    for w in kern:
        names[w[4]] = names.get(w[4], 0) + (w[1] - w[0]) / 1e3
    out["kernel_us_by_name"] = dict(sorted(names.items(), key=lambda kv: -kv[1]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sqlite", type=Path)
    ap.add_argument("--meta", type=Path, required=True, help="model_eval.py profile output")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    ranges, calls, work = load(args.sqlite)
    rows = []
    for r in sorted(ranges):
        m = re.fullmatch(r"(experts|layer) L(\d+)|decode step", r[2])
        if not m:
            continue
        kind, layer = (m.group(1), int(m.group(2))) if m.group(1) else ("step", None)
        rows.append({"range": kind, "layer": layer, **measure(r, calls, work)})
    if not any(r["range"] == "step" for r in rows):
        raise SystemExit("no 'decode step' range in the capture")
    summary = {}
    for kind in ("experts", "layer"):
        rs = [r for r in rows if r["range"] == kind and (kind == "experts" or any(
            e["range"] == "experts" and e["layer"] == r["layer"] for e in rows))]
        summary[kind] = {k: statistics.median(r[k] for r in rs) for k in (
            "wall_us", "gpu_busy_us", "kernel_us", "overhead_us", "kernels", "launch_calls",
            "api_us")}
        shapes = {tuple(x["api"] for x in r["cpu_timeline"]) for r in rs}
        if len(shapes) == 1:  # every layer made the same calls: give the median timeline
            summary[kind]["cpu_timeline"] = [
                {"api": x["api"], **{k: statistics.median(r["cpu_timeline"][i][k] for r in rs)
                                     for k in ("since_previous_us", "in_call_us")}}
                for i, x in enumerate(rs[0]["cpu_timeline"])]
        summary[kind]["layers"] = len(rs)
        summary[kind]["sum_wall_us"] = sum(r["wall_us"] for r in rs)
        summary[kind]["sum_gpu_busy_us"] = sum(r["gpu_busy_us"] for r in rs)
    meta = json.loads(args.meta.read_text())
    from common import environment
    write_json(args.out, {"kind": "nsys_decode_step", "env": meta["env"],
                          "analysis_env": {k: v for k, v in environment(include_gpu=False).items()
                                           if k in ("timestamp_utc", "host", "git", "argv")},
                          "profile": {
        k: v for k, v in meta.items() if k != "env"}, "method": __doc__.split("\n\n")[0] + " "
        + " ".join(__doc__.split("\n\n")[1].split()), "summary": summary, "rows": rows})
    for kind, s in summary.items():
        print(f"{kind:8s} median over {s['layers']} MoE layers: wall {s['wall_us']:.1f} us, "
              f"GPU busy {s['gpu_busy_us']:.1f} us, kernels {s['kernel_us']:.1f} us "
              f"({s['kernels']:.0f}), overhead {s['overhead_us']:.1f} us")
    step = next(r for r in rows if r["range"] == "step")
    print(f"step: wall {step['wall_us']:.0f} us, GPU busy {step['gpu_busy_us']:.0f} us")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
