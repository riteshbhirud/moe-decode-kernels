#!/usr/bin/env python3
"""Per-kernel times of whole MoE pipelines on real layers, under nsys.

`run` replays each (backend, mode, M) case in a CUDA graph over real-routing steps, exactly as
bench_real.py eval does (cold weights, L2 flushed before every replay), with an NVTX range around
each case; only graph kernels inside a case's range are counted. Run it under

    nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
        --capture-range-end=stop --export=sqlite -o OUT python bench/nsys_real.py run ...

`summarize` reads the .sqlite export and the run's JSON. For every case it gives each kernel of
one forward (median us over all forwards), and for the two GEMMs, the two longest kernels in
launch order (FC1 then FC2), effective bandwidth: the bytes of the distinct experts' FC1 or FC2
weights, in that backend's own format, over that kernel's time, per forward, then the median.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from pathlib import Path

import bench_real as B
import real_data as R
from common import environment, write_json


def best_tile(tuned, backend, M):
    for t in tuned:
        if t["args"]["backend"] != backend:
            continue
        row = next((r for r in t["rows"] if r["M"] == M), None)
        if row and row["top"] and row["top"][0]["tile"] is not None:
            return B.restore(backend, row["top"][0]["tile"])
    raise SystemExit(f"{backend}: no tuned tile for M={M}")


def cmd_run(args):
    import torch

    from common import GraphTimer
    dev = torch.device("cuda")
    tuned = [json.load(open(p)) for p in args.tuned]
    q, mk = B.load_layer(args.data, args.layer, dev)
    E, N, H = q.q13.shape[0], q.q13.shape[1] // 2, q.q13.shape[2]
    data = B.load_split(args.data, args.layer, "eval")
    k = data["ids"].shape[-1]
    cases = []
    # One capture for the whole run; cases are told apart by their NVTX ranges, and only graph
    # kernels inside a range are counted, so set-up and warm-up kernels drop out.
    torch.cuda.profiler.start()
    for backend in args.backends:
        bench = B.Bench(backend, mk(k, backend in B.OWN_WEIGHTS), k, dev)
        if backend in B.OWN_WEIGHTS:
            B.own_weights(bench)          # drops the FP32 reference copies
        for mode in args.modes:
            for M in args.M:
                samples = R.MODES[mode](data, M, args.samples, seed=3)
                tile = best_tile(tuned, backend, M)
                for i in bench.insts:
                    i.set_tile(tile)
                bufs = [torch.empty(M, H, dtype=torch.bfloat16, device=dev),
                        torch.zeros(M, k, dtype=torch.int32, device=dev),
                        torch.zeros(M, k, dtype=torch.float32, device=dev)]
                dsamples = [[v.to(dev) for v in s] for s in samples]
                for b, v in zip(bufs, dsamples[0]):
                    b.copy_(v)
                t = GraphTimer([lambda i=i: i.forward(*bufs) for i in bench.insts], bufs)
                t.run(dsamples[:2], 2)                     # warm-up, outside the capture
                label = f"{backend}|{mode}|{M}"
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(label)
                us, _ = t.run(dsamples, args.replays)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                del t
                cases.append({"label": label, "backend": backend, "mode": mode, "M": M,
                              "tile": json.loads(B.key(tile)), "samples": len(samples),
                              "replays": args.replays, "weight_copies": len(bench.insts),
                              "distinct": [int(i.unique().numel()) for _, i, _ in samples],
                              "event_median_us": statistics.median(
                                  v for r in us for v in r)})
                print(f"{label:28s} {cases[-1]['event_median_us']:7.1f} us", flush=True)
        del bench
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    write_json(args.out, {"kind": "nsys_real_run", "env": environment(), "args": vars(args),
                          "shape": f"E{E}_N{N}_H{H}_k{k}", "E": E, "N": N, "H": H, "k": k,
                          "cases": cases})
    return 0


RANGES = """
SELECT COALESCE(e.text, s.value), e.start, e.end FROM NVTX_EVENTS e
LEFT JOIN StringIds s ON s.id = e.textId WHERE e.end IS NOT NULL
"""
KERNELS = """
SELECT s.value, k.start, k.end, k.gridX * k.gridY * k.gridZ, k.blockX * k.blockY * k.blockZ
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
WHERE k.graphNodeId IS NOT NULL AND k.start >= ? AND k.end <= ? ORDER BY k.start
"""


def cmd_summarize(args):
    run = json.load(open(args.run))
    N, H = run["N"], run["H"]
    con = sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True)
    ranges = {t: (a, b) for t, a, b in con.execute(RANGES).fetchall() if t}
    out = []
    for c in run["cases"]:
        a, b = ranges[c["label"]]
        rows = con.execute(KERNELS, (a, b)).fetchall()
        forwards = c["samples"] * c["replays"] * c["weight_copies"]
        if not rows or len(rows) % forwards:
            raise SystemExit(f"{c['label']}: {len(rows)} kernels for {forwards} forwards")
        per = len(rows) // forwards
        kernels = []
        for p in range(per):
            g = rows[p::per]
            names = {r[0] for r in g}
            if len(names) != 1:
                raise SystemExit(f"{c['label']}: kernel {p} differs between forwards: {names}")
            kernels.append({"position": p, "kernel": names.pop(),
                            "median_us": statistics.median((r[2] - r[1]) / 1e3 for r in g),
                            "ctas": sorted({r[3] for r in g}), "threads": g[0][4],
                            "durations_us": [(r[2] - r[1]) / 1e3 for r in g]})
        # The two longest kernels, in launch order, are FC1 and FC2.
        gemms = sorted(sorted(kernels, key=lambda k: -k["median_us"])[:2],
                       key=lambda k: k["position"])
        bpw = B.BPW.get(c["backend"], B.INT4_G128)
        extra = B.EXPERT_EXTRA.get(c["backend"], 0) / 2      # one global scale per matrix
        per_expert = {"fc1": 2 * N * H * bpw + extra, "fc2": N * H * bpw + extra}
        # forward f ran sample f // (replays * copies)
        dist = [c["distinct"][f // (c["replays"] * c["weight_copies"])] for f in range(forwards)]
        for role, kk in zip(("fc1", "fc2"), gemms):
            kk["role"] = role
            kk["bytes_per_expert"] = per_expert[role]
            kk["weight_GBps"] = statistics.median(
                d * per_expert[role] / u / 1e3 for d, u in zip(dist, kk["durations_us"]))
            kk["pct_copy_bw"] = 100 * kk["weight_GBps"] / args.peak if args.peak else None
        spans = [rows[f * per + per - 1][2] - rows[f * per][1] for f in range(forwards)]
        ksum = [sum(rows[f * per + p][2] - rows[f * per + p][1] for p in range(per))
                for f in range(forwards)]
        wb = B.weight_bytes(N, H, c["backend"])
        for kk in kernels:
            del kk["durations_us"]
        out.append({**{k: c[k] for k in ("label", "backend", "mode", "M", "tile")},
                    "kernels_per_forward": per, "kernels": kernels,
                    "kernel_sum_median_us": statistics.median(ksum) / 1e3,
                    "span_median_us": statistics.median(spans) / 1e3,
                    "event_median_us": c["event_median_us"],
                    "pipeline_weight_GBps": statistics.median(
                        d * wb / (s / 1e3) / 1e3 for d, s in zip(dist, ksum)),
                    "distinct_median": statistics.median(c["distinct"])})
        g = {k["role"]: k for k in kernels if "role" in k}
        print(f"{c['label']:28s} sum {out[-1]['kernel_sum_median_us']:6.1f} us  "
              + "  ".join(f"{r} {g[r]['median_us']:5.1f} us {g[r]['weight_GBps']:5.0f} GB/s"
                          for r in ("fc1", "fc2"))
              + "  [" + ", ".join(k["kernel"][:40] for k in kernels) + "]")
    con.close()
    write_json(args.out, {"kind": "nsys_real", "run": run["args"], "env": run["env"],
                          "shape": run["shape"], "copy_bw_gbps": args.peak,
                          "trace": Path(args.sqlite).name,
                          "method": "kernel times from nsys --cuda-graph-trace=node; FC1/FC2 are "
                          "the two longest kernels per forward in launch order; GB/s = distinct "
                          "experts' weight bytes of that GEMM in the backend's own format over "
                          "its kernel time, median over forwards", "cases": out})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--layer", type=int, default=13)
    r.add_argument("--backends", nargs="+", required=True)
    r.add_argument("--tuned", nargs="+", required=True)
    r.add_argument("--modes", nargs="+", default=["independent", "chain"])
    r.add_argument("--M", nargs="+", type=int, default=[1, 2, 4, 8])
    r.add_argument("--samples", type=int, default=16)
    r.add_argument("--replays", type=int, default=5)
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--sqlite", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--peak", type=float, default=None, help="copy bandwidth, GB/s")
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summarize(args)


if __name__ == "__main__":
    raise SystemExit(main())
