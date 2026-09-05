#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import result_path, write_json

G0_MS = (1, 2, 4, 8, 16)


def load(paths):
    rows = []
    for p in paths:
        d = json.load(open(p))
        for r in d["rows"]:
            r["_src"] = str(p)
            rows.append(r)
    return rows


def pick(rows, **kw):
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    return out[-1] if out else None


def evaluate(rows, margin, weights="synthetic"):
    rows = [r for r in rows if r.get("weights", "synthetic") == weights]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("cache") == "cold"
          and r.get("routing") == "random"]
    shapes = sorted({r["shape"] for r in rows if "shape" in r})
    res = defaultdict(dict)
    for s in shapes:
        cells, verdict = [], "PASS"
        for M in G0_MS:
            w = pick(ok, shape=s, backend="triton_decode_w4a16", M=M)
            m = pick(ok, shape=s, backend="vllm_marlin_w4a16", M=M)
            if not (w and m):
                cells.append({"M": M, "status": "missing"})
                verdict = "INCOMPLETE" if verdict == "PASS" else verdict
                continue
            sp = m["median_us"] / w["median_us"]
            st = "win" if sp >= 1 + margin else ("tie" if sp > 1 - margin else "loss")
            if st != "win":
                verdict = "FAIL"
            cells.append({"M": M, "triton_us": w["median_us"], "marlin_us": m["median_us"],
                          "speedup": sp, "status": st})
        res[s]["G0"] = {"verdict": verdict, "cells": cells}

        def frac_gate(backend, Ms, thresh):
            cells, verdict = [], "PASS"
            for M in Ms:
                r = pick(ok, shape=s, backend=backend, M=M)
                pct = r.get("pct_measured_peak") if r else None
                if pct is None:
                    cells.append({"M": M, "status": "missing"})
                    verdict = "INCOMPLETE" if verdict == "PASS" else verdict
                    continue
                cells.append({"M": M, "pct_measured_peak": pct})
                if pct < thresh:
                    verdict = "FAIL"
            return {"verdict": verdict, "threshold_pct": thresh, "cells": cells}

        res[s]["G1"] = frac_gate("flashinfer_frost_bf16", range(1, 9), 85.0)
        res[s]["G2"] = frac_gate("vllm_triton_bf16", [1], 80.0)
        marlin = [r for r in rows if r.get("shape") == s
                  and r.get("backend") == "vllm_marlin_w4a16" and "M" in r]
        bad = [r for r in marlin if r.get("status") in ("error", "failed_check")]
        res[s]["G3"] = {"verdict": "INCOMPLETE" if not marlin else ("FAIL" if bad else "PASS"),
                        "failures": [{k: r.get(k) for k in ("M", "status", "error",
                                                             "check_rel_err")} for r in bad]}
    return dict(res)


def to_md(res, margin):
    lines = [f"# Gate evaluation (computed from bench JSON; margin {margin:.0%})", ""]
    for s, g in res.items():
        lines.append(f"## {s}")
        for name in ("G0", "G1", "G2", "G3"):
            lines.append(f"- **{name}**: {g[name]['verdict']}")
        lines += ["", "| M | Triton W4A16 us | Marlin us | speedup | result |",
                  "|---:|---:|---:|---:|---|"]
        for c in g["G0"]["cells"]:
            if c["status"] == "missing":
                lines.append(f"| {c['M']} | - | - | - | missing |")
            else:
                lines.append(f"| {c['M']} | {c['triton_us']:.1f} | {c['marlin_us']:.1f} | "
                             f"{c['speedup']:.3f} | {c['status']} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--weights", default="synthetic",
                    help="row filter: 'synthetic' or 'real:<path>'")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run or not args.results:
        print(json.dumps({"inputs": args.results, "gates": ["G0", "G1", "G2", "G3"],
                          "G0_M": G0_MS, "margin": args.margin}, indent=1))
        return 0
    res = evaluate(load(args.results), args.margin, args.weights)
    md = to_md(res, args.margin)
    print(md)
    out = Path(args.out) if args.out else result_path("gates")
    write_json(out, {"kind": "gates", "inputs": args.results, "margin": args.margin,
                     "result": res})
    out.with_suffix(".md").write_text(md)
    g0 = [g["G0"]["verdict"] for g in res.values()]
    if "FAIL" in g0:
        print("\nG0 FAILED: W4A16 does not beat Marlin at 1-16 tokens. "
              "Stop and report.")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
