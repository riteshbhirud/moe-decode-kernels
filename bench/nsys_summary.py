#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from pathlib import Path

QUERY = """
SELECT s.value, k.start, k.end, k.gridX * k.gridY * k.gridZ, k.blockX * k.blockY * k.blockZ,
       k.registersPerThread, k.staticSharedMemory + k.dynamicSharedMemory
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
WHERE k.graphNodeId IS NOT NULL ORDER BY k.start
"""


def summarize(path: Path, forwards: int) -> dict:
    """Median duration per kernel position of one forward, from nsys --cuda-graph-trace=node."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = con.execute(QUERY).fetchall()
    con.close()
    if not rows or len(rows) % forwards:
        raise SystemExit(f"{path}: {len(rows)} graph kernels is not a multiple of {forwards}")
    per = len(rows) // forwards
    kernels = []
    for i in range(per):
        g = rows[i::per]
        sig = {(r[0], *r[3:]) for r in g}
        if len(sig) != 1:
            raise SystemExit(f"{path}: kernel {i} differs between forwards: {sorted(sig)[:3]}")
        name, ctas, threads, regs, shm = sig.pop()
        kernels.append({"position": i, "kernel": name,
                        "median_us": statistics.median((r[2] - r[1]) / 1e3 for r in g),
                        "ctas": ctas, "threads_per_cta": threads, "registers_per_thread": regs,
                        "shared_memory_bytes_per_cta": shm})
    span = statistics.median((rows[i + per - 1][2] - rows[i][1]) / 1e3
                             for i in range(0, len(rows), per))
    return {"file": path.name, "forwards": forwards, "kernels": kernels,
            "median_forward_span_us": span}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Per-kernel durations inside a CUDA graph, from nsys .sqlite exports")
    ap.add_argument("traces", nargs="+", type=Path)
    ap.add_argument("--forwards", type=int, required=True,
                    help="forwards captured: profile_case --iters x --copies")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    d = {"kind": "nsys_summary", "traces": [summarize(p, args.forwards) for p in args.traces]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(d, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
