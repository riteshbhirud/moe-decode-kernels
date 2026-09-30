#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import DATASHEET_GBPS, environment, result_path, time_graph, write_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes-mib", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--replays", type=int, default=50)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    plan = {"kernels": ["copy", "read"], "sizes_mib": args.sizes_mib,
            "replays": args.replays, "out": args.out or str(result_path("copy_bw"))}
    if args.dry_run:
        print(json.dumps(plan, indent=1))
        return 0

    import torch
    rows = []
    for mib in args.sizes_mib:
        n = mib * 2**20 // 2
        src = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        dst = torch.empty_like(src)
        acc = torch.empty((), device="cuda", dtype=torch.float32)
        size = n * 2
        for kind, fn, nbytes in (
            ("copy", lambda: dst.copy_(src), 2 * size),
            ("read", lambda: torch.sum(src, dim=0, dtype=torch.float32, out=acc), size),
        ):
            st = time_graph([fn], replays=args.replays)
            st.update(kernel=kind, size_mib=mib, bytes=nbytes,
                      gbps_median=nbytes / (st["median_us"] * 1e-6) / 1e9)
            rows.append(st)
            print(f"{kind:5s} {mib:6d} MiB  {st['gbps_median']:8.1f} GB/s "
                  f"(median {st['median_us']:.1f} us)")
        del src, dst
        torch.cuda.empty_cache()
    env = environment()
    name = env.get("gpu", {}).get("name")
    peak = max(r["gbps_median"] for r in rows)
    payload = {"kind": "copy_bw", "env": env, "rows": rows,
               "peak_measured_gbps": peak, "peak_measured_kernel": max(
                   rows, key=lambda r: r["gbps_median"])["kernel"],
               "datasheet_gbps": DATASHEET_GBPS.get(name),
               "note": "measured; datasheet value is vendor spec, not measured"}
    write_json(Path(args.out) if args.out else result_path("copy_bw"), payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
