#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass

BANNER = "COMPUTED, NOT MEASURED (analytic model; datasheet peaks)"

DATASHEET_PEAK_GBPS = {
    "A100-SXM4-40GB": 1555.0,
    "A100-SXM4-80GB": 2039.0,
    "A100-PCIE-80GB": 1935.0,
    "H100-SXM5-80GB": 3350.0,
}

DEFAULT_SHAPES = [
    ("E64_N1408_H2048_k6", 64, 1408, 2048, 6),
    ("E128_N768_H2048_k8", 128, 768, 2048, 8),
]


@dataclass
class Row:
    shape: str
    E: int
    N: int
    H: int
    k: int
    M: int
    routing: str
    distinct_experts: float
    weight_bytes: float
    act_bytes: float
    total_bytes: float
    gpu: str
    peak_gbps: float
    t_lower_bound_us: float


def distinct_experts(E: int, k: int, M: int, routing: str) -> float:
    if routing == "best":
        return float(k)
    if routing == "expected":
        return E * (1.0 - (1.0 - k / E) ** M)
    if routing == "worst":
        return float(min(E, M * k))
    if routing == "per-pair":
        return float(M * k)
    raise ValueError(routing)


def activation_bytes(M: int, N: int, H: int, k: int, act_b: float) -> float:
    x = M * k * H * act_b
    inter = 2 * M * k * N * act_b
    partial = 2 * M * k * H * 4
    out = M * H * act_b
    return float(x + inter + partial + out)


def compute(shapes, Ms, routings, gpus, weight_bits: float, act_bytes_per: float):
    rows = []
    wb = weight_bits / 8.0
    for name, E, N, H, k in shapes:
        per_expert = 3.0 * N * H * wb
        for M in Ms:
            for r in routings:
                d = distinct_experts(E, k, M, r)
                w = d * per_expert
                a = activation_bytes(M, N, H, k, act_bytes_per)
                tot = w + a
                for g in gpus:
                    p = DATASHEET_PEAK_GBPS[g]
                    rows.append(Row(name, E, N, H, k, M, r, d, w, a, tot, g, p,
                                    tot / (p * 1e9) * 1e6))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--M", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--routing", nargs="+",
                    default=["best", "expected", "worst", "per-pair"])
    ap.add_argument("--gpu", nargs="+", default=["A100-SXM4-80GB", "A100-SXM4-40GB"])
    ap.add_argument("--weight-bits", type=float, default=16.0,
                    help="16 for BF16; ~4.125 for INT4 with group-128 bf16 scales")
    ap.add_argument("--act-bytes", type=float, default=2.0)
    ap.add_argument("--shape", action="append", default=None,
                    help="name:E:N:H:k (repeatable); default = the two target shapes")
    ap.add_argument("--implied", action="append", default=[],
                    help="M:microseconds from an EXTERNAL measurement; prints implied "
                         "bandwidth for the first shape and first GPU")
    ap.add_argument("--implied-source", default="",
                    help="citation for --implied timings (required with --implied)")
    ap.add_argument("--json", default=None, help="write rows as JSON to this path")
    ap.add_argument("--dry-run", action="store_true",
                    help="print configuration and exit (no computation)")
    args = ap.parse_args(argv)

    shapes = DEFAULT_SHAPES
    if args.shape:
        shapes = []
        for s in args.shape:
            n, E, N, H, k = s.split(":")
            shapes.append((n, int(E), int(N), int(H), int(k)))

    if args.dry_run:
        print(json.dumps({"banner": BANNER, "shapes": shapes, "M": args.M,
                          "routing": args.routing, "gpu": args.gpu,
                          "weight_bits": args.weight_bits}, indent=2))
        return 0
    if args.implied and not args.implied_source:
        ap.error("--implied requires --implied-source")

    rows = compute(shapes, args.M, args.routing, args.gpu, args.weight_bits,
                   args.act_bytes)

    print(f"# {BANNER}")
    print(f"# weight_bits={args.weight_bits} act_bytes={args.act_bytes}")
    for name, E, N, H, k in shapes:
        print(f"\n## {name}: per-expert weights = {3*N*H*args.weight_bits/8/1e6:.3f} MB")
        print("| M | routing | distinct experts | total MB | " +
              " | ".join(f"t_min us @ {g}" for g in args.gpu) + " |")
        print("|---:|---|---:|---:|" + "---:|" * len(args.gpu))
        for M in args.M:
            for r in args.routing:
                sel = [x for x in rows if x.shape == name and x.M == M and x.routing == r]
                print(f"| {M} | {r} | {sel[0].distinct_experts:.2f} | "
                      f"{sel[0].total_bytes/1e6:.1f} | " +
                      " | ".join(f"{x.t_lower_bound_us:.1f}" for x in sel) + " |")

    implied = []
    if args.implied:
        name, E, N, H, k = shapes[0]
        g = args.gpu[0]
        p = DATASHEET_PEAK_GBPS[g]
        print(f"\n## Implied bandwidth from external timings ({name}, {g})")
        print(f"# source: {args.implied_source}")
        print("| M | ext. us | routing assumption | MB | implied GB/s | % datasheet peak |")
        print("|---:|---:|---|---:|---:|---:|")
        for item in args.implied:
            M_s, us_s = item.split(":")
            M, us = int(M_s), float(us_s)
            for r in args.routing:
                d = distinct_experts(E, k, M, r)
                tot = d * 3 * N * H * args.weight_bits / 8 + activation_bytes(
                    M, N, H, k, args.act_bytes)
                gbps = tot / (us * 1e-6) / 1e9
                implied.append(dict(M=M, us=us, routing=r, bytes=tot, gbps=gbps,
                                    pct_peak=100 * gbps / p, gpu=g))
                print(f"| {M} | {us} | {r} | {tot/1e6:.1f} | {gbps:.0f} | {100*gbps/p:.1f} |")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"banner": BANNER, "rows": [asdict(r) for r in rows],
                       "implied": implied, "implied_source": args.implied_source,
                       "argv": sys.argv}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
