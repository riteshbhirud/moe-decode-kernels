#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import traceback
from pathlib import Path

from common import (DATASHEET_GBPS, copies_for_cold, environment, latest_copy_bw,
                    result_path, time_graph, write_json)

from moe_decode_kernels.ref.moe_ref import SHAPES

DEFAULT_BACKENDS = {
    "bf16": ["triton_decode_bf16", "triton_decode_bf16_fold", "vllm_triton_bf16",
             "flashinfer_frost_bf16", "flashinfer_cudnn_bf16"],
    "w4a16": ["triton_decode_w4a16", "triton_decode_w4a16_fold", "vllm_marlin_w4a16",
              "vllm_humming_w4a16", "cute_decode_w4a16"],
}


def per_expert_bytes(fmt: str, N: int, H: int, group: int = 128) -> float:
    w = 3 * N * H
    return 2.0 * w if fmt == "bf16" else w / 2 + (w / group) * 2


def act_bytes(M, N, H, k) -> float:
    return M * k * H * 2 + 2 * M * k * N * 2 + 2 * M * k * H * 4 + M * H * 2


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--fmt", nargs="+", default=["w4a16", "bf16"], choices=["w4a16", "bf16"])
    ap.add_argument("--M", type=int, nargs="+", default=[1, 2, 3, 4, 8, 16, 32])
    ap.add_argument("--backends", nargs="+", default=None,
                    help="default: all baselines for the format")
    ap.add_argument("--routing", default="random", choices=["random", "shared", "disjoint"])
    ap.add_argument("--cache", nargs="+", default=["cold", "warm"], choices=["cold", "warm"])
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--weights", default="synthetic",
                    help="'synthetic' or a .pt from scripts/fetch_expert_weights.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-frac", type=float, default=0.6,
                    help="fraction of free memory usable for weight copies")
    ap.add_argument("--copy-bw", default=None, help="copy_bw JSON (default: latest)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def load_weights(args, shape):
    import torch
    E, N, H, k = SHAPES[shape]
    if args.weights == "synthetic":
        g = torch.Generator().manual_seed(args.seed)
        w13 = torch.randn(E, 2 * N, H, generator=g) / H ** 0.5
        w2 = torch.randn(E, H, N, generator=g) / N ** 0.5
        return w13.to(torch.bfloat16), w2.to(torch.bfloat16), None, "synthetic"
    d = torch.load(args.weights, map_location="cpu")
    if tuple(d["w13"].shape) != (E, 2 * N, H):
        return None, None, None, f"weights file shape {tuple(d['w13'].shape)} != {shape}"
    return d["w13"].to(torch.bfloat16), d["w2"].to(torch.bfloat16), d["router"], args.weights


def make_inputs(M, E, H, k, router, routing, seed):
    import torch
    from moe_decode_kernels.ref.moe_ref import route
    g = torch.Generator().manual_seed(1000 + seed + M)
    x = torch.randn(M, H, generator=g)
    if routing == "random":
        logits = x @ router.float().t() if router is not None else torch.randn(M, E, generator=g)
    else:
        logits = torch.full((M, E), -10.0)
        for t in range(M):
            for s in range(k):
                e = s if routing == "shared" else (t * k + s) % E
                logits[t, e] = float(k - s)
    r = route(logits, k, norm_topk_prob=False)
    return x.to(torch.bfloat16), r.topk_ids, r.topk_weights


def run(args) -> dict:
    import torch
    from moe_decode_kernels.backend import MoEWeights, get
    from moe_decode_kernels.backend.registry import arch_of
    from moe_decode_kernels.ref import quant as Q
    from moe_decode_kernels.ref.moe_ref import moe_ref

    dev = torch.device("cuda")
    arch = arch_of(dev)
    env = environment()
    gpu = env["gpu"]["name"]
    cbw = json.load(open(args.copy_bw)) if args.copy_bw else latest_copy_bw(gpu)
    peak_meas = cbw["peak_measured_gbps"] if cbw else None
    datasheet = DATASHEET_GBPS.get(gpu)
    rows = []
    for shape in args.shapes:
        E, N, H, k = SHAPES[shape]
        w13, w2, router, wsrc = load_weights(args, shape)
        if w13 is None:
            rows.append(dict(shape=shape, status="skipped", reason=wsrc))
            continue
        for fmt in args.fmt:
            if fmt == "w4a16":
                q = Q.quantize_moe(w13.float(), w2.float(), scale_dtype=torch.bfloat16)
                mw = MoEWeights.from_quant(q, top_k=k)
                r13, r2 = q.dequant(torch.float32)
            else:
                mw = MoEWeights.from_dense(w13, w2, top_k=k)
                r13, r2 = w13.float(), w2.float()
            r13, r2 = r13.to(dev), r2.to(dev)
            pe = per_expert_bytes(fmt, N, H)
            for name in args.backends or DEFAULT_BACKENDS[fmt]:
                label = name
                if name == "flashinfer_frost_bf16":
                    from moe_decode_kernels.baselines.flashinfer_moe import frost_patched
                    if frost_patched():
                        label = name + "[patched]"
                base = dict(shape=shape, fmt=fmt, backend=label, routing=args.routing,
                            weights="synthetic" if wsrc == "synthetic" else "real:" + wsrc)
                try:
                    cls = get(name)
                except KeyError as e:
                    rows.append({**base, "status": "skipped", "reason": str(e)})
                    continue
                ok, why = cls.is_available()
                if not ok or cls.weight_format != fmt:
                    rows.append({**base, "status": "skipped",
                                 "reason": why or "format mismatch"})
                    continue
                Ms = [M for M in args.M if cls.supports(arch, torch.bfloat16, fmt, M)]
                for M in sorted(set(args.M) - set(Ms)):
                    rows.append({**base, "M": M, "status": "skipped",
                                 "reason": f"unsupported on {arch} at M={M}"})
                if not Ms:
                    continue
                insts = []
                try:
                    insts.append(cls())
                    insts[0].prepare(mw, dev)
                    copy_bytes = E * pe
                    free = torch.cuda.mem_get_info()[0]
                    r_cold = (copies_for_cold(k * pe, copy_bytes, args.mem_frac * free)
                              if "cold" in args.cache else 1)
                    for _ in range(r_cold - 1):
                        insts.append(cls())
                        insts[-1].prepare(mw, dev)
                except Exception as e:
                    rows.append({**base, "status": "error", "stage": "prepare",
                                 "error": repr(e), "trace": traceback.format_exc()[-2000:]})
                    del insts
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                for M in Ms:
                    x, ids, tw = make_inputs(M, E, H, k, router, args.routing, args.seed)
                    xd, idd, twd = x.to(dev), ids.to(dev), tw.to(dev)
                    row = {**base, "M": M}
                    try:
                        for inst in insts[:1]:
                            inst.warmup(xd, idd, twd)
                        out = insts[0].forward(xd, idd, twd).float()
                        ref = moe_ref(xd, r13, r2, idd, twd, intermediate_dtype=torch.bfloat16,
                                      out_dtype=torch.float32)
                        rel = ((out - ref).norm() / ref.norm().clamp_min(1e-12)).item()
                        row["check_rel_err"] = rel
                        row["check_finite"] = bool(torch.isfinite(out).all())
                        if not row["check_finite"] or rel > 2e-2:
                            rows.append({**row, "status": "failed_check"})
                            continue
                        for inst in insts[1:]:
                            inst.warmup(xd, idd, twd)
                        distinct = int(torch.unique(ids[(ids >= 0) & (ids < E)]).numel())
                        nbytes = distinct * pe + act_bytes(M, N, H, k)
                        for cache in args.cache:
                            use = insts if cache == "cold" else insts[:1]
                            calls = [lambda i=i: i.forward(xd, idd, twd) for i in use]
                            st = time_graph(calls, replays=args.replays,
                                            flush_l2=(cache == "cold"))
                            gbps = nbytes / (st["median_us"] * 1e-6) / 1e9
                            rows.append({**row, **st, "status": "ok", "cache": cache,
                                         "distinct_experts": distinct, "bytes": nbytes,
                                         "gbps": gbps,
                                         "pct_measured_peak": 100 * gbps / peak_meas
                                         if peak_meas else None,
                                         "pct_datasheet": 100 * gbps / datasheet
                                         if datasheet else None})
                            print(f"{shape} {fmt:5s} {name:24s} M={M:<3d} {cache:4s} "
                                  f"{st['median_us']:8.1f} us  p10 {st['p10_us']:.1f} "
                                  f"p90 {st['p90_us']:.1f}  {gbps:7.0f} GB/s")
                    except Exception as e:
                        rows.append({**row, "status": "error", "stage": "run", "error": repr(e),
                                     "trace": traceback.format_exc()[-2000:]})
                del insts
                gc.collect()
                torch.cuda.empty_cache()
    return {"kind": "bench_moe", "env": env, "args": vars(args),
            "copy_bw": {"peak_measured_gbps": peak_meas,
                        "source": cbw.get("_path", args.copy_bw) if cbw else None},
            "datasheet_gbps": datasheet,
            "bytes_model": "distinct experts actually routed x per-expert weight bytes "
                           "+ activation/intermediate/partials",
            "rows": rows}


def main(argv=None) -> int:
    args = parse(argv)
    if args.dry_run:
        rows = []
        for shape in args.shapes:
            for fmt in args.fmt:
                for b in args.backends or DEFAULT_BACKENDS[fmt]:
                    for M in args.M:
                        for cache in args.cache:
                            rows.append(dict(shape=shape, fmt=fmt, backend=b, M=M,
                                             cache=cache, routing=args.routing,
                                             weights=args.weights, status="planned"))
        payload = {"kind": "bench_moe", "dry_run": True, "args": vars(args),
                   "copy_bw": {"peak_measured_gbps": None}, "datasheet_gbps": None,
                   "rows": rows}
        if args.out:
            write_json(Path(args.out), payload)
        else:
            print(json.dumps({"planned_rows": len(rows), "replays": args.replays,
                              "out": str(result_path("bench_moe"))}, indent=1))
        return 0
    payload = run(args)
    write_json(Path(args.out) if args.out else result_path("bench_moe", "_".join(args.fmt)),
               payload)
    bad = [r for r in payload["rows"] if r["status"] in ("error", "failed_check")]
    for r in bad:
        print(f"!! {r['status']}: {r['shape']} {r.get('fmt')} {r['backend']} "
              f"M={r.get('M')} {r.get('error', r.get('check_rel_err'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
