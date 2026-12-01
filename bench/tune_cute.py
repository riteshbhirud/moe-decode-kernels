#!/usr/bin/env python3
"""Cold-L2 tile search for the CuTe DSL expert GEMMs. Prints the fastest tiles per M."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

from common import copies_for_cold, environment, result_path, time_graph, write_json

from moe_decode_kernels.ref.moe_ref import SHAPES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--gemms", nargs="+", default=["fc1", "fc2"], choices=["fc1", "fc2"])
    ap.add_argument("--M", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--warps", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--ahead", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--replays", type=int, default=40)
    ap.add_argument("--final-replays", type=int, default=200)
    ap.add_argument("--routings", type=int, default=3, help="random routings to average over")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import bench_moe
    import torch

    from moe_decode_kernels.kernels import gemm_cute as C
    from moe_decode_kernels.ref import quant as Q

    dev, rows, best = torch.device("cuda"), [], {}
    for shape in args.shapes:
        E, N, H, k = SHAPES[shape]
        w13, w2, _, _ = bench_moe.load_weights(
            argparse.Namespace(weights="synthetic", seed=0), shape)
        q = Q.quantize_moe(w13.float(), w2.float(), scale_dtype=torch.bfloat16)
        gemms = {"fc1": (C.fc1_forward, Q.pack_mma(q.q13), Q.pack_scales_mma(q.s13)),
                 "fc2": (C.fc2_forward, Q.pack_mma(q.q2), Q.pack_scales_mma(q.s2))}
        for what in args.gemms:
            fn, pw, ps = gemms[what]
            nbytes = pw.numel() * 4 + ps.numel() * 2
            R = copies_for_cold(k * nbytes / E, nbytes, 0.5 * torch.cuda.mem_get_info()[0])
            ws = [(pw.to(dev), ps.to(dev)) for _ in range(R)]
            for M in args.M:
                inputs = []
                for r in range(args.routings):
                    x, ids, _ = bench_moe.make_inputs(M, E, H, k, None, "random", r)
                    if what == "fc2":
                        x = torch.randn(M * k, N).to(torch.bfloat16)
                    inputs.append((x.to(dev), ids.to(dev, torch.int32).reshape(M, k)))

                def measure(cfg, replays):
                    meds = []
                    for a, ids in inputs:
                        meds.append(time_graph(
                            [lambda w=w, s=s: fn(a, w, s, ids, cfg=cfg) for w, s in ws],
                            replays=replays)["median_us"])
                    return sum(meds) / len(meds)

                times = {}
                for tokens in args.tokens:
                    if tokens > M:
                        continue
                    for warps in args.warps:
                        for ahead in args.ahead:
                            cfg = C.CuteCfg(warps, ahead, tokens)
                            try:
                                times[cfg] = measure(cfg, args.replays)
                            except Exception as e:
                                rows.append({"shape": shape, "what": what, "M": M,
                                             "cfg": vars(cfg), "error": repr(e)[:300]})
                top = sorted(times, key=times.get)[:4]
                top += [c for c in (C.CuteCfg(2, 4, min(M, 4)),) if c not in top and c in times]
                final = {c: measure(c, args.final_replays) for c in top}
                win = min(final, key=final.get)
                best[f"{shape}/{what}/M{M}"] = {**vars(win), "us": final[win]}
                rows += [{"shape": shape, "what": what, "M": M, "cfg": vars(c), "us": t,
                          "final_us": final.get(c)} for c, t in times.items()]
                print(f"{shape} {what} M={M:<2d} " + "  ".join(
                    f"{c.warps},{c.ahead},{c.tokens}: {t:.2f}"
                    for c, t in sorted(final.items(), key=lambda kv: kv[1])), flush=True)
            del ws
            gc.collect()
            torch.cuda.empty_cache()
    write_json(Path(args.out) if args.out else result_path("tune_cute"),
               {"kind": "tune_cute", "env": environment(), "args": vars(args), "best": best,
                "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
