#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from common import REPO, copies_for_cold, environment, out_root, time_graph

from moe_decode_kernels.ref.moe_ref import SHAPES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--fmt", nargs="+", default=["w4a16", "bf16"], choices=["w4a16", "bf16"])
    ap.add_argument("--buckets", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--quick", action="store_true", help="reduced search space")
    ap.add_argument("--replays", type=int, default=60)
    ap.add_argument("--install", action="store_true",
                    help="write into moe_decode_kernels/kernels/configs (else $MOE_DECODE_OUT/configs)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    from moe_decode_kernels.kernels.configs import candidate_space
    if args.dry_run:
        sizes = {f: sum(1 for _ in candidate_space(f, 1, args.quick)) for f in args.fmt}
        print(json.dumps({"shapes": args.shapes, "fmt": args.fmt, "buckets": args.buckets,
                          "candidates_per_gemm": sizes,
                          "out": str(REPO / "moe_decode_kernels/kernels/configs") if args.install
                          else str(out_root() / "configs")}, indent=1))
        return 0

    import torch
    from moe_decode_kernels.kernels.configs import default_config, write_table
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    from moe_decode_kernels.ref import quant as Q
    from moe_decode_kernels.ref.moe_ref import make_problem, moe_ref
    from moe_decode_kernels.utils import arch_of

    dev = torch.device("cuda")
    arch = arch_of(dev)
    env = environment()
    for shape in args.shapes:
        E, N, H, k = SHAPES[shape]
        _, w13, w2, _, _ = make_problem(E, N, H, k, 1, seed=7)
        for fmt in args.fmt:
            if fmt == "w4a16":
                q = Q.quantize_moe(w13, w2, scale_dtype=torch.bfloat16)
                base = dict(w13=Q.pack_kmajor(q.q13), w2=Q.pack_kmajor(q.q2), s13=q.s13, s2=q.s2)
                r13, r2 = q.dequant()
                pe = 3 * N * H / 2 * (1 + 4 / 128)
            else:
                base = dict(w13=w13.to(torch.bfloat16), w2=w2.to(torch.bfloat16))
                r13, r2 = base["w13"].float(), base["w2"].float()
                pe = 3 * N * H * 2
            free = torch.cuda.mem_get_info()[0]
            R = copies_for_cold(k * pe, E * pe, 0.5 * free)
            copies = [{n: t.to(dev).contiguous() for n, t in base.items()} for _ in range(R)]
            r13, r2 = r13.to(dev), r2.to(dev)
            table, log = {}, []
            for M in args.buckets:
                _, _, _, ids, tw = make_problem(E, N, H, k, M, seed=100 + M)
                x = torch.randn(M, H, generator=torch.Generator().manual_seed(M))
                x, ids, tw = x.to(dev, torch.bfloat16), ids.to(dev), tw.to(dev)
                ref = moe_ref(x, r13, r2, ids, tw, intermediate_dtype=torch.bfloat16,
                              out_dtype=torch.float32)

                def measure(cfg):
                    def call(c):
                        return moe_forward(x, c["w13"], c["w2"], ids, tw, s13=c.get("s13"),
                                           s2=c.get("s2"), cfg=cfg)
                    out = call(copies[0]).float()
                    rel = ((out - ref).norm() / ref.norm()).item()
                    if not (rel < 2e-2):
                        raise ValueError(f"check failed rel={rel:.3e}")
                    return time_graph([lambda c=c: call(c) for c in copies],
                                      replays=args.replays)["median_us"]

                best = default_config(E, N, H, M, fmt)
                best_t = measure(best)
                log.append({"M": M, "cfg": best.to_dict(), "us": best_t, "role": "default"})
                for role in ("fc1", "fc2"):
                    for g in candidate_space(fmt, M, args.quick):
                        cfg = dataclasses.replace(best, **{role: g})
                        try:
                            t = measure(cfg)
                        except Exception as e:
                            log.append({"M": M, "cfg": cfg.to_dict(), "error": repr(e)[:300]})
                            continue
                        log.append({"M": M, "cfg": cfg.to_dict(), "us": t, "role": role})
                        if t < best_t:
                            best, best_t = cfg, t
                for fold in (not best.fold_routing,):
                    cfg = dataclasses.replace(best, fold_routing=fold)
                    try:
                        t = measure(cfg)
                    except Exception as e:
                        log.append({"M": M, "cfg": cfg.to_dict(), "error": repr(e)[:300]})
                        continue
                    log.append({"M": M, "cfg": cfg.to_dict(), "us": t, "role": "fold"})
                    if t < best_t:
                        best, best_t = cfg, t
                table[M] = best
                print(f"{shape} {fmt} M<={M}: {best_t:.1f} us  {best.to_dict()}")
            meta = {"generated_by": "bench/autotune.py", "env": env, "copies": R,
                    "replays": args.replays, "quick": args.quick,
                    "best_us": {str(m): next(l["us"] for l in reversed(log)
                                             if l["M"] == m and l.get("cfg") == table[m].to_dict()
                                             and "us" in l) for m in table}}
            target = None if args.install else out_root() / "configs"
            p = write_table(E, N, H, fmt, arch, table, meta, target)
            log_path = (out_root() / "results" / "autotune" /
                        f"{arch}_{fmt}_E{E}_N{N}_H{H}.log.json")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            json.dump(log, open(log_path, "w"), indent=1)
            print(f"wrote {p}\nwrote {log_path}")
            del copies
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
