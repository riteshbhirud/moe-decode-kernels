#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import common  # noqa: F401

from moe_decode_kernels.ref.moe_ref import SHAPES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Run one MoE decode case eagerly, for use under Nsight Compute (ncu)")
    ap.add_argument("--shape", default="E64_N1408_H2048_k6", choices=list(SHAPES))
    ap.add_argument("--fmt", default="w4a16", choices=["w4a16", "bf16"])
    ap.add_argument("--M", type=int, default=1)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--fold", action="store_true", help="routing computed inside FC1/FC2")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps(vars(args), indent=1))
        return 0

    import dataclasses

    import torch

    from moe_decode_kernels.kernels.configs import get_config
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    from moe_decode_kernels.ref import quant as Q
    from moe_decode_kernels.ref.moe_ref import make_problem

    E, N, H, k = SHAPES[args.shape]
    dev = torch.device("cuda")
    x, w13, w2, ids, tw = make_problem(E, N, H, k, args.M, seed=0)
    x = x.to(dev, torch.bfloat16)
    ids, tw = ids.to(dev), tw.to(dev)
    if args.fmt == "w4a16":
        q = Q.quantize_moe(w13, w2, scale_dtype=torch.bfloat16)
        a, b = Q.pack_kmajor(q.q13).to(dev), Q.pack_kmajor(q.q2).to(dev)
        kw = dict(s13=q.s13.to(dev), s2=q.s2.to(dev))
    else:
        a, b = w13.to(dev, torch.bfloat16), w2.to(dev, torch.bfloat16)
        kw = {}
    cfg = get_config(E, N, H, args.M, args.fmt, dev)
    if args.fold:
        cfg = dataclasses.replace(cfg, fold_routing=True)
    for _ in range(args.iters):
        moe_forward(x, a, b, ids, tw, cfg=cfg, **kw)
    torch.cuda.synchronize()
    print(json.dumps({**vars(args), "cfg": cfg.to_dict()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
