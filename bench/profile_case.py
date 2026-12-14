#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

import common

from moe_decode_kernels.ref.moe_ref import SHAPES


def run_backend(args) -> int:
    """Replay one backend in a CUDA graph, with the inputs and weights bench_moe uses.

    The profiler API is only on around the replays, so use ncu --profile-from-start off or
    nsys --capture-range=cudaProfilerApi.
    """
    import bench_moe
    import torch

    from moe_decode_kernels.backend import MoEWeights, get
    from moe_decode_kernels.ref import quant as Q

    E, N, H, k = SHAPES[args.shape]
    dev = torch.device("cuda")
    w13, w2, _, _ = bench_moe.load_weights(
        argparse.Namespace(weights="synthetic", seed=0), args.shape)
    if args.fmt == "w4a16":
        mw = MoEWeights.from_quant(
            Q.quantize_moe(w13.float(), w2.float(), scale_dtype=torch.bfloat16), top_k=k)
    else:
        mw = MoEWeights.from_dense(w13, w2, top_k=k)
    x, ids, tw = (t.to(dev) for t in bench_moe.make_inputs(args.M, E, H, k, None, "random", 0))
    insts = []
    for _ in range(args.copies):
        inst = get(args.backend)()
        inst.prepare(mw, dev)
        inst.warmup(x, ids, tw)
        insts.append(inst)
    flush = torch.empty(2 * common.l2_bytes(), dtype=torch.uint8, device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for inst in insts:
            inst.forward(x, ids, tw)
    for _ in range(3):
        g.replay()
    flush.zero_()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for _ in range(args.iters):
        g.replay()
        if args.flush:
            flush.zero_()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    distinct = int(torch.unique(ids).numel())
    nbytes = (distinct * bench_moe.per_expert_bytes(args.fmt, N, H)
              + bench_moe.act_bytes(args.M, N, H, k))
    print(json.dumps({**vars(args), "bytes_per_forward": nbytes}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Run one MoE decode case eagerly, for use under Nsight Compute (ncu)")
    ap.add_argument("--shape", default="E64_N1408_H2048_k6", choices=list(SHAPES))
    ap.add_argument("--fmt", default="w4a16", choices=["w4a16", "bf16"])
    ap.add_argument("--M", type=int, default=1)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--fold", action="store_true", help="routing computed inside FC1/FC2")
    ap.add_argument("--backend", default=None,
                    help="profile this registered backend inside a CUDA graph")
    ap.add_argument("--copies", type=int, default=1,
                    help="with --backend: weight copies per graph (cold cache as in bench_moe)")
    ap.add_argument("--flush", action="store_true",
                    help="with --backend: overwrite L2 between replays")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps(vars(args), indent=1))
        return 0
    if args.backend:
        return run_backend(args)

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
