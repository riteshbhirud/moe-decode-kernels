#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from common import copies_for_cold, environment, result_path, time_graph, write_json

from moe_decode_kernels.ref.moe_ref import SHAPES


def loop_ops(ttgir: str) -> dict:
    """Count layout and shared-memory ops between the last scf.for (the K loop) and its yield."""
    lines = ttgir.splitlines()
    start = max(i for i, ln in enumerate(lines) if "scf.for" in ln)
    body = []
    for ln in lines[start + 1:]:
        if "scf.yield" in ln:
            break
        body.append(ln)
    return {"convert_layout": sum("ttg.convert_layout" in ln for ln in body),
            # a local_alloc with an operand stores a register tile to shared memory
            "shared_write_back": sum("ttg.local_alloc %" in ln for ln in body),
            "local_load": sum("ttg.local_load" in ln for ln in body),
            "dot": sum("tt.dot" in ln for ln in body)}


def ptx_ops(ptx: str) -> dict:
    return {op: ptx.count(op) for op in (
        "st.shared::cta.b16", "cvt.rn.bf16.f32", "cvt.rn.f32.s32", "cp.async.cg.shared.global",
        "ldmatrix.sync", "mma.sync")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Time the W4A16 FC1 and FC2 kernels alone, and the whole layer, cold")
    ap.add_argument("--shape", default="E64_N1408_H2048_k6", choices=list(SHAPES))
    ap.add_argument("--M", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--fc1", nargs="+", default=["32,128,4,3", "64,128,4,3"],
                    help="block_w,block_k,num_warps,num_stages; one per M, or one for all")
    ap.add_argument("--fc2", nargs="+", default=["64,128,4,3"])
    ap.add_argument("--fold-max-M", type=int, default=1, help="fold routing up to this M")
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--tag", default="")
    ap.add_argument("--copy-bw", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-ir", default=None)
    args = ap.parse_args(argv)

    import bench_moe
    import torch
    import triton

    from moe_decode_kernels.kernels import moe_triton as K
    from moe_decode_kernels.kernels.config_types import GemmCfg, MoECfg
    from moe_decode_kernels.ref import quant as Q

    def tile(specs, i):
        return GemmCfg(*(int(v) for v in specs[min(i, len(specs) - 1)].split(",")))

    E, N, H, k = SHAPES[args.shape]
    G, dev = Q.GROUP_SIZE, torch.device("cuda")
    w13, w2, _, _ = bench_moe.load_weights(
        argparse.Namespace(weights="synthetic", seed=0), args.shape)
    q = Q.quantize_moe(w13.float(), w2.float(), scale_dtype=torch.bfloat16)
    host = (Q.pack_kmajor(q.q13), q.s13.contiguous(), Q.pack_kmajor(q.q2), q.s2.contiguous())
    peak = json.load(open(args.copy_bw))["peak_measured_gbps"] if args.copy_bw else None
    per_gemm = 2 * N * H
    copy_bytes = 2 * E * per_gemm * (0.5 + 2 / G)
    rows = []
    for i, M in enumerate(args.M):
        x, ids, tw = (t.to(dev) for t in bench_moe.make_inputs(M, E, H, k, None, "random", 0))
        ids = ids.reshape(M, k).to(torch.int32)
        P, distinct, fold = M * k, len(set(ids.flatten().tolist())), M <= args.fold_max_M
        cfg = MoECfg(fc1=tile(args.fc1, i), fc2=tile(args.fc2, i), fold_routing=fold)
        gemm_w = distinct * per_gemm * (0.5 + 2 / G)
        gemm2_w = gemm_w / 2
        R = copies_for_cold(gemm2_w, copy_bytes, 0.6 * torch.cuda.mem_get_info()[0])
        ws = [tuple(t.to(dev) for t in host) for _ in range(R)]
        captured = []

        # Record the launches moe_forward makes, so the timed calls are exactly its own.
        real = K._gemm_kernel

        class Spy:
            def __getitem__(self, grid):
                def launch(*a, **kw):
                    captured.append((grid, a, kw))
                    return real[grid](*a, **kw)
                return launch

        def forward(w):
            return K.moe_forward(x, w[0], w[2], ids, tw, s13=w[1], s2=w[3], cfg=cfg)

        K._gemm_kernel = Spy()
        try:
            out = forward(ws[0])
        finally:
            K._gemm_kernel = real
        sha = hashlib.sha256(out.float().cpu().numpy().tobytes()).hexdigest()[:16]
        (g1, a1, k1), (g2, a2, k2) = captured

        def fc1(w):
            return real[g1](a1[0], w[0], w[1], *a1[3:], **k1)

        def fc2(w):
            return real[g2](a2[0], w[2], w[3], *a2[3:], **k2)

        act = {"fc1": M * H * 2, "fc2": P * N * 2}
        nbytes = {"fc1": gemm_w + act["fc1"], "fc2": gemm2_w + act["fc2"]}
        nbytes["layer"] = nbytes["fc1"] + nbytes["fc2"]
        for name, fn, g in (("fc1", fc1, cfg.fc1), ("fc2", fc2, cfg.fc2), ("layer", forward, None)):
            ops = None
            if g is not None:
                kernel = fn(ws[0])
                ops = {"k_loop": loop_ops(str(kernel.asm["ttgir"])),
                       "ptx": ptx_ops(str(kernel.asm["ptx"]))}
                if args.dump_ir:
                    d = Path(args.dump_ir) / f"M{M}_{name}"
                    d.mkdir(parents=True, exist_ok=True)
                    for ext in ("ttgir", "ptx"):
                        (d / f"kernel.{ext}").write_text(str(kernel.asm[ext]))
            st = time_graph([lambda w=w: fn(w) for w in ws], replays=args.replays)
            gbps = nbytes[name] / st["median_us"] / 1e3
            rows.append({"tag": args.tag, "M": M, "what": name, "fold": fold,
                         "tile": vars(g) if g else None, "bytes_read": nbytes[name],
                         "read_GBps": gbps, "pct_copy_bw": 100 * gbps / peak if peak else None,
                         "distinct_experts": distinct, "weight_copies": R,
                         "layer_output_sha256": sha, "ir": ops, **st})
            print(f"{args.tag:10s} M={M:<2d} {name:5s} {st['median_us']:7.2f} us  p10 "
                  f"{st['p10_us']:.2f} p90 {st['p90_us']:.2f}  {gbps:6.0f} GB/s  "
                  f"{100 * gbps / peak if peak else 0:4.1f}%  out {sha}  {ops or ''}", flush=True)
        del ws, captured, a1, a2
        torch.cuda.empty_cache()
    write_json(Path(args.out) if args.out else result_path("time_gemms", args.tag),
               {"kind": "time_gemms", "env": environment(), "args": vars(args),
                "copy_bw_gbps": peak, "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
