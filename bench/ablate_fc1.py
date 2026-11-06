#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import copies_for_cold, environment, result_path, time_graph, write_json

from moe_decode_kernels.ref.moe_ref import SHAPES

VARIANTS = {
    "load": "load packed INT4 words, reduce",
    "load_dequant": "also load scales, unpack, centre and convert to BF16 (load layout); xor",
    "load_dequant_tile": "same, reshaped to a [W, K] tile as in the kernel (adds a convert_layout "
                         "the kernel does not have)",
    "full": "the FC1 kernel itself (_gemm_kernel): also loads x, dots, SwiGLU, stores",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="FC1 W4A16 ablation ladder: load, load+dequant, full kernel; one tile config")
    ap.add_argument("--shape", default="E64_N1408_H2048_k6", choices=list(SHAPES))
    ap.add_argument("--M", type=int, default=1)
    ap.add_argument("--tiles", nargs="+", default=["32,128,4,3"],
                    help="block_w,block_k,num_warps,num_stages")
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--copy-bw", default=None, help="copy_bw JSON, for percent of the ceiling")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-ir", default=None, help="directory for TTIR, TTGIR, LLVM IR and PTX")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    tiles = [tuple(int(v) for v in t.split(",")) for t in args.tiles]
    if args.dry_run:
        print(json.dumps({"variants": VARIANTS, "tiles": tiles, "shape": args.shape,
                          "M": args.M}, indent=1))
        return 0

    import bench_moe
    import torch
    import triton
    from ablate_fc1_kernel import _fc1_ablate

    from moe_decode_kernels.kernels.moe_triton import _gemm_kernel, t_pad
    from moe_decode_kernels.ref import quant as Q

    E, N, H, k = SHAPES[args.shape]
    M, dev = args.M, torch.device("cuda")
    w13, w2, _, _ = bench_moe.load_weights(
        argparse.Namespace(weights="synthetic", seed=0), args.shape)
    q = Q.quantize_moe(w13.float(), w2.float(), scale_dtype=torch.bfloat16)
    x, ids, _ = (t.to(dev) for t in bench_moe.make_inputs(M, E, H, k, None, "random", 0))
    ids = ids.reshape(-1).to(torch.int32)
    active = sorted(set(ids.tolist()))
    P, slots, tp = M * k, min(E, M * k), t_pad(M)
    n = 2 * N * H
    nbytes = {"load": len(active) * n / 2}
    nbytes["load_dequant"] = nbytes["load"] + len(active) * n / Q.GROUP_SIZE * 2
    nbytes["load_dequant_tile"] = nbytes["load_dequant"]
    nbytes["full"] = nbytes["load_dequant"] + P * H * 2
    copy_bytes = E * n / 2 * (1 + 4 / Q.GROUP_SIZE)
    R = copies_for_cold(nbytes["load"], copy_bytes, 0.6 * torch.cuda.mem_get_info()[0])
    packed = Q.pack_kmajor(q.q13)
    ws = [(packed.to(dev), q.s13.to(dev).contiguous()) for _ in range(R)]
    w, s = ws[0]
    peak = json.load(open(args.copy_bw))["peak_measured_gbps"] if args.copy_bw else None
    meta = dict(T_PAD=tp, BLOCK_P=max(16, triton.next_power_of_2(P)),
                BLOCK_E=min(64, triton.next_power_of_2(E)), GROUP=Q.GROUP_SIZE)

    # Host values for the partial variants: proves the loads and unpacking really happen.
    words = packed[active].to(torch.int64).sum(-1)
    want_load = (((words + 2**31) % 2**32) - 2**31).to(torch.int32)
    vals = (q.q13[active].float() - Q.ZERO_POINT).to(torch.bfloat16).view(torch.int16)
    scale_sums = q.s13[active].float().sum(-1)

    def want_dequant(chunk, tile):
        # The kernel xors over K chunks (and, in the load's layout, over the 8 nibbles of a word).
        v = vals.reshape(len(active), 2 * N, -1, chunk)
        if not tile:
            v = v.reshape(len(active), 2 * N, -1, chunk // 8, 8).transpose(-1, -2)
            v = v.reshape(len(active), 2 * N, -1, chunk // 8)
        x = v[:, :, 0].clone()
        for c in range(1, v.shape[2]):
            x ^= v[:, :, c]
        return x.to(torch.int64).sum(-1).float() + scale_sums

    rows = []
    for bw, bk, warps, stages in tiles:
        kg = max(1, bk // Q.GROUP_SIZE)
        grid = (slots, triton.cdiv(N, bw))
        tile = dict(BLOCK_W=bw, BLOCK_K=bk // kg, K_GROUPS=kg, num_warps=warps,
                    num_stages=stages, **meta)
        outs = {"load": torch.zeros(slots, 2 * N, dtype=torch.int32, device=dev),
                "load_dequant": torch.zeros(slots, 2 * N, dtype=torch.float32, device=dev),
                "load_dequant_tile": torch.zeros(slots, 2 * N, dtype=torch.float32, device=dev),
                "full": torch.zeros(P, N, dtype=torch.bfloat16, device=dev)}

        def call(variant, w, s):
            o = outs[variant]
            if variant == "full":
                return _gemm_kernel[grid](
                    x, w, s, o, ids, ids, ids, ids, P, E, N, H, k, x.stride(0), *w.stride(),
                    *s.stride(), o.stride(0), FC1=True, W4=True, DOT_F32=False,
                    DOT_PRECISION=None, FOLD=True, **tile)
            return _fc1_ablate[grid](
                w, s, o, ids, P, E, N, H, w.stride(0), w.stride(1), s.stride(0), s.stride(1),
                DEQUANT=variant != "load", RESHAPE=variant == "load_dequant_tile", **tile)

        for variant in VARIANTS:
            kernel = call(variant, w, s)
            if args.dump_ir:
                d = Path(args.dump_ir) / f"w{bw}_k{bk}_{warps}w_{stages}s" / variant
                d.mkdir(parents=True, exist_ok=True)
                for ext in ("ttir", "ttgir", "llir", "ptx"):
                    (d / f"kernel.{ext}").write_text(str(kernel.asm[ext]))
            got = outs[variant][:len(active)].cpu()
            if variant == "load":
                assert torch.equal(got, want_load), "load variant returned wrong sums"
            elif variant != "full":
                want = want_dequant(bk // kg, variant == "load_dequant_tile")
                rel = ((got - want).norm() / want.norm()).item()
                assert rel < 1e-4, f"{variant} variant: rel err {rel:.2e}"
            st = time_graph([lambda c=c: call(variant, *c) for c in ws], replays=args.replays)
            gbps = nbytes[variant] / (st["median_us"] * 1e-6) / 1e9
            rows.append({"variant": variant, "what": VARIANTS[variant], "block_w": bw,
                         "block_k": bk, "num_warps": warps, "num_stages": stages,
                         "grid": list(grid), "bytes_read": nbytes[variant], "read_GBps": gbps,
                         "pct_copy_bw": 100 * gbps / peak if peak else None, **st})
            pct = f"  {100 * gbps / peak:5.1f}% of copy_bw" if peak else ""
            print(f"w{bw}/k{bk}/{warps}w/{stages}s {variant:17s} {st['median_us']:7.2f} us  "
                  f"p10 {st['p10_us']:.2f} p90 {st['p90_us']:.2f}  {gbps:7.1f} GB/s{pct}",
                  flush=True)
    write_json(Path(args.out) if args.out else result_path("ablate_fc1"),
               {"kind": "ablate_fc1", "env": environment(), "args": vars(args),
                "copy_bw_gbps": peak, "weight_copies": R, "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
