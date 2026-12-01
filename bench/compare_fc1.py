#!/usr/bin/env python3
"""FC1 of the W4A16 layer, cold: CuTe DSL, Triton, vLLM Marlin, vLLM Humming.

"gemm" is the gate/up GEMM launch alone. "stage" is everything each backend launches between the
routed ids and the FC2 input: its routing or alignment kernel, the GEMM and SwiGLU. The CuTe
kernel does all of that in one launch, and the Triton kernel includes SwiGLU, so compare backends
by "stage".
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import traceback
from pathlib import Path

from common import copies_for_cold, environment, result_path, time_graph, write_json

from moe_decode_kernels.ref.moe_ref import SHAPES

BACKENDS = ["cute", "triton", "marlin", "humming"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--M", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--backends", nargs="+", default=BACKENDS, choices=BACKENDS)
    ap.add_argument("--replays", type=int, default=200)
    ap.add_argument("--copy-bw", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    import bench_moe
    import torch

    from moe_decode_kernels.backend import MoEWeights, get
    from moe_decode_kernels.kernels import moe_triton as T
    from moe_decode_kernels.ref import quant as Q

    dev, rows = torch.device("cuda"), []
    peak = json.load(open(args.copy_bw))["peak_measured_gbps"] if args.copy_bw else None

    def cute(q, mw, M, N, k):
        from moe_decode_kernels.kernels import gemm_cute as C
        w, s = Q.pack_mma(q.q13).to(dev), Q.pack_scales_mma(q.s13).to(dev)

        def call(x, ids):
            return C.fc1_forward(x, w, s, ids)
        return call, call, vars(C.get_cfg(C.TUNED_FC1, w.shape[0], N, x_dim(q), k, M))

    def triton(q, mw, M, N, k):
        inst = get("triton_decode_w4a16")()
        inst.prepare(mw, dev)
        from moe_decode_kernels.kernels.configs import get_config
        E, H = inst.w13.shape[0], x_dim(q)
        cfg, real = get_config(E, N, H, M, "w4a16", dev), T._gemm_kernel
        tw, cap = torch.ones(M, k, device=dev), []

        class Spy:  # the launch moe_forward makes for FC1, without the ones after it
            def __getitem__(self, grid):
                def launch(*a, **kw):
                    if not cap:
                        cap.append((grid, a, kw))
                return launch

        def prepare(x, ids):
            cap.clear()
            combine, T._combine_kernel, T._gemm_kernel = T._combine_kernel, Spy(), Spy()
            try:
                T.moe_forward(x, inst.w13, inst.w2, ids, tw, s13=inst.s13, s2=inst.s2, cfg=cfg)
            finally:
                T._combine_kernel, T._gemm_kernel = combine, real
            return cap[0]

        def stage(x, ids):
            grid, a, kw = prepare(x, ids)
            real[grid](*a, **kw)
            return a[3]

        saved = {}

        def gemm(x, ids):
            if "a" not in saved:
                saved["a"] = prepare(x, ids)
            grid, a, kw = saved["a"]
            real[grid](*a, **kw)
            return a[3]
        return stage, gemm, {**vars(cfg.fc1), "fold": cfg.fold_routing}

    def marlin(q, mw, M, N, k):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.fused_moe.activation import (
            ApplyMoEActivationConfig, MoEActivation, apply_moe_activation)
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size)
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            get_marlin_workspace)
        from vllm.scalar_type import scalar_types
        inst = get("vllm_marlin_w4a16")()
        inst.prepare(mw, dev)
        E, H, ws = mw.E, mw.H, get_marlin_workspace(dev)
        tw = torch.ones(M, k, device=dev)
        bm = next((b for b in (8, 16, 32, 48, 64) if M * k / E / b < 0.9), 64)

        def align(ids):
            return moe_align_block_size(ids, bm, E, None, ignore_invalid_experts=True)

        def run(x, al):
            out = torch.empty(M * k, 2 * N, dtype=x.dtype, device=dev)
            return ops.moe_wna16_marlin_gemm(
                x, out, inst.w1, None, inst.s1, None, None, ws, *al[:3], tw, moe_block_size=bm,
                top_k=k, mul_topk_weights=False, b_q_type=scalar_types.uint4b8, size_m=M,
                size_n=2 * N, size_k=H, use_atomic_add=False, use_fp32_reduce=True,
                is_zp_float=False)

        def stage(x, ids):
            inter = torch.empty(M * k, N, dtype=x.dtype, device=dev)
            apply_moe_activation(MoEActivation.SILU, inter, run(x, align(ids)),
                                 activation_config=ApplyMoEActivationConfig())
            return inter
        saved = {}

        def gemm(x, ids):
            if "a" not in saved:
                saved["a"] = align(ids)
            return run(x, saved["a"])
        return stage, gemm, {"block_m": bm}

    def humming(q, mw, M, N, k):
        inst = get("vllm_humming_w4a16")()
        inst.prepare(mw, dev)
        saved = {}

        def gemm(x, ids):
            if "a" not in saved:
                saved["a"] = inst.ex.prepare_humming_moe_kwargs(ids, None, None)[0]
            out = torch.empty(M * k, inst.ex._gate_up_dim, dtype=x.dtype, device=dev)
            return inst.fc1_gemm(x, out, saved["a"])
        m = M * k
        tile = next((c for lo, hi, c in inst.ex.w13_tuning_config if lo < m <= hi), None)
        return inst.fc1, gemm, {"tile": tile}

    def x_dim(q):
        return q.q13.shape[-1]

    makers = {"cute": cute, "triton": triton, "marlin": marlin, "humming": humming}
    for shape in args.shapes:
        E, N, H, k = SHAPES[shape]
        w13, w2, _, _ = bench_moe.load_weights(
            argparse.Namespace(weights="synthetic", seed=0), shape)
        q = Q.quantize_moe(w13.float(), w2.float(), scale_dtype=torch.bfloat16)
        mw = MoEWeights.from_quant(q, top_k=k)
        dense = q.dequant(torch.float32)[0].to(dev)
        ebytes = 2 * N * H * (0.5 + 2 / Q.GROUP_SIZE)
        R = copies_for_cold(k * ebytes, 1.6 * E * ebytes, 0.6 * torch.cuda.mem_get_info()[0])
        for M in args.M:
            x, ids, _ = bench_moe.make_inputs(M, E, H, k, None, "random", 0)
            x, ids = x.to(dev), ids.to(dev, torch.int32).reshape(M, k).contiguous()
            ref = torch.cat([torch.einsum("pnh,h->pn", dense[r.long()], v.float())
                             for r, v in zip(ids, x)])
            gate, up = ref.chunk(2, dim=-1)
            ref = torch.nn.functional.silu(gate) * up
            distinct = len(set(ids.flatten().tolist()))
            nbytes = distinct * ebytes + M * H * 2
            for name in args.backends:
                base = {"shape": shape, "M": M, "backend": name, "distinct_experts": distinct,
                        "bytes_read": nbytes}
                try:
                    insts = [makers[name](q, mw, M, N, k) for _ in range(R)]
                    out = insts[0][0](x, ids)[:, :N].float()
                    rel = ((out - ref).norm() / ref.norm()).item()
                    if not math.isfinite(rel) or rel > 1.2e-2:
                        rows.append({**base, "status": "failed_check", "rel_err": rel})
                        print(f"!! {shape} M={M} {name}: rel err {rel}", flush=True)
                        continue
                    res = {}
                    for part, i in (("stage", 0), ("gemm", 1)):
                        st = time_graph([lambda f=f[i]: f(x, ids) for f in insts],
                                        replays=args.replays)
                        gbps = nbytes / st["median_us"] / 1e3
                        res[part] = {**st, "read_GBps": gbps,
                                     "pct_copy_bw": 100 * gbps / peak if peak else None}
                    rows.append({**base, "status": "ok", "rel_err": rel, "tile": insts[0][2],
                                 "weight_copies": R, **res})
                    s, g = res["stage"], res["gemm"]
                    print(f"{shape} M={M:<2d} {name:8s} stage {s['median_us']:7.2f} us "
                          f"({s['p10_us']:.2f}-{s['p90_us']:.2f})  gemm {g['median_us']:7.2f} us "
                          f"({g['p10_us']:.2f}-{g['p90_us']:.2f})  {g['read_GBps']:5.0f} GB/s "
                          f"{g['pct_copy_bw'] or 0:4.1f}%  rel {rel:.2e}  {insts[0][2]}",
                          flush=True)
                except Exception as e:
                    rows.append({**base, "status": "error", "error": repr(e),
                                 "trace": traceback.format_exc()[-3000:]})
                    print(f"!! {shape} M={M} {name}: {traceback.format_exc()[-1500:]}", flush=True)
                finally:
                    insts = None
                    gc.collect()
                    torch.cuda.empty_cache()
        del dense
    write_json(Path(args.out) if args.out else result_path("compare_fc1"),
               {"kind": "compare_fc1", "env": environment(), "args": vars(args),
                "copy_bw_gbps": peak, "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
