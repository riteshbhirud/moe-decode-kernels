#!/usr/bin/env python3
"""Registers, shared memory and resident blocks per SM of CuTe FC1/FC2 kernels, no ncu.

`run` (under nsys -t cuda,nvtx --capture-range=cudaProfilerApi): compiles FC1 and FC2 of each
given tile with the cubin kept, launches one layer forward per tile inside an NVTX range, then
loads each cubin with the driver API and reads the kernel's registers per thread and static
shared memory (cuFuncGetAttribute).
`report`: takes the dynamic shared memory each kernel was launched with from the nsys export
(CUPTI records it), then asks the CUDA occupancy API (cuOccupancyMaxActiveBlocksPerMultiprocessor)
for resident blocks per SM with that block size and dynamic shared memory.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from common import environment, write_json


def _check(r):
    err, *rest = r
    if int(err):
        raise RuntimeError(f"CUDA driver error {err}")
    return rest[0] if len(rest) == 1 else rest


def _function(cubin: Path):
    import cuda.bindings.driver as drv
    mod = _check(drv.cuModuleLoad(str(cubin).encode()))
    n = _check(drv.cuModuleGetFunctionCount(mod))
    fns = _check(drv.cuModuleEnumerateFunctions(n, mod))
    names = [_check(drv.cuFuncGetName(f)) for f in fns]
    names = [s.decode() if isinstance(s, bytes) else str(s) for s in names]
    k = [i for i, s in enumerate(names) if "kernel" in s]
    assert len(k) == 1, names
    _check(drv.cuFuncLoad(fns[k[0]]))   # lazy module loading: load before querying attributes
    return fns[k[0]], names[k[0]]


def _attrs(f):
    import cuda.bindings.driver as drv
    A = drv.CUfunction_attribute
    return {"registers_per_thread": _check(drv.cuFuncGetAttribute(A.CU_FUNC_ATTRIBUTE_NUM_REGS, f)),
            "static_shared_bytes": _check(drv.cuFuncGetAttribute(
                A.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f)),
            "local_bytes_per_thread": _check(drv.cuFuncGetAttribute(
                A.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)),
            "max_threads_per_block": _check(drv.cuFuncGetAttribute(
                A.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f))}


def cases(args):
    import bench_real as B
    out = []
    for path in args.tuned:
        t = json.load(open(path))
        row = next(r for r in t["rows"] if r["M"] == args.M)
        out.append((t["args"]["backend"], B.restore("cute", row["top"][0]["tile"])))
    return out


def cmd_run(args):
    import torch
    from cutlass.base_dsl.compiler import DumpDir, KeepCUBIN

    from moe_decode_kernels.kernels import gemm_cute as G
    from moe_decode_kernels.ref import quant as Q
    E, N, H, k = args.shape
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(0)
    q = Q.quantize_moe(torch.randn(E, 2 * N, H, generator=g) / H ** 0.5,
                       torch.randn(E, H, N, generator=g) / N ** 0.5, scale_dtype=torch.bfloat16)
    w13, w2 = Q.pack_mma(q.q13).to(dev), Q.pack_mma(q.q2).to(dev)
    s13, s2 = (Q.pack_scales_mma(s).to(dev, torch.bfloat16) for s in (q.s13, q.s2))
    x = torch.randn(args.M, H, generator=g).to(torch.bfloat16).to(dev)
    ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(args.M)]).int().to(dev)
    tw = torch.rand(args.M, k, generator=g).to(dev)
    res = []
    torch.cuda.profiler.start()     # one capture; cases are told apart by their NVTX ranges
    for label, (c1, c2) in cases(args):
        kern = {}
        for name, comp, c in (("fc1", G.compile_fc1, c1), ("fc2", G.compile_fc2, c2)):
            d = args.out_dir / f"{label}_{name}"
            d.mkdir(parents=True, exist_ok=True)
            comp(E, N, H, k, args.M, c, options=(KeepCUBIN(), DumpDir(str(d))))
            cubins = sorted(d.glob("*.cubin"))
            assert len(cubins) == 1, cubins
            f, fname = _function(cubins[0])
            kern[name] = {"cfg": vars(c), "cubin": cubins[0].name, "function": fname,
                          "threads_per_block": 32 * c.warps, **_attrs(f)}
        G.moe_forward(x, w13, s13, w2, s2, ids, tw, fc1=c1, fc2=c2)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(label)
        G.moe_forward(x, w13, s13, w2, s2, ids, tw, fc1=c1, fc2=c2)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        res.append({"label": label, "kernels": kern})
        print(label, json.dumps(kern), flush=True)
    torch.cuda.profiler.stop()
    write_json(args.out, {"kind": "occupancy_run", "env": environment(), "args": vars(args),
                          "cases": res})
    return 0


QUERY = """
SELECT s.value, k.start, k.gridX * k.gridY * k.gridZ, k.blockX * k.blockY * k.blockZ,
       k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
WHERE k.start >= ? AND k.end <= ? ORDER BY k.start
"""
RANGES = """
SELECT COALESCE(e.text, s.value), e.start, e.end FROM NVTX_EVENTS e
LEFT JOIN StringIds s ON s.id = e.textId WHERE e.end IS NOT NULL
"""


def cmd_report(args):
    import cuda.bindings.driver as drv
    import torch
    torch.zeros(1, device="cuda")                     # a context for the driver API
    run = json.load(open(args.run))
    con = sqlite3.connect(f"file:{args.sqlite}?mode=ro", uri=True)
    ranges = {t: (a, b) for t, a, b in con.execute(RANGES).fetchall() if t}
    dev = torch.cuda.get_device_properties(0)
    out = []
    for c in run["cases"]:
        a, b = ranges[c["label"]]
        ks = con.execute(QUERY, (a, b)).fetchall()
        ours = [r for r in ks if "kernel_cutlass" in r[0]]
        assert len(ours) == 2, ks
        for (name, kv), r in zip(c["kernels"].items(), ours):
            f, _ = _function(Path(args.run).parent / "cubins" / f"{c['label']}_{name}" / kv["cubin"])
            assert r[4] == kv["registers_per_thread"], (r, kv)
            blocks = _check(drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, r[3], r[6]))
            row = {"label": c["label"], "gemm": name, "cfg": kv["cfg"], "grid_ctas": r[2],
                   "threads_per_block": r[3], "registers_per_thread": r[4],
                   "static_shared_bytes": r[5], "dynamic_shared_bytes": r[6],
                   "local_bytes_per_thread": kv["local_bytes_per_thread"],
                   "blocks_per_sm": blocks, "warps_per_sm": blocks * r[3] // 32,
                   "sms": dev.multi_processor_count,
                   "resident_ctas_on_gpu": blocks * dev.multi_processor_count}
            out.append(row)
            print(json.dumps(row))
    con.close()
    write_json(args.out, {"kind": "occupancy", "run": run["args"], "env": run["env"],
                          "method": "registers from the cubin (cuFuncGetAttribute) and nsys/CUPTI; "
                          "dynamic shared memory as launched (CUPTI); blocks per SM from "
                          "cuOccupancyMaxActiveBlocksPerMultiprocessor", "rows": out})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tuned", nargs="+", type=Path, required=True,
                   help="bench_real tune JSONs; each one's best tile at --M")
    r.add_argument("--M", type=int, default=1)
    r.add_argument("--shape", type=int, nargs=4, default=[64, 1408, 2048, 6])
    r.add_argument("--out-dir", type=Path, required=True, help="cubins go to OUT_DIR/<case>_<gemm>")
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("report")
    s.add_argument("--sqlite", type=Path, required=True)
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
