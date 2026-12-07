#!/usr/bin/env python3
"""Routed-experts layer of DeepSeek-V2-Lite on real weights, hidden states and routing.

  tune: search tiles for one backend on the tuning split (WikiText-2 validation documents).
  eval: time backends on the evaluation split (test documents, never seen by `tune`).

Both use the inputs recorded by real_data.py. Every row is one captured CUDA graph replayed over
many decode steps, each with its own hidden states and routing, with L2 flushed before each replay
and weight copies rotated. Outputs taken from the replayed graph are checked against an FP32
reference that uses the same INT4 integers and scales.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import statistics
import time
import traceback
from pathlib import Path

import real_data as R
from common import GraphTimer, copies_for_cold, environment, out_root, write_json

NAMES = {"cute": "cute_decode_w4a16", "triton": "triton_decode_w4a16",
         "marlin": "vllm_marlin_w4a16", "humming": "vllm_humming_w4a16",
         # FlashInfer main (needs it on PYTHONPATH; see moe_decode_kernels/baselines/flashinfer_main.py)
         "fi_frost_mxint4": "flashinfer_frost_mxint4_w4a16",
         "fi_nvfp4": "flashinfer_sm80_nvfp4_w4a16"}
# Backends whose weights are not our integers: checked against their own dequantized weights.
OWN_WEIGHTS = {"fi_nvfp4": "NVFP4, FlashInfer's quantization of the BF16 checkpoint"}
MAX_REL_ERR = 1.2e-2
AUTO = (-1, -1, -1)


def load_layer(d: Path, layer: int, dev):
    import torch

    from moe_decode_kernels.backend import MoEWeights
    from moe_decode_kernels.ref import quant as Q
    t = torch.load(d / f"L{layer}_weights.pt", map_location=dev)
    q = Q.quantize_moe(t["w13"].float(), t["w2"].float(), scale_dtype=torch.bfloat16)
    return q, lambda k, dense=False: MoEWeights.from_quant(
        q, *((t["w13"], t["w2"]) if dense else ()), top_k=k)


def load_split(d: Path, layer: int, split: str):
    import torch
    t = torch.load(d / f"L{layer}_{split}.pt")
    assert t["split"] == split and t["layer"] == layer
    return t


def weight_bytes(N, H):
    return 3 * N * H * (0.5 + 2 / 128)


class Bench:
    """One backend on one layer: R weight copies, then any number of tiles and M."""

    def __init__(self, backend, weights, k, dev):
        import torch

        from moe_decode_kernels.backend import get
        self.backend, self.k, self.dev, self.H = backend, k, dev, weights.H
        pe = weight_bytes(weights.N, weights.H)
        n = copies_for_cold(k * pe, 1.6 * weights.E * pe, 0.6 * torch.cuda.mem_get_info()[0])
        cls = get(NAMES[backend])
        ok, why = cls.is_available()
        if not ok:
            raise RuntimeError(why)
        self.insts = []
        for _ in range(n):
            self.insts.append(cls())
            self.insts[-1].prepare(weights, dev)

    def time(self, tile, M, samples, replays, keep=0):
        import torch
        for i in self.insts:
            if tile is not None or hasattr(i, "set_tile"):
                i.set_tile(tile)
        bufs = [torch.empty(M, self.H, dtype=torch.bfloat16, device=self.dev),
                torch.zeros(M, self.k, dtype=torch.int32, device=self.dev),
                torch.zeros(M, self.k, dtype=torch.float32, device=self.dev)]
        samples = [[v.to(self.dev) for v in s] for s in samples]
        for b, v in zip(bufs, samples[0]):
            b.copy_(v)
        t = GraphTimer([lambda i=i: i.forward(*bufs) for i in self.insts], bufs)
        us, outs = t.run(samples, replays, keep)
        del t
        return [statistics.median(r) for r in us], outs


def reference(q, samples, dev, dense=None):
    """FP32 math on the dequantized weights; the only rounding is BF16 for the FC1 output.
    `dense`: (w13, w2) to use instead of q's, for OWN_WEIGHTS backends."""
    import torch

    from moe_decode_kernels.ref.moe_ref import moe_ref
    w13, w2 = dense or q.dequant(torch.float32)
    return [moe_ref(x.to(dev), w13, w2, i.to(dev), w.to(dev), intermediate_dtype=torch.bfloat16,
                    out_dtype=torch.float32) for x, i, w in samples]


def own_weights(bench):
    """An OWN_WEIGHTS backend's dequantized weights (FP32), dropped from its instances."""
    dense = bench.insts[0].dense_reference()
    for i in bench.insts:
        i.drop_reference()
    return dense


def rel_errs(outs, refs):
    return [((o.float() - r).norm() / r.norm()).item() for o, r in zip(outs, refs)]


# ---- tuning ------------------------------------------------------------------------------------

def key(v):
    return json.dumps(v, sort_keys=True, default=lambda o: vars(o))


class Search:
    """Times whole-layer tiles on the tuning steps, remembers everything, keeps failures."""

    def __init__(self, bench, M, samples, refs, replays, deadline):
        self.b, self.M, self.samples, self.refs = bench, M, samples, refs
        self.replays, self.deadline, self.seen, self.log = replays, deadline, {}, []
        self.cut = False

    def __call__(self, tile, stage):
        kk = key(tile)
        if kk in self.seen:
            return self.seen[kk]
        if time.time() > self.deadline:
            self.cut = True
            return math.inf
        row, us = {"M": self.M, "tile": json.loads(kk), "stage": stage}, math.inf
        try:
            t, outs = self.b.time(tile, self.M, self.samples, self.replays, len(self.refs))
            err = max(rel_errs(outs, self.refs))
            if not err <= MAX_REL_ERR:
                raise ValueError(f"rel err {err}")
            us = statistics.median(t)
            row.update(us=us, rel_err=err)
        except Exception as e:
            row["error"] = repr(e)[:200]
        self.log.append(row)
        self.seen[kk] = us
        return us


def tune_cute(search, bench, M):
    from moe_decode_kernels.kernels.gemm_cute import CuteCfg, default_cfg
    toks = [t for t in (1, 2, 4, 8) if (t == 1 if M == 1 else t < 2 * M)]
    cfgs = [CuteCfg(w, a, t) for w in (1, 2, 4) for a in (1, 2, 4, 6) for t in toks]
    f2 = default_cfg(M)
    f1 = min(cfgs, key=lambda c: search((c, f2), "fc1"))
    f2 = min(cfgs, key=lambda c: search((f1, c), "fc2"))


def tune_marlin(search, bench, M):
    search(None, "stock")
    blocks = [8, 16, 32, 48, 64] if M > 1 else [8, 16]
    for bm in blocks:
        search({"block_m": bm, "fc1": AUTO, "fc2": AUTO}, "block")
    # At most 4 blocks per SM: vLLM's lock table has no room for more, and Marlin would hang.
    tiles = [(tk, tn, b) for tk in (64, 128, 256) for tn in (64, 128, 256) for b in (1, 2, 3, 4)]
    top = sorted((b for b in blocks), key=lambda b: search(
        {"block_m": b, "fc1": AUTO, "fc2": AUTO}, "block"))[:2]
    for bm in top:
        base = {"block_m": bm, "fc1": AUTO, "fc2": AUTO}
        f1 = min([AUTO, *tiles], key=lambda t: search({**base, "fc1": t}, "fc1"))
        min([AUTO, *tiles], key=lambda t: search({**base, "fc1": f1, "fc2": t}, "fc2"))


def tune_humming(search, bench, M):
    """Humming ships heuristics but no tuner, so this searches its tuning-config fields."""
    from moe_decode_kernels.ref.moe_ref import SHAPES
    E, N, H, k = SHAPES["E64_N1408_H2048_k6"]
    search(None, "stock")
    stock = bench.insts[0].stock_tile(M * k)
    rows = {"fc1": 2 * N, "fc2": H}
    pairs = min(M * k, E)

    def sized(part, cfg):
        """num_sms as Humming sets it: the whole GPU with stream-K, else one wave of tiles."""
        n = rows[part] // cfg["block_shape"][1] * pairs
        sms = 108 if cfg["use_stream_k"] else min(108, -(-n // cfg["num_ctas_per_sm"]))
        return {**cfg, "num_sms": sms}

    def shapes(part):
        bms = (8, 16) if M <= 4 else (8, 16, 32)
        for bm, bn, bk, wn, wk in itertools.product(
                bms, (64, 128, 256, 512), (32, 64, 128), (32, 64), (32, 64)):
            threads = (bn // wn) * (bk // wk) if bk >= wk else 0
            if rows[part] % bn or threads not in (1, 2, 4, 8):
                continue
            yield {"block_shape": (bm, bn, bk), "warp_shape": (bm, wn, wk)}
    best = {p: dict(stock[p]) for p in ("fc1", "fc2")}
    # Both GEMMs share the routing pass when their block_m agree, so start from equal values.
    for part in ("fc1", "fc2"):
        # Humming's own SM80 W4A16 decode tile, which it enables for dense layers only.
        decode = [{"block_shape": (bm, bn, 128), "warp_shape": (bm, 64, bn // 2),
                   "use_stream_k": False, "num_stages": st, "num_ctas_per_sm": 2}
                  for bm in (8, 16) for bn, st in ((64, 6), (128, 4))]
        cands = decode + [{**g, "use_stream_k": s} for g in shapes(part) for s in (True, False)]
        scored = []
        for c in cands:
            cfg = sized(part, {**best[part], **c})
            scored.append((search({**best, part: cfg}, part + "_shape"), key(cfg), cfg))
        scored.sort(key=lambda r: r[:2])
        t0, cfg0 = search(best, "combo"), best[part]
        for t, _, cfg in scored[:3]:
            for field, vals in (("num_stages", (2, 3, 4, 5, 6)), ("num_ctas_per_sm", (1, 2, 3)),
                                ("use_stream_k", (True, False)),
                                ("evict_weights_first", (True, False))):
                if field not in cfg and field == "evict_weights_first" and \
                        field not in stock[part]:
                    continue  # not in this Humming build
                for v in vals:
                    c = sized(part, {**cfg, field: v})
                    u = search({**best, part: c}, part + "_refine")
                    if u < t:
                        t, cfg = u, c
            if t < t0:
                t0, cfg0 = t, cfg
        best[part] = cfg0


def tune_tactics(search, bench, M):
    """Every tactic the FlashInfer backend lists for this M, and its untuned default."""
    import torch
    dev, k = bench.dev, bench.k
    probe = (torch.zeros(M, bench.H, dtype=torch.bfloat16, device=dev),
             torch.arange(M * k, dtype=torch.int32, device=dev).reshape(M, k) % 64,
             torch.full((M, k), 1 / k, dtype=torch.float32, device=dev))
    search(None, "stock")
    for t in bench.insts[0].tactics(*probe):
        search(list(t), "grid")


TUNERS = {"cute": tune_cute, "marlin": tune_marlin, "humming": tune_humming,
          "fi_frost_mxint4": tune_tactics, "fi_nvfp4": tune_tactics}


def restore(backend, tile):
    """A tile as read back from JSON, in the form the backend takes."""
    if tile is None or backend != "cute":
        return tile
    from moe_decode_kernels.kernels.gemm_cute import CuteCfg
    return tuple(CuteCfg(**c) for c in tile)


def cmd_tune(args, dev):
    import torch
    k = 6
    q, mk = load_layer(args.data, args.layers[0], dev)
    data, rows, log = load_split(args.data, args.layers[0], "tune"), [], []
    bench = Bench(args.backend, mk(k, args.backend in OWN_WEIGHTS), k, dev)
    dense = own_weights(bench) if args.backend in OWN_WEIGHTS else None
    for M in args.M:
        samples = R.steps(data, M, args.samples, seed=1)
        refs = reference(q, samples[:2], dev, dense)
        s = Search(bench, M, samples, refs, args.replays, time.time() + 60 * args.minutes_per_M)
        t0 = time.time()
        TUNERS[args.backend](s, bench, M)
        ok = sorted((r for r in s.log if "us" in r), key=lambda r: r["us"])
        errors = [r["error"] for r in s.log if "error" in r]
        if not ok:
            raise RuntimeError(f"no tile worked, e.g. {errors[:2]}")
        # Time the best few again on more steps before choosing.
        more = R.steps(data, M, 4 * args.samples, seed=2)
        for r in ok[:args.top]:
            t, _ = bench.time(restore(args.backend, r["tile"]), M, more, args.replays)
            r["final_us"] = statistics.median(t)
        top = sorted(ok[:args.top], key=lambda r: r["final_us"])
        stock = next((r for r in s.log if r["stage"] == "stock"), None)
        rows.append({"M": M, "backend": args.backend, "top": top, "stock": stock,
                     "tried": len(s.log), "failed": sum("error" in r for r in s.log),
                     "hit_time_limit": s.cut, "wall_s": time.time() - t0})
        log += s.log
        print(f"M={M:<2d} {args.backend}: {len(s.log)} tiles ({rows[-1]['failed']} failed"
              f"{', TIME LIMIT' if s.cut else ''}) in {time.time() - t0:.0f} s  "
              f"best {top[0]['final_us']:.1f} us  stock {stock and stock.get('us')}  "
              f"{key(top[0]['tile'])}", flush=True)
        # Saved after every M, so a lost job keeps what it finished.
        write_json(args.out, {"kind": "tune_real", "env": environment(), "args": vars(args),
                              "weights": "real", "routing": "real", "split": "tune", "rows": rows,
                              "log": log})
    torch.cuda.empty_cache()


# ---- evaluation --------------------------------------------------------------------------------

def variants(backend, tuned, M, label):
    """(label, tile) pairs: what ships, then the tiles tuned on the tuning split."""
    out = [] if backend == "cute" else [(label, None)]
    for t in tuned:
        if t["args"]["backend"] != backend:
            continue
        row = next((r for r in t["rows"] if r["M"] == M), None)
        if row is None:
            print(f"!! {backend}: M={M} was not tuned")
            continue
        # A baseline may use any of its three best tiles; CuTe only its single best.
        for i, r in enumerate(row["top"][:1 if backend == "cute" else 3]):
            if r["tile"] is not None:
                out.append((label if backend == "cute" else f"{label}+tuned{i + 1}",
                            restore(backend, r["tile"])))
    return out


def cmd_eval(args, dev):
    import torch
    k, rows = 6, []
    tuned = [json.load(open(p)) for p in args.tuned]
    peak = json.load(open(args.copy_bw))["peak_measured_gbps"] if args.copy_bw else None
    for layer in args.layers:
        q, mk = load_layer(args.data, layer, dev)
        E, N, H = q.q13.shape[0], q.q13.shape[1] // 2, q.q13.shape[2]
        data = load_split(args.data, layer, "eval")
        steps = {M: R.steps(data, M, args.samples, seed=3) for M in args.M}
        inputs = {("real", M): s for M, s in steps.items()}
        for M, s in steps.items():  # same hidden states and weights, only the ids are random
            inputs["random", M] = [(x, r, w) for (x, _, w), r in zip(
                s, R.random_ids(M, args.samples, E, k, 3))]
        refs = {kk: reference(q, inputs[kk][:args.check], dev)
                for kk in inputs if kk[0] in args.routing}
        for backend in args.backends:
            label = backend + (args.suffix if backend == "humming" else "")
            base = {"layer": layer, "backend": label, "shape": f"E{E}_N{N}_H{H}_k{k}",
                    "weights": "real"}
            if backend in OWN_WEIGHTS:
                base.update(weight_format=OWN_WEIGHTS[backend],
                            reference="this backend's own dequantized weights")
            try:
                bench = Bench(backend, mk(k, backend in OWN_WEIGHTS), k, dev)
                brefs = refs
                if backend in OWN_WEIGHTS:
                    dense = own_weights(bench)
                    brefs = {kk: reference(q, inputs[kk][:args.check], dev, dense)
                             for kk in refs}
                    del dense
            except Exception as e:
                rows.append({**base, "status": "error", "error": repr(e),
                             "trace": traceback.format_exc()[-2000:]})
                print(f"!! L{layer} {label}: {e!r}", flush=True)
                continue
            for routing, M in itertools.product(args.routing, args.M):
                samples = inputs[routing, M]
                distinct = [int(i.unique().numel()) for _, i, _ in samples]
                for name, tile in variants(backend, tuned, M, label):
                    row = {**base, "config": name, "M": M, "routing": routing, "cache": "cold",
                           "tile": json.loads(key(tile)), "distinct": distinct}
                    try:
                        us, outs = bench.time(tile, M, samples, args.replays, args.check)
                        errs = rel_errs(outs, brefs[routing, M])
                        del outs
                        s = sorted(us)
                        row.update(
                            status="ok" if max(errs) <= MAX_REL_ERR else "failed_check",
                            us=[round(v, 3) for v in us], median_us=statistics.median(us),
                            p10_us=s[len(s) // 10], p90_us=s[9 * len(s) // 10],
                            rel_err_max=max(errs), replays=args.replays,
                            weight_copies=len(bench.insts),
                            read_GBps=statistics.median(
                                (d * weight_bytes(N, H) + M * k * (6 * H + 2 * N)) / u / 1e3
                                for d, u in zip(distinct, us)))
                        if peak:
                            row["pct_copy_bw"] = 100 * row["read_GBps"] / peak
                        print(f"L{layer:<2d} {routing:6s} M={M:<2d} {name:22s} "
                              f"{row['median_us']:7.1f} us ({row['p10_us']:.1f}-"
                              f"{row['p90_us']:.1f})  distinct {statistics.mean(distinct):5.1f}  "
                              f"rel {max(errs):.1e}  {row['status']}", flush=True)
                    except Exception as e:
                        row.update(status="error", error=repr(e),
                                   trace=traceback.format_exc()[-2000:])
                        print(f"!! L{layer} {routing} M={M} {name}: {e!r}"[:300], flush=True)
                    rows.append(row)
            del bench
            gc.collect()
            torch.cuda.empty_cache()
        write_json(args.out, {"kind": "bench_real", "env": environment(), "args": vars(args),
                              "copy_bw_gbps": peak, "split": "eval",
                              "bytes_model": "INT4 weights and scales of each distinct expert "
                              "once, plus activation reads", "rows": rows})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tune", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, default=out_root() / "real")
        p.add_argument("--M", type=int, nargs="+", default=[1, 2, 3, 4, 8, 16])
        p.add_argument("--replays", type=int, default=3)
        p.add_argument("--out", type=Path, required=True)
        if name == "tune":
            p.add_argument("--backend", required=True, choices=list(TUNERS))
            p.add_argument("--layers", type=int, nargs=1, default=[13])
            p.add_argument("--samples", type=int, default=12)
            p.add_argument("--top", type=int, default=6)
            p.add_argument("--minutes-per-M", type=float, default=12)
        else:
            p.add_argument("--backends", nargs="+", default=list(NAMES), choices=list(NAMES))
            p.add_argument("--layers", type=int, nargs="+", default=[1, 7, 13, 20, 26])
            p.add_argument("--routing", nargs="+", default=["real", "random"],
                           choices=["real", "random"])
            p.add_argument("--samples", type=int, default=64)
            p.add_argument("--check", type=int, default=8, help="steps checked against the reference")
            p.add_argument("--tuned", type=Path, nargs="*", default=[])
            p.add_argument("--suffix", default="", help="label suffix for this Humming build")
            p.add_argument("--copy-bw", default=None)
    args = ap.parse_args(argv)
    import torch
    (cmd_tune if args.cmd == "tune" else cmd_eval)(args, torch.device("cuda"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
