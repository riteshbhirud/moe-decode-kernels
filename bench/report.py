#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
from pathlib import Path

from common import DATASHEET_GBPS, out_root

DATASHEET_BF16_TFLOPS = {
    "NVIDIA A100-SXM4-40GB": 312.0,
    "NVIDIA A100-SXM4-80GB": 312.0,
    "NVIDIA A100-PCIE-40GB": 312.0,
    "NVIDIA A100 80GB PCIe": 312.0,
    "NVIDIA H100 80GB HBM3": 989.0,
    "NVIDIA H100 PCIe": 756.0,
}
SHAPE_RE = re.compile(r"E(\d+)_N(\d+)_H(\d+)_k(\d+)")
COLUMNS = ("shape", "fmt", "backend", "weights", "config", "cache", "M", "median_us", "p10_us", "p90_us",
           "read_MB", "expert_reads", "read_GBps", "pct_copy_bw", "flags", "status", "reason")
FLAGS = {
    "r": "fewer than {min_replays} replays",
    "e": "the backend may read an expert more than once, so read_MB is a lower bound "
         "(expert_reads: reads issued / distinct experts)",
    "c": "warm run whose weights fit in L2, so reads need not reach DRAM",
    "o": "above 100% of the measured copy_bw ceiling",
}
DEFAULT_MIN_REPLAYS = 100
A100_L2_BYTES = 40 * 2**20
# Fixed colour per backend (never by rank), so panels and reruns stay comparable.
BACKEND_COLORS = {
    "triton_decode_w4a16": "#257de0", "triton_decode_w4a16_fold": "#f47230",
    "vllm_marlin_w4a16": "#00b894", "triton_decode_bf16": "#f2a600",
    "triton_decode_bf16_fold": "#ee7fac", "vllm_triton_bf16": "#008a17",
    "flashinfer_frost_bf16": "#6a4ce2", "flashinfer_cudnn_bf16": "#ec4647",
}


def load(paths):
    runs = []
    for p in paths:
        d = json.load(open(p))
        if d.get("kind") != "bench_moe":
            raise SystemExit(f"{p}: not a bench_moe result (kind={d.get('kind')!r})")
        d["_path"] = str(p)
        runs.append(d)
    return runs


def flops(row) -> float | None:
    m = SHAPE_RE.fullmatch(row.get("shape", ""))
    if not m or row.get("M") is None:
        return None
    E, N, H, k = map(int, m.groups())
    return 2.0 * row["M"] * k * 3 * N * H


def bytes_read(shape: str, fmt: str, M: int, distinct: int) -> dict | None:
    """Bytes one call must read: each distinct expert's weights and scales once, plus activations.

    Activations are, per (token, expert) pair, the BF16 input row, the BF16 intermediate row and
    the FP32 expert output row. Writes are not counted (the `bytes` field of bench_moe adds them).
    """
    m = SHAPE_RE.fullmatch(shape)
    if not m:
        return None
    _, N, H, k = map(int, m.groups())
    n_weights = 3 * N * H
    weights = distinct * n_weights * (2.0 if fmt == "bf16" else 0.5)
    scales = 0.0 if fmt == "bf16" else distinct * n_weights / 128 * 2
    activations = M * k * (2 * H + 2 * N + 4 * H)
    return {"weights": weights, "scales": scales, "activations": float(activations),
            "total": weights + scales + activations}


def routed_ids(run, row, cache: dict):
    """Expert ids of a row, regenerated from its seed; None unless they match the recorded count."""
    args, m = run.get("args") or {}, SHAPE_RE.fullmatch(row.get("shape", ""))
    key = (row.get("shape"), row["M"], row.get("weights"))
    if key not in cache:
        cache[key] = None
        try:
            import bench_moe
            import torch
            E, _, H, k = map(int, m.groups())
            router = None
            if str(row.get("weights", "")).startswith("real:"):
                router = torch.load(row["weights"][5:], map_location="cpu", mmap=True)["router"]
            cache[key] = bench_moe.make_inputs(
                row["M"], E, H, k, router, args["routing"], args["seed"])[1].flatten().tolist()
        except Exception as e:
            print(f"cannot regenerate routing for {key}: {e!r}")
    ids = cache[key]
    return ids if ids is not None and len(set(ids)) == row.get("distinct_experts") else None


def expert_read_range(backend: str, E: int, k: int, M: int, distinct: int, ids) -> tuple[int, int]:
    """(min, max) expert weight reads one call issues, from each backend's dispatch code.

    - triton_decode_*: one work slot per distinct expert. cuDNN: rows sorted into one group each.
    - vllm_marlin (experts/marlin_moe.py): one read per block of an expert's tokens, with the
      smallest block in 8..64 that keeps M*k/E/block below 0.9.
    - vllm_triton (fused_moe.py): one read per (token, expert) pair while M*k*4 <= E, else per
      block of 16 (the default config for M <= 32; a tuned vLLM config could differ).
    - frost on SM80: one read per pair. The patched build may also group up to 4 routes.
    Versions read: vllm 0.35.0, flashinfer-python 0.7.6.post1.
    """
    pairs = M * k

    def blocks(size):
        if ids is None:
            return (distinct, distinct if M <= size else pairs)
        n = sum(-(-ids.count(e) // size) for e in set(ids))
        return (n, n)

    if backend.startswith(("triton_decode_", "flashinfer_cudnn")):
        return (distinct, distinct)
    if backend.startswith("vllm_marlin"):
        return blocks(next((b for b in (8, 16, 32, 48) if pairs / E / b < 0.9), 64))
    if backend.startswith("vllm_triton") and pairs * 4 > E and M <= 32:
        return blocks(16)
    if backend.startswith("vllm_triton") and pairs * 4 <= E:
        return (pairs, pairs)
    if backend == "flashinfer_frost_bf16":
        return (pairs, pairs)
    return (distinct, pairs)


def add_bandwidth(row, r, run, min_replays, ids_cache):
    row.update(read_MB=None, expert_reads=None, read_GBps=None, pct_copy_bw=None, flags=None,
               bytes_read=None)
    if r.get("status") != "ok" or not r.get("median_us") or not r.get("distinct_experts"):
        return
    M, distinct = r["M"], r["distinct_experts"]
    b = bytes_read(r["shape"], r["fmt"], M, distinct)
    if b is None:
        return
    E, _, _, k = map(int, SHAPE_RE.fullmatch(r["shape"]).groups())
    lo, hi = expert_read_range(r["backend"], E, k, M, distinct, routed_ids(run, r, ids_cache))
    row["bytes_read"] = b
    row["read_MB"] = b["total"] / 1e6
    row["expert_reads"] = f"{lo if lo == hi else f'{lo}-{hi}'}/{distinct}"
    row["read_GBps"] = b["total"] / (r["median_us"] * 1e-6) / 1e9
    peak = (run.get("copy_bw") or {}).get("peak_measured_gbps")
    if peak:
        row["pct_copy_bw"] = 100 * row["read_GBps"] / peak
    l2 = ((run.get("env") or {}).get("gpu") or {}).get("l2_bytes") or A100_L2_BYTES
    row["flags"] = "".join((
        "r" if r.get("n", 0) < min_replays else "",
        "e" if hi > distinct else "",
        "c" if r.get("cache") == "warm" and b["weights"] + b["scales"] <= l2 else "",
        "o" if (row["pct_copy_bw"] or 0) > 100 else ""))


def config_label(backend, run) -> str | None:
    if not str(backend).startswith("triton_decode_"):
        return None
    d = (run.get("env") or {}).get("config_dir")
    return None if d is None else "default" if d == "<package default>" else "tuned"


def summarize(runs, min_replays: int = DEFAULT_MIN_REPLAYS):
    table, ids_cache = [], {}
    for run in runs:
        for r in run["rows"]:
            row = {c: r.get(c) for c in COLUMNS}
            row["config"] = config_label(r.get("backend"), run)
            row["weights"] = str(r.get("weights") or "").split(":")[0] or None
            if row["reason"] is None:
                row["reason"] = r.get("error")
            if row["reason"] is None and r.get("status") == "failed_check":
                row["reason"] = f"check_rel_err={r.get('check_rel_err')}"
            add_bandwidth(row, r, run, min_replays, ids_cache)
            f = flops(r)
            if row["bytes_read"]:
                row["arith_intensity"] = f / row["bytes_read"]["total"]
                row["tflops"] = f / (r["median_us"] * 1e-6) / 1e12
            else:
                row["arith_intensity"] = row["tflops"] = None
            row["source"] = run["_path"]
            table.append(row)
    table.sort(key=lambda r: (str(r["shape"]), str(r["fmt"]), str(r["backend"]),
                              str(r["weights"]), str(r["config"]), str(r["cache"]), r["M"] or 0))
    return table


def fmt_cell(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def to_markdown(table, runs, min_replays: int = DEFAULT_MIN_REPLAYS) -> str:
    gpu = {(r.get("env") or {}).get("gpu", {}).get("name") for r in runs} - {None}
    peaks = {r["copy_bw"].get("peak_measured_gbps") for r in runs if r.get("copy_bw")} - {None}
    lines = ["# Benchmark summary (generated by bench/report.py from result JSON)", "",
             f"- GPU: {', '.join(sorted(gpu)) or 'n/a (dry run)'}",
             f"- Ceiling: highest bandwidth measured by copy_bw, GB/s: "
             f"{', '.join(f'{p:.0f}' for p in sorted(peaks)) or 'n/a'}",
             f"- Inputs: {', '.join(r['_path'] for r in runs)}",
             "- read_MB: computed, not measured. Weights and scales of each distinct routed expert "
             "once, plus activation reads. read_GBps = read_MB / median time; pct_copy_bw is its "
             "share of the ceiling.",
             "- A flagged bandwidth number is unreliable:",
             *(f"  - `{k}`: {v.format(min_replays=min_replays)}" for k, v in FLAGS.items()), "",
             "| " + " | ".join(COLUMNS) + " |",
             "|" + "---|" * len(COLUMNS)]
    for row in table:
        lines.append("| " + " | ".join(fmt_cell(row[c]) for c in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def plot(table, runs, path: Path):
    """Top row: roofline. Below: percent of the copy_bw ceiling against M, one row per format.

    Cold-cache rows only when there are any. Hollow markers are flagged as unreliable.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    gpus = sorted({(r.get("env") or {}).get("gpu", {}).get("name") for r in runs} - {None})
    gpu = gpus[0] if gpus else "NVIDIA A100-SXM4-80GB"
    peak_meas = next((r["copy_bw"].get("peak_measured_gbps") for r in runs
                      if r.get("copy_bw") and r["copy_bw"].get("peak_measured_gbps")), None)
    shapes = sorted({r["shape"] for r in table}) or ["(no rows)"]
    pts = [r for r in table if r["tflops"]]
    cold = [r for r in pts if r["cache"] == "cold"]
    pts, cache = (cold, "cold cache") if cold else (pts, "warm cache")
    # The same baseline can be in several inputs: the last input wins.
    pts = list({(r["shape"], r["backend"], r["weights"], r["config"], r["M"]): r
                for r in sorted(pts, key=lambda r: [x["_path"] for x in runs].index(r["source"]))
                }.values())
    fmts = sorted({r["fmt"] for r in pts}, reverse=True)
    nrow = 1 + len(fmts)
    fig, axes = plt.subplots(nrow, len(shapes), figsize=(6.5 * len(shapes), 4.2 * nrow + 1.4),
                             squeeze=False)
    tf = DATASHEET_BF16_TFLOPS.get(gpu, 312.0)
    handles = {}

    def draw(ax, rows, x, y):
        def series(r):
            return (r["backend"], r["config"] or "", "real" if r["weights"] == "real" else "")

        for key in sorted({series(r) for r in rows}):
            sel = sorted((r for r in rows if series(r) == key), key=lambda r: r["M"])
            color = BACKEND_COLORS.get(key[0].split("[")[0], muted)
            line, = ax.plot([x(r) for r in sel], [y(r) for r in sel], color=color, lw=2,
                            ls="--" if key[1] == "default" or "[" in key[0] else "-",
                            label=" ".join(filter(None, key)))
            handles.setdefault(line.get_label(), line)
            for r in sel:
                ax.plot(x(r), y(r), "o", ms=8, mew=1.6, mec=color,
                        mfc="white" if r["flags"] else color)

    for c, shape in enumerate(shapes):
        here = [r for r in pts if r["shape"] == shape]
        ax = axes[0][c]
        ai = [r["arith_intensity"] for r in here] or [1.0, 10.0]
        lo, hi = min(ai) / 2, max(ai) * 2
        xs = [lo * (hi / lo) ** (i / 100) for i in range(101)]
        roofs = [("datasheet HBM", DATASHEET_GBPS.get(gpu, 2039.0), ":")]
        if peak_meas:
            roofs.append(("measured copy_bw", peak_meas, "-"))
        for label, bw, ls in roofs:
            line, = ax.plot(xs, [min(bw * a / 1e3, tf) for a in xs], ls, color=muted, lw=1.5,
                            label=f"{label} {bw:.0f} GB/s")
            handles.setdefault(line.get_label(), line)
        draw(ax, here, lambda r: r["arith_intensity"], lambda r: r["tflops"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("arithmetic intensity (FLOP per byte read)")
        ax.set_ylabel("attained TFLOP/s")
        ax.set_title(f"{shape}: roofline" + ("" if gpus else " (assumed GPU; no measured run)"),
                     loc="left", fontsize=10, color=ink)
        for i, fmt in enumerate(fmts, 1):
            ax = axes[i][c]
            rows = [r for r in here if r["fmt"] == fmt and r["pct_copy_bw"] is not None]
            draw(ax, rows, lambda r: r["M"], lambda r: r["pct_copy_bw"])
            ax.axhline(100, color=muted, lw=1.5)
            ax.set_xscale("log", base=2)
            ms = sorted({r["M"] for r in rows})
            ax.set_xticks(ms, [str(m) for m in ms])
            ax.minorticks_off()
            ax.set_ylim(0, max([110] + [r["pct_copy_bw"] * 1.08 for r in rows]))
            ax.set_xlabel("M (tokens per step)")
            ax.set_ylabel("read GB/s, % of copy_bw")
            ax.set_title(f"{shape}: {fmt} read bandwidth", loc="left", fontsize=10, color=ink)
        if not here:
            axes[0][c].text(0.5, 0.5, "no measured rows", transform=axes[0][c].transAxes,
                            ha="center", color=muted)
    for ax in axes.flat:
        ax.grid(True, color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=8)
        ax.xaxis.label.set_color(muted)
        ax.yaxis.label.set_color(muted)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f"{gpu}, {cache}. Hollow markers: bandwidth unreliable (see table flags)",
                 fontsize=11, color=ink, x=0.01, ha="left")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=8,
               frameon=False, labelcolor=muted)
    fig.tight_layout(rect=(0, (0.4 + 0.18 * -(-len(handles) // 3)) / fig.get_figheight(), 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Turn bench_moe result JSON into a roofline plot and a summary table")
    ap.add_argument("results", nargs="*")
    ap.add_argument("--out-dir", default=None, help="default: $MOE_DECODE_OUT/results/report")
    ap.add_argument("--min-replays", type=int, default=DEFAULT_MIN_REPLAYS,
                    help="flag bandwidth from fewer replays than this")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else out_root() / "results" / "report"
    stamp = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    outs = {s: out_dir / f"{stamp}_{s}" for s in ("roofline.png", "summary.md", "summary.json")}
    if args.dry_run or not args.results:
        print(json.dumps({"inputs": args.results, "outputs": {k: str(v) for k, v in outs.items()}},
                         indent=1))
        return 0
    runs = load(args.results)
    table = summarize(runs, args.min_replays)
    out_dir.mkdir(parents=True, exist_ok=True)
    outs["summary.md"].write_text(to_markdown(table, runs, args.min_replays))
    with open(outs["summary.json"], "w") as f:
        json.dump({"kind": "report", "inputs": args.results, "rows": table}, f, indent=1)
    plot(table, runs, outs["roofline.png"])
    for v in outs.values():
        print(f"wrote {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
