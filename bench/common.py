from __future__ import annotations

import datetime as _dt
import importlib.metadata as md
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DATASHEET_GBPS = {
    "NVIDIA A100-SXM4-40GB": 1555.0,
    "NVIDIA A100-SXM4-80GB": 2039.0,
    "NVIDIA A100-PCIE-40GB": 1555.0,
    "NVIDIA A100 80GB PCIe": 1935.0,
    "NVIDIA H100 80GB HBM3": 3350.0,
    "NVIDIA H100 PCIe": 2000.0,
}


def out_root() -> Path:
    user = os.environ.get("USER", "user")
    return Path(os.environ.get("MOE_DECODE_OUT", f"/scratch4/{user}/moe-decode-kernels"))


def result_path(kind: str, tag: str = "") -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    host = socket.gethostname().split(".")[0]
    name = f"{stamp}_{host}{'_' + tag if tag else ''}.json"
    return out_root() / "results" / kind / name


def _git(path: Path) -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", "-C", str(path), *a],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    return {"path": str(path), "head": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain")) if run("rev-parse", "HEAD") else None}


def _ver(pkg: str):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def environment(include_gpu: bool = True) -> dict:
    env = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "argv": sys.argv,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": {p: _ver(p) for p in (
            "torch", "triton", "vllm", "humming-kernels", "flashinfer-python", "nvidia-cutlass-dsl",
            "nvidia-cudnn-cu12", "nvidia-cudnn-cu13", "numpy")},
        "git": {"repo": _git(REPO)},
        "config_dir": os.environ.get("MOE_DECODE_CONFIG_DIR", "<package default>"),
    }
    for var in ("MOE_DECODE_VLLM_SRC", "MOE_DECODE_FLASHINFER_SRC"):
        if os.environ.get(var):
            env["git"][var] = _git(Path(os.environ[var]))
    if include_gpu:
        import torch
        env["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env["gpu"] = {"name": p.name, "cc": f"{p.major}.{p.minor}",
                          "sm_count": p.multi_processor_count,
                          "total_mem_gb": round(p.total_memory / 2**30, 2),
                          "l2_bytes": getattr(p, "L2_cache_size", None)}
            up = p.name.upper()
            env["gpu"]["form_factor"] = ("SXM" if "SXM" in up else
                                         "PCIe" if "PCIE" in up else "unknown")
            try:
                env["gpu"]["driver_version"] = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader",
                     "-i", str(torch.cuda.current_device())], text=True).strip()
                head = subprocess.check_output(["nvidia-smi"], text=True)
                if "CUDA Version:" in head:
                    env["gpu"]["driver_cuda_version"] = (
                        head.split("CUDA Version:")[1].split()[0])
            except Exception:
                pass
            try:
                env["gpu"]["nvidia_smi"] = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,"
                     "clocks.max.mem,power.limit,persistence_mode", "--format=csv,noheader",
                     "-i", str(torch.cuda.current_device())], text=True).strip()
            except Exception:
                pass
    return env


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=str)
    print(f"wrote {path}")
    return path


def stats(samples_us: list[float]) -> dict:
    s = sorted(samples_us)
    q = lambda p: s[min(len(s) - 1, max(0, round(p * (len(s) - 1))))]  # noqa: E731
    return {"median_us": statistics.median(s), "p10_us": q(0.10), "p90_us": q(0.90),
            "mean_us": statistics.fmean(s), "min_us": s[0], "n": len(s)}


def l2_bytes() -> int:
    import torch
    p = torch.cuda.get_device_properties(0)
    return int(getattr(p, "L2_cache_size", 0) or 40 * 2**20)


def copies_for_cold(touched_bytes_per_call: float, copy_bytes: float,
                    budget_bytes: float, min_copies: int = 2, max_copies: int = 64) -> int:
    need = math.ceil(4 * l2_bytes() / max(touched_bytes_per_call, 1.0)) + 1
    fit = int(budget_bytes // max(copy_bytes, 1.0))
    r = max(min_copies, min(need, max_copies))
    if fit < r:
        raise RuntimeError(f"cold mode needs {r} weight copies, memory budget fits {fit}")
    return r


def time_graph(calls, replays: int = 200, warmup_replays: int = 10,
               flush_l2: bool = True) -> dict:
    import torch
    flush = (torch.empty(2 * l2_bytes(), dtype=torch.uint8, device="cuda")
             if flush_l2 else None)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls:
            c()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    for _ in range(warmup_replays):
        g.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
    for i in range(replays):
        if flush is not None:
            flush.zero_()
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize()
    per_call = [starts[i].elapsed_time(ends[i]) * 1e3 / len(calls) for i in range(replays)]
    out = stats(per_call)
    out["calls_per_replay"] = len(calls)
    out["l2_flush_between_replays"] = flush is not None
    del g, flush
    return out


class GraphTimer:
    """One CUDA graph per backend and M, replayed over many routings.

    calls: one closure per weight copy. Each must read its inputs from `bufs`, which run()
    overwrites before every replay, so the graph sees routing it was not captured with. L2 is
    flushed after the inputs are written and before the timed replay.
    """

    def __init__(self, calls, bufs):
        import torch
        self.calls, self.bufs = calls, bufs
        self.flush = torch.empty(2 * l2_bytes(), dtype=torch.uint8, device="cuda")
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for c in calls:
                c()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            outs = [c() for c in calls]
        self.out = outs[-1]

    def run(self, samples, replays: int, keep_outputs: int = 0):
        """Per-call time in us, [sample][replay], and the first keep_outputs samples' outputs."""
        import torch
        ev, outs = [], []
        for _ in range(5):
            self.graph.replay()
        for i, sample in enumerate(samples):
            for b, v in zip(self.bufs, sample):
                b.copy_(v)
            row = []
            for _ in range(replays):
                self.flush.zero_()
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                self.graph.replay()
                b.record()
                row.append((a, b))
            ev.append(row)
            if i < keep_outputs:
                outs.append(self.out.clone())
        torch.cuda.synchronize()
        n = len(self.calls)
        return [[a.elapsed_time(b) * 1e3 / n for a, b in row] for row in ev], outs


def latest_copy_bw(gpu_name: str) -> dict | None:
    d = out_root() / "results" / "copy_bw"
    if not d.exists():
        return None
    for p in sorted(d.glob("*.json"), reverse=True):
        r = json.load(open(p))
        if r.get("env", {}).get("gpu", {}).get("name") == gpu_name:
            r["_path"] = str(p)
            return r
    return None
