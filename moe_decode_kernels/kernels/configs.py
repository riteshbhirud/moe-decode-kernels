from __future__ import annotations

import functools
import json
import os
from pathlib import Path

from ..utils import arch_of
from .config_types import MAX_M, GemmCfg, MoECfg

CONFIG_DIR = Path(os.environ.get("MOE_DECODE_CONFIG_DIR", Path(__file__).parent / "configs"))
BUCKETS = tuple(2 ** i for i in range(0, 7) if 2 ** i <= MAX_M)


def m_bucket(M: int) -> int:
    for b in BUCKETS:
        if M <= b:
            return b
    raise ValueError(f"M={M} > MAX_M={MAX_M}")


def config_path(E: int, N: int, H: int, fmt: str, arch: str) -> Path:
    return CONFIG_DIR / arch / f"{fmt}_E{E}_N{N}_H{H}.json"


def default_config(E: int, N: int, H: int, M: int, fmt: str) -> MoECfg:
    bw = 16 if M <= 2 else 32
    stages = 4 if fmt == "bf16" else 3
    g = GemmCfg(block_w=bw, block_k=128, num_warps=4, num_stages=stages)
    return MoECfg(fc1=g, fc2=g, combine_block_h=256, combine_warps=4)


@functools.lru_cache(maxsize=None)
def _load(path: str):
    p = Path(path)
    if not p.exists():
        return None
    with open(p) as f:
        d = json.load(f)
    return {int(k): MoECfg.from_dict(v) for k, v in d["configs"].items()}


def get_config(E: int, N: int, H: int, M: int, fmt: str, device) -> MoECfg:
    table = _load(str(config_path(E, N, H, fmt, arch_of(device))))
    b = m_bucket(M)
    if table and b in table:
        return table[b]
    return default_config(E, N, H, M, fmt)


def write_table(E, N, H, fmt, arch, table: dict[int, MoECfg], meta: dict,
                directory: Path | None = None) -> Path:
    directory = Path(directory) if directory else CONFIG_DIR
    path = directory / arch / f"{fmt}_E{E}_N{N}_H{H}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": meta,
                   "configs": {str(k): v.to_dict() for k, v in sorted(table.items())}},
                  f, indent=1)
    _load.cache_clear()
    return path


def candidate_space(fmt: str, M: int, quick: bool = False):
    bws = (16, 32, 64) if not quick else (16, 32)
    bks = (64, 128, 256)
    if fmt == "w4a16" and not quick:
        bks = (64, 128, 256, 512)
    elif fmt == "w4a16":
        bks = (64, 128)
    warps = (4,) if quick else (2, 4, 8)
    stages = (3, 4) if quick else (2, 3, 4, 5, 6) if fmt == "w4a16" else (2, 3, 4, 5)
    for bw in bws:
        for bk in bks:
            for w in warps:
                for s in stages:
                    yield GemmCfg(bw, bk, w, s)
