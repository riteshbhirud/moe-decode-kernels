#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import environment, out_root, write_json


def check_a100_80gb(env: dict) -> str | None:
    gpu = env.get("gpu")
    if not gpu:
        return "no CUDA GPU visible"
    if "A100" not in gpu["name"] or gpu["total_mem_gb"] < 75:
        return f"expected one A100 80GB, found {gpu['name']} ({gpu['total_mem_gb']} GiB)"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Write GPU, driver, CUDA and package versions to results/env.json")
    ap.add_argument("--out", default=None, help="default: $MOE_DECODE_OUT/results/env.json")
    ap.add_argument("--require-a100-80gb", action="store_true",
                    help="exit 4 unless the visible GPU is an A100 80GB")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else out_root() / "results" / "env.json"
    if args.dry_run:
        print(json.dumps({"out": str(out), "require_a100_80gb": args.require_a100_80gb,
                          "fields": ["gpu.name", "gpu.form_factor", "gpu.driver_version",
                                     "gpu.driver_cuda_version", "torch_cuda", "versions",
                                     "git", "slurm_job_id"]}, indent=1))
        return 0
    env = environment()
    write_json(out, {"kind": "env", "env": env})
    if args.require_a100_80gb:
        err = check_a100_80gb(env)
        if err:
            print(f"error: {err}", file=sys.stderr)
            return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
