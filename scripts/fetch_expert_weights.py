#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def default_out_dir() -> Path:
    user = os.environ.get("USER", "user")
    return Path(os.environ.get("MOE_DECODE_OUT", f"/scratch4/{user}/moe-decode-kernels")) / "weights"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V2-Lite")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve the plan (index + config only) and exit")
    args = ap.parse_args(argv)

    from huggingface_hub import hf_hub_download

    def fetch(name):
        return hf_hub_download(args.model, name, revision=args.revision)

    cfg = json.load(open(fetch("config.json")))
    E = cfg.get("n_routed_experts") or cfg.get("num_experts")
    N = cfg["moe_intermediate_size"]
    H = cfg["hidden_size"]
    k = cfg["num_experts_per_tok"]
    norm = bool(cfg.get("norm_topk_prob", False))
    prefix = f"model.layers.{args.layer}.mlp."
    wmap = json.load(open(fetch("model.safetensors.index.json")))["weight_map"]
    names = {f"{prefix}gate.weight"}
    for e in range(E):
        for p in ("gate_proj", "up_proj", "down_proj"):
            names.add(f"{prefix}experts.{e}.{p}.weight")
    missing = [n for n in names if n not in wmap]
    if missing:
        raise SystemExit(f"layer {args.layer} lacks {len(missing)} tensors, e.g. {missing[0]}")
    shards = sorted({wmap[n] for n in names})
    out = args.out or default_out_dir() / (
        f"{args.model.replace('/', '__')}_L{args.layer}.pt")
    plan = dict(model=args.model, revision=args.revision, layer=args.layer, E=E, N=N, H=H,
                top_k=k, norm_topk_prob=norm, scoring=cfg.get("scoring_func", "softmax"),
                shards=shards, out=str(out))
    print(json.dumps(plan, indent=1))
    if args.dry_run:
        return 0

    import torch
    from safetensors import safe_open

    t = {}
    for sh in shards:
        with safe_open(fetch(sh), framework="pt") as f:
            for n in names:
                if wmap[n] == sh:
                    t[n] = f.get_tensor(n)
    gate = torch.stack([t[f"{prefix}experts.{e}.gate_proj.weight"] for e in range(E)])
    up = torch.stack([t[f"{prefix}experts.{e}.up_proj.weight"] for e in range(E)])
    w2 = torch.stack([t[f"{prefix}experts.{e}.down_proj.weight"] for e in range(E)])
    w13 = torch.cat([gate, up], dim=1).contiguous()
    assert w13.shape == (E, 2 * N, H) and w2.shape == (E, H, N)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"w13": w13, "w2": w2.contiguous(), "router": t[f"{prefix}gate.weight"],
                "meta": plan}, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
