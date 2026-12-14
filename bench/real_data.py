#!/usr/bin/env python3
"""Real inputs for the MoE layers of DeepSeek-V2-Lite.

Runs WikiText-2 through the unmodified Hugging Face BF16 model and records, at every MoE layer, the
hidden states that enter the routed experts and the expert ids and weights the model's own router
produced. The tuning split uses the validation documents and the evaluation split the test
documents, so no text is shared.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from common import environment, out_root, write_json

MODEL = "deepseek-ai/DeepSeek-V2-Lite"
REVISION = "604d5664dddd88a0433dbae533b7fe9472482de0"
SPLITS = {"tune": "wiki.valid.raw", "eval": "wiki.test.raw"}
FIRST_POS = 32  # decode positions start here, so every step has some context


def documents(path: Path) -> list[str]:
    parts = re.split(r"\n(?= = [^=].*[^=] = \n)", path.read_text(encoding="utf-8"))
    return [p.strip() for p in parts if len(p) > 2000]


def token_windows(tok, path: Path, n: int, length: int):
    """n windows of `length` tokens as [n, length], round-robin over documents, and their doc ids."""
    import torch
    docs = [tok(d, add_special_tokens=False)["input_ids"] for d in documents(path)]
    rows, owner, at = [], [], 0
    while len(rows) < n:
        hit = False
        for i, d in enumerate(docs):
            w = d[at * (length - 1):(at + 1) * (length - 1)]
            if len(w) == length - 1 and len(rows) < n:
                rows.append([tok.bos_token_id] + w)
                owner.append(i)
                hit = True
        at += 1
        if not hit:
            raise ValueError("not enough text")
    return torch.tensor(rows), torch.tensor(owner)


def load_model(device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False)
    return tok, model.to(device).eval()


def moe_layers(model):
    return {i: lay.mlp for i, lay in enumerate(model.model.layers) if hasattr(lay.mlp, "experts")}


def step_index(owner, length: int, M: int, n: int, seed: int):
    """(sequences, positions), each [n, M]: n decode steps of M concurrent sequences, from M
    different documents, each at its own position."""
    import torch
    g = torch.Generator().manual_seed(seed * 1000 + M)
    by_doc = [(owner == d).nonzero().flatten() for d in owner.unique()]
    seqs = torch.empty(n, M, dtype=torch.int64)
    for i in range(n):
        for j, d in enumerate(torch.randperm(len(by_doc), generator=g)[:M].tolist()):
            c = by_doc[d]
            seqs[i, j] = c[torch.randint(len(c), (1,), generator=g)]
    return seqs, torch.randint(FIRST_POS, length, (n, M), generator=g)


def steps(data, M: int, n: int, seed: int):
    """[(x [M, H], ids [M, k], weights [M, k])] for n decode steps."""
    import torch
    s, p = step_index(data["owner"], data["ids"].shape[1], M, n, seed)
    return [(data["x"][a, b], data["ids"][a, b].to(torch.int32), data["w"][a, b].float())
            for a, b in zip(s, p)]


def random_ids(M: int, n: int, E: int, k: int, seed: int):
    """Uniform random routing: k distinct experts per token."""
    import torch
    g = torch.Generator().manual_seed(seed * 1000 + M + 77)
    return [torch.rand(M, E, generator=g).topk(k, dim=-1).indices.to(torch.int32)
            for _ in range(n)]


def chain_index(windows: int, length: int, M: int, n: int, seed: int):
    """(sequences, positions), each [n, M]: n verification steps, each M consecutive tokens of one
    sequence (one window at positions p0 .. p0 + M - 1), as a speculative-decoding verifier sees
    an accepted draft chain."""
    import torch
    g = torch.Generator().manual_seed(seed * 1000 + M + 500)
    w = torch.randint(windows, (n,), generator=g)
    p0 = torch.randint(FIRST_POS, length - M + 1, (n,), generator=g)
    return w[:, None].expand(-1, M), p0[:, None] + torch.arange(M)


def chain_steps(data, M: int, n: int, seed: int):
    """Like steps(), but each step is M consecutive tokens of one sequence."""
    import torch
    s, p = chain_index(data["ids"].shape[0], data["ids"].shape[1], M, n, seed)
    return [(data["x"][a, b], data["ids"][a, b].to(torch.int32), data["w"][a, b].float())
            for a, b in zip(s, p)]


MODES = {"independent": steps, "chain": chain_steps}


def distinct_stats(counts) -> dict:
    s = sorted(counts)
    return {"mean": sum(s) / len(s), "p10": s[len(s) // 10], "median": s[len(s) // 2],
            "p90": s[(9 * len(s)) // 10], "n": len(s)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-dir", type=Path, required=True, help="folder with wiki.*.raw")
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 7, 13, 20, 26])
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--M", type=int, nargs="+", default=[1, 2, 3, 4, 8, 16])
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    import torch
    out_dir = args.out_dir or out_root() / "real"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, model = load_model()
    layers = moe_layers(model)
    E, k = layers[min(layers)].experts.num_experts, layers[min(layers)].gate.top_k
    assert set(args.layers) <= set(layers)
    cap = {}

    def hook(i):
        def f(mod, a, kw):
            x, ids, w = (list(a) + [kw[n] for n in ("hidden_states", "top_k_index",
                                                    "top_k_weights")[len(a):]])
            cap[i].append((x.cpu() if i in args.layers else None, ids.cpu().to(torch.int16),
                           w.float().cpu()))
        return f
    for i, m in layers.items():
        m.experts.register_forward_pre_hook(hook(i), with_kwargs=True)
    stats, text = [], {}
    for split, name in SPLITS.items():
        path = args.text_dir / name
        toks, owner = token_windows(tok, path, args.windows, args.length)
        text[split] = {"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "windows": len(toks), "length": args.length,
                       "documents": int(owner.unique().numel())}
        index = {M: step_index(owner, args.length, M, args.draws, 5) for M in args.M}
        for i in layers:
            cap[i] = []
        with torch.no_grad():
            for row in toks:
                model(row[None].cuda(), use_cache=False, logits_to_keep=1)
        for i in layers:
            ids = torch.stack([c[1] for c in cap[i]])
            w = torch.stack([c[2] for c in cap[i]])
            d = {"ids": ids, "w": w, "owner": owner, "layer": i, "split": split}
            assert ids.shape == (args.windows, args.length, k)
            assert (ids.sort(-1).values.diff(dim=-1) > 0).all()
            if i in args.layers:
                x = torch.stack([c[0] for c in cap[i]])
                torch.save({**d, "x": x}, out_dir / f"L{i}_{split}.pt")
            for M in args.M:
                si, pi = index[M]
                g = torch.Generator().manual_seed(M)
                c = torch.randint(args.windows, (args.draws,), generator=g)
                p0 = torch.randint(FIRST_POS, args.length - M + 1, (args.draws,), generator=g)
                span = p0[:, None] + torch.arange(M)

                def count(a, b):
                    return [r.unique().numel() for r in ids[a, b].reshape(args.draws, -1)]
                stats.append({"split": split, "layer": i, "M": M, "pairs": M * k,
                              "real_M_sequences": distinct_stats(count(si, pi)),
                              "real_consecutive_tokens": distinct_stats(
                                  count(c[:, None].expand(-1, M), span))})
    rand = [{"M": M, "distinct": distinct_stats(
        [r.unique().numel() for r in random_ids(M, args.draws, E, k, 5)])} for M in args.M]
    for i in args.layers:
        ex = layers[i].experts
        torch.save({"w13": ex.gate_up_proj.detach().cpu(), "w2": ex.down_proj.detach().cpu(),
                    "layer": i, "model": MODEL, "revision": REVISION}, out_dir / f"L{i}_weights.pt")
    write_json(out_dir / "routing_stats.json", {
        "kind": "routing_stats", "env": environment(), "args": vars(args), "model": MODEL,
        "revision": REVISION, "text": text, "E": E, "k": k, "rows": stats, "random": rand})
    for M in args.M:
        r = [s["real_M_sequences"]["mean"] for s in stats if s["M"] == M and s["split"] == "eval"]
        u = next(q["distinct"]["mean"] for q in rand if q["M"] == M)
        print(f"M={M:<2d} distinct experts: real {sum(r) / len(r):.2f} "
              f"({min(r):.2f}-{max(r):.2f} over {len(r)} layers)  random {u:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
