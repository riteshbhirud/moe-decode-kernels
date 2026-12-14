#!/usr/bin/env python3
"""Regenerate every results table from the raw JSON in bench/results. Nothing is typed by hand.

  python bench/make_tables.py            write bench/results/TABLES.md and the README blocks
  python bench/make_tables.py --check    fail if either differs from what the JSON gives

README.md copies sections of TABLES.md between marker lines:

  <!-- tables: Heading text in TABLES.md -->
  ...generated, do not edit...
  <!-- /tables -->

A block holds the body of that section, up to the next heading of any level.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
README = ROOT.parent.parent / "README.md"
MS = (1, 2, 3, 4, 8, 16)
# group label -> the bench_real labels it covers: what ships, and the best tile found by tuning
GROUPS = [("CuTe", "cute", "tuned"), ("Triton", "triton", "stock"),
          ("Marlin", "marlin", "stock"), ("Marlin, best", "marlin", "best"),
          ("Humming 0.1.20", "humming", "stock"), ("Humming 0.1.20, best", "humming", "best"),
          ("Humming main", "humming_main", "stock"), ("Humming main, best", "humming_main", "best")]


def load(path):
    return json.loads(Path(path).read_text())


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def source(*files):
    """GPU, commit, job and file of each input."""
    out = []
    for f in files:
        e = load(f)["env"]
        g = e["git"]["repo"]
        hum = e["versions"].get("humming-kernels")
        out.append(f"`{Path(f).relative_to(ROOT)}` (job {e['slurm_job_id']}, commit "
                   f"{g['head'][:7]}{' plus uncommitted changes' if g['dirty'] else ''}, "
                   f"{e['gpu']['name']}{f', humming-kernels {hum}' if hum else ''})")
    return "Source: " + "; ".join(out) + "."


def software(f):
    """Versions recorded in a result file's env."""
    e = load(f)["env"]
    v = e["versions"]
    names = (("torch", "PyTorch"), ("triton", "Triton"), ("vllm", "vLLM"),
             ("nvidia-cutlass-dsl", "CUTLASS DSL"), ("flashinfer-python", "FlashInfer"))
    return ("Software: " + ", ".join(f"{n} {v[k]}" for k, n in names if v.get(k))
            + f", CUDA {e['torch_cuda']}, driver {e['gpu']['driver_version']}.")


def real_rows(files, routing, mode="independent"):
    """{(label, config, M): {layer: [us per step]}}"""
    out = {}
    for f in files:
        for r in load(f)["rows"]:
            if (r.get("status") == "ok" and r["routing"] == routing
                    and r.get("mode", "independent") == mode):
                out.setdefault((r["backend"], r["config"], r["M"]), {})[r["layer"]] = r["us"]
    return out


def pooled(by_layer):
    return statistics.median(v for us in by_layer.values() for v in us)


def pick(rows, label, kind, M):
    """(config, {layer: us}) for one column. "best" is the fastest of stock and the tuned tiles on
    the evaluation steps themselves, which favours the baseline."""
    cands = {c: v for (b, c, m), v in rows.items() if b == label and m == M}
    if kind != "best":
        cands = {c: v for c, v in cands.items() if c == label}
    n = max((len(v) for v in cands.values()), default=0)
    cands = {c: v for c, v in cands.items() if len(v) == n}
    return min(cands.items(), key=lambda kv: pooled(kv[1])) if cands else None


def paired(cute, other):
    """Median over steps of cute time / other time, matched step by step."""
    return statistics.median(a / b for lay in cute for a, b in zip(cute[lay], other[lay]))


def real_tables(d, out):
    files = [p for p in (d / "real_eval.json", d / "real_eval_humming_main.json") if p.exists()]
    if not files:
        return
    layers = sorted({r["layer"] for f in files for r in load(f)["rows"]})
    steps = max(len(r["us"]) for f in files for r in load(f)["rows"] if "us" in r)
    for routing, title in (("real", "Primary result: real weights, real hidden states, real routing"),
                           ("random", "Control: real weights and hidden states, random routing")):
        rows = real_rows(files, routing)
        if not rows:
            continue
        body, wins, losses = [], [], []
        for M in MS:
            sel = [(g, pick(rows, label, kind, M)) for g, label, kind in GROUPS]
            got = dict(sel)
            if not got["CuTe"]:
                continue
            cute = got["CuTe"][1]
            base = {g: p for g, p in sel if p and g not in ("CuTe", "Triton")}
            best = min(base, key=lambda g: pooled(base[g][1]))
            ratio = paired(cute, base[best][1])
            body.append([M, *[f"{pooled(p[1]):.1f}" if p else "-" for _, p in sel], best,
                         f"{100 * (ratio - 1):+.1f}%"])
            for g, p in base.items():
                for lay in layers:
                    r = paired({lay: cute[lay]}, {lay: p[1][lay]})
                    (losses if r >= 1 else wins).append((M, lay, g, r, statistics.median(cute[lay]),
                                                         statistics.median(p[1][lay])))
        out += [f"## {title}", "",
                f"DeepSeek-V2-Lite routed experts, shape E64 N1408 H2048 k6, W4A16, cold L2. Median "
                f"microseconds over {len(layers)} layers ({', '.join(map(str, layers))}) x {steps} "
                f"decode steps of held-out text. Weights: real. Routing: {routing}. "
                "\"Best\" is the fastest of the stock tile and three tuned tiles, chosen on these "
                "same steps, which favours the baseline. The last column compares step by step; "
                "negative means CuTe is faster.", "",
                table(["M", *[g for g, _, _ in GROUPS], "Fastest baseline", "CuTe vs fastest"], body),
                "", source(*files), "", software(files[0]), "",
                f"### Where a baseline matches or beats CuTe ({routing} routing)", ""]
        out += ([table(["M", "Layer", "Baseline", "CuTe us", "Baseline us", "CuTe vs baseline"],
                       [[m, lay, g, f"{c:.1f}", f"{b:.1f}", f"{100 * (r - 1):+.1f}%"]
                        for m, lay, g, r, c, b in sorted(losses)])] if losses else
                [f"None, in {len(wins)} comparisons (M x layer x baseline)."]) + [""]
        if routing == "real":
            body = []
            for lay in layers:
                for M in MS:
                    cells = []
                    for g, label, kind in GROUPS:
                        p = pick(rows, label, kind, M)
                        cells.append(f"{statistics.median(p[1][lay]):.1f}" if p else "-")
                    body.append([lay, M, *cells])
            out += ["### Per layer, median us, real routing", "",
                    table(["Layer", "M", *[g for g, _, _ in GROUPS]], body), "", source(*files), ""]
    bad = [r for f in files for r in load(f)["rows"] if r.get("status") != "ok"]
    out += [f"Rows that failed or were rejected: {len(bad)}."] + [
        f"- layer {r['layer']} {r['routing']} M={r['M']} {r['config']}: {r['status']} "
        f"{str(r.get('error', r.get('rel_err_max')))[:160]}" for r in bad if "M" in r] + [""]


VGROUPS = [("CuTe", "cute", "tuned"), ("Triton", "triton", "stock"),
           ("Marlin, best", "marlin", "best"), ("Humming 0.1.20, best", "humming", "best"),
           ("Humming main, best", "humming_main", "best"),
           ("Frost MXINT4, best", "fi_frost_mxint4", "best"),
           ("FlashInfer NVFP4, best", "fi_nvfp4", "best")]
EXPERT_EXTRA = {"fi_nvfp4": 8}  # FP32 global scales of FC1 and FC2, bytes per expert
MODE_TITLE = {"chain": "Verification shapes: M consecutive tokens of one sequence",
              "independent": "Control: M independent tokens from M documents"}


def verify_tables(d, out):
    """Speculative-decoding verification shapes (bench_real.py --modes chain independent)."""
    files = sorted(d.glob("verify_eval*.json"))
    if not files:
        return
    js = [load(f) for f in files]
    allrows = [r for j in js for r in j["rows"]]
    inputs = next(j["inputs"] for j in js if j.get("inputs"))
    peak = js[0]["copy_bw_gbps"]
    for shape in sorted({r["shape"] for r in allrows if "shape" in r}):
        E, N, H, k = (int(v[1:]) for v in shape.split("_"))
        out += [f"## Verification shapes, {shape}", "",
                "Real weights, hidden states and router; held-out text. **chain**: each step is M "
                "consecutive tokens of one sequence, as a speculative-decoding verifier sees an "
                "accepted draft. **independent** (control): one token from each of M documents, as "
                "batched decode sees them. Same layers, steps and timing method (cold L2, CUDA graph "
                "replays) for every backend. Tiles of every backend were tuned on chain inputs of "
                "the tuning split (other text). \"Best\" is the fastest of the stock tile and three "
                "tuned tiles, chosen on these same steps, which favours the baseline; Triton runs its "
                "stock configuration. n/a: the backend does not take this many tokens.", ""]
        for mode in ("chain", "independent"):
            rows, bad = {}, set()
            for r in allrows:
                if r.get("shape") != shape or r.get("mode") != mode or r.get("routing") != "real":
                    continue
                if r.get("status") == "ok":
                    rows.setdefault((r["backend"], r["config"], r["M"]), {})[r["layer"]] = r
                elif r.get("status") == "unsupported":
                    bad.add((r["backend"], r["M"]))
            if not rows:
                continue
            us = {kk: {lay: r["us"] for lay, r in v.items()} for kk, v in rows.items()}
            layers = sorted({lay for v in rows.values() for lay in v})
            Ms = sorted({kk[2] for kk in rows})
            t_body, b_body = [], []
            for M in Ms:
                sel = [(g, lab, pick(us, lab, kind, M)) for g, lab, kind in VGROUPS]
                tcells, bcells = [], []
                for g, lab, p in sel:
                    if not p:
                        tcells.append("n/a" if (lab, M) in bad else "-")
                        bcells.append(tcells[-1])
                        continue
                    tcells.append(f"{pooled(p[1]):.1f}")
                    rr = rows[lab, p[0], M]
                    wb = 3 * N * H * rr[layers[0]]["bytes_per_weight"] + EXPERT_EXTRA.get(lab, 0)
                    gbps = statistics.median(d_ * wb / u / 1e3 for r in rr.values()
                                             for d_, u in zip(r["distinct"], r["us"]))
                    bcells.append(f"{gbps:.0f} ({100 * gbps / peak:.0f}%)")
                got = {g: p for g, _, p in sel if p}
                base = {g: p for g, p in got.items() if g not in ("CuTe", "Triton")}
                fast, rel = "-", "-"
                if "CuTe" in got and base:
                    fast = min(base, key=lambda g: pooled(base[g][1]))
                    rel = f"{100 * (paired(got['CuTe'][1], base[fast][1]) - 1):+.1f}%"
                t_body.append([M, *tcells, fast, rel])
                b_body.append([M, *bcells])
            heads = [g for g, _, _ in VGROUPS]
            src = source(*[f for f, j in zip(files, js)
                           if any(r.get("shape") == shape for r in j["rows"])])
            out += [f"### {MODE_TITLE[mode]}: median us", "",
                    f"Median over {len(layers)} layers ({', '.join(map(str, layers))}) x "
                    f"{len(next(iter(us.values()))[layers[0]])} steps. The last column compares "
                    "step by step; negative means CuTe is faster.", "",
                    table(["M", *heads, "Fastest baseline", "CuTe vs fastest"], t_body), "",
                    f"### {MODE_TITLE[mode]}: effective weight bandwidth", "",
                    "GB/s = bytes of the distinct experts' weights and scales in each backend's own "
                    "format (INT4 g128: 0.516 B/weight; MXINT4 K32: 0.5625; NVFP4: 0.5625 plus 8 B "
                    f"per expert) / time, median over steps. In brackets: share of the "
                    f"{peak:.0f} GB/s measured copy bandwidth.", "",
                    table(["M", *heads], b_body), "", src, ""]
        body = []
        for M in sorted({r["M"] for r in inputs}):
            cells = [M, M * k]
            for mode in ("chain", "independent"):
                st = [r for r in inputs if r["M"] == M and r["mode"] == mode
                      and r["routing"] == "real"]
                if not st:
                    cells += ["-"] * 3
                    continue
                dist = [v for r in st for v in r["distinct"]]
                tpe = [c for r in st for step in r["tokens_per_expert"] for c in step]
                top = [step[0] for r in st for step in r["tokens_per_expert"]]
                cells += [f"{statistics.mean(dist):.1f}", f"{statistics.mean(tpe):.2f}",
                          f"{statistics.mean(top):.1f}"]
            body.append(cells)
        out += [f"### Routing of these inputs, {shape}", "",
                "Per step, averaged over the evaluated layers and steps: distinct experts touched, "
                "tokens per touched expert, and tokens on the busiest expert.", "",
                table(["M", "(token, expert) pairs", "Chain: distinct experts",
                       "Chain: tokens per expert", "Chain: busiest expert",
                       "Independent: distinct experts", "Independent: tokens per expert",
                       "Independent: busiest expert"], body), "", src, ""]


def routing_table(d, out):
    f = d / "routing_stats.json"
    if not f.exists():
        return
    j = load(f)
    body = []
    for r in j["random"]:
        M = r["M"]
        rows = [s for s in j["rows"] if s["M"] == M and s["split"] == "eval"]
        seq = [s["real_M_sequences"]["mean"] for s in rows]
        con = [s["real_consecutive_tokens"]["mean"] for s in rows]
        body.append([M, M * j["k"], f"{statistics.mean(seq):.2f}", f"{min(seq):.2f}-{max(seq):.2f}",
                     f"{statistics.mean(con):.2f}", f"{r['distinct']['mean']:.2f}"])
    out += ["## Distinct experts per step", "",
            f"DeepSeek-V2-Lite, all {len(rows)} MoE layers, {j['args']['draws']} steps each, held-out "
            "WikiText-2 text. \"M sequences\" takes one token from each of M documents, as "
            "batched decode does. \"Consecutive\" takes M neighbouring tokens of one document.", "",
            table(["M", "(token, expert) pairs", "Real, M sequences", "Range over layers",
                   "Real, consecutive tokens", "Uniform random"], body), "", source(f), ""]


def tuning_table(d, out):
    files = sorted(d.glob("real_tune_*.json"))
    if not files:
        return
    body = []
    for f in files:
        for r in load(f)["rows"]:
            stock = r["stock"].get("us") if r["stock"] else None
            tile = json.dumps(r["top"][0]["tile"], sort_keys=True)
            if "humming" in f.name and r["top"][0]["tile"]:
                keep = ("block_shape", "warp_shape", "num_stages", "num_ctas_per_sm", "use_stream_k")
                tile = json.dumps({p: {a: c[a] for a in keep if a in c}
                                   for p, c in r["top"][0]["tile"].items()})
            body.append([f.stem.replace("real_tune_", ""), r["M"], r["tried"], r["failed"],
                         "yes" if r["hit_time_limit"] else "no",
                         f"{stock:.1f}" if stock else "-", f"{r['top'][0]['final_us']:.1f}",
                         f"`{tile}`"])
    out += ["## Tile search (tuning split only)", "",
            "Layer 13, WikiText-2 validation documents, whole-layer time, real weights and routing. "
            "\"Failed\" counts tiles the backend rejected. Stock and best were timed on different "
            "steps of the tuning split.", "",
            table(["Backend", "M", "Tiles tried", "Failed", "Hit time limit", "Stock us", "Best us",
                   "Best tile"], body), "", source(*files), ""]


def cute_holdout_table(d, out):
    """CuTe's tiles were chosen on validation documents of layer 13; the evaluation uses test
    documents. Both numbers come from the same job."""
    tf, ef = d / "real_tune_cute.json", d / "real_eval.json"
    if not (tf.exists() and ef.exists()):
        return
    ev = [r for r in load(ef)["rows"] if r.get("status") == "ok" and r["backend"] == "cute"
          and r["routing"] == "real"]
    body = []
    for t in load(tf)["rows"]:
        M = t["M"]
        l13 = [r["us"] for r in ev if r["M"] == M and r["layer"] == 13]
        every = [v for r in ev if r["M"] == M for v in r["us"]]
        if not l13:
            continue
        held = statistics.median(l13[0])
        body.append([M, f"`{json.dumps(t['top'][0]['tile'], sort_keys=True)}`",
                     f"{t['top'][0]['final_us']:.1f}", f"{held:.1f}",
                     f"{100 * (held / t['top'][0]['final_us'] - 1):+.1f}%",
                     f"{statistics.median(every):.1f}"])
    out += ["## CuTe: tuning data versus held-out data", "",
            "Real weights, real routing. The tile was chosen on decode steps from WikiText-2 "
            "validation documents (layer 13). Held-out steps come from test documents. The last "
            "column pools the five evaluated layers.", "",
            table(["M", "Tile", "Tuning steps, us", "Held-out steps, layer 13, us", "Change",
                   "Held-out, all layers, us"], body), "", source(tf, ef), ""]


def nsys_table(d, out):
    f = d / "nsys_decode_step.json"
    if not f.exists():
        return
    j = load(f)
    a = j.get("analysis_env", {}).get("git", {}).get("repo", {})
    p, rows = j["profile"], j["rows"]
    lay = {r["layer"]: r for r in rows if r["range"] == "layer"}
    body = []
    for e in sorted((r for r in rows if r["range"] == "experts"), key=lambda r: r["layer"]):
        L = lay.get(e["layer"], {})
        body.append([e["layer"], f"{e['wall_us']:.1f}", f"{e['gpu_busy_us']:.1f}",
                     f"{e['kernel_us']:.1f}", e["kernels"], f"{e['overhead_us']:.1f}",
                     f"{100 * e['overhead_us'] / e['wall_us']:.0f}%",
                     f"{L.get('wall_us', 0):.1f}", f"{L.get('gpu_busy_us', 0):.1f}"])
    s = j["summary"]
    body.append(["**median**", *(f"**{s['experts'][k]:.1f}**" for k in (
        "wall_us", "gpu_busy_us", "kernel_us")), f"**{s['experts']['kernels']:.0f}**",
        f"**{s['experts']['overhead_us']:.1f}**",
        f"**{100 * s['experts']['overhead_us'] / s['experts']['wall_us']:.0f}%**",
        f"**{s['layer']['wall_us']:.1f}**", f"**{s['layer']['gpu_busy_us']:.1f}**"])
    step = next(r for r in rows if r["range"] == "step")
    names = {}
    for e in rows:
        if e["range"] == "experts":
            for n, us in e["kernel_us_by_name"].items():
                names[n] = names.get(n, 0) + us
    out += ["## One HF decode step with CuTe experts, under nsys", "",
            "**Hugging Face eager model, batch 1, not vLLM.** One decode step after "
            f"{p['args']['warmup']} warm-up steps, prompt of {p['prompt_tokens']} tokens. Each "
            "routed-expert call has a device sync before and after it, as in the decode-speed "
            "measurement, so its wall time is the per-layer number that measurement reports. "
            "GPU busy is the union of the GPU work launched inside the range. Overhead is wall "
            "minus GPU busy: Python, framework and launch time. The decoder-layer columns "
            "include attention, the router and the shared experts. Tracing adds CPU time, "
            "so the wall times are upper bounds; GPU times are not affected.", "",
            table(["MoE layer", "Routed experts: wall us", "GPU busy us", "Kernel sum us",
                   "Kernels", "Overhead us", "Overhead share", "Whole decoder layer: wall us",
                   "GPU busy us"], body), "",
            f"Whole step: wall {step['wall_us'] / 1e3:.2f} ms, GPU busy "
            f"{step['gpu_busy_us'] / 1e3:.2f} ms ({100 * step['gpu_busy_us'] / step['wall_us']:.0f}"
            f"%). The script's own clock: {p['captured_step_ms']:.2f} ms for the traced step, "
            f"median {statistics.median(p['warmup_step_ms'][-10:]):.2f} ms for the last 10 "
            "warm-up steps, which ran in the same process outside the capture range and so "
            "were not traced.", "",
            "CPU timeline inside one routed-expert call, median over the MoE layers. Each row is a "
            "CUDA API call; \"CPU time before\" is the time since the previous call ended (or the "
            "range began): Python and framework work, plus the wait in the final sync.", "",
            table(["API call", "CPU time before, us", "In the call, us"],
                  [[f"`{x['api']}`", f"{x['since_previous_us']:.1f}", f"{x['in_call_us']:.1f}"]
                   for x in s["experts"].get("cpu_timeline", [])]), "",
            "Kernel time inside the routed-expert calls, summed over the step:", "",
            table(["Kernel", "us"], [[f"`{n}`", f"{us:.1f}"] for n, us in sorted(
                names.items(), key=lambda kv: -kv[1])]), "", source(f)
            + (f" Analysis by `bench/nsys_layers.py` at commit {a['head'][:7]}." if a else ""), ""]


def model_tables(d, out, name="model_correct.json", title=""):
    f = d / name
    if f.exists():
        j = load(f)
        kinds = {}
        for r in j["layer_rows"]:
            kinds.setdefault((r["what"], r["a"], r["b"]), []).append(r)
        q_label = ("Quantization only" if any("nvfp4" in r["a"] for r in j["layer_rows"])
                   else "INT4 quantization only")
        what = {"quantization": q_label, "kernel": "Kernel error only",
                "total": "Both", "hf_bf16_rounding": "Rounding in HF's own BF16 layer"}
        body = [[what[k[0]], k[1], k[2],
                 f"{statistics.median(r['rel_err_routed'] for r in v):.2e}",
                 f"{max(r['rel_err_routed'] for r in v):.2e}",
                 f"{statistics.median(r['rel_err_with_shared_experts'] for r in v):.2e}",
                 f"{max(r['worst_token_rel_err_routed'] for r in v):.2e}"]
                for k, v in sorted(kinds.items(), key=lambda kv: list(what).index(kv[0][0]))]
        n = len({r["layer"] for r in j["layer_rows"]})
        out += [f"## {title}Layer output error in the real model", "",
                f"Relative L2 error of the routed-expert output, {n} MoE layers, "
                f"{j['layer_tokens']} tokens, each layer fed the unmodified model's hidden states. "
                "Weights and routing: real. `int4_dequant_fp32_math` is the reference: the same INT4 "
                "integers and scales, dequantized, in FP32 arithmetic." + (
                    " `nvfp4_dequant_fp32_math` is FlashInfer's NVFP4 quantization of the same BF16 "
                    "weights, dequantized the same way; `fi_nvfp4` is FlashInfer's kernel on those "
                    "NVFP4 weights." if any("nvfp4" in r["a"] for r in j["layer_rows"]) else ""),
                "",
                table(["What differs", "Output", "Compared with", "Median over layers", "Worst layer",
                       "Median, with shared experts added", "Worst single token"], body), "",
                source(f), ""]
        quant = {k[1]: {r["layer"]: r["rel_err_routed"] for r in v}
                 for k, v in kinds.items() if k[0] == "quantization"}
        if len(quant) > 1:
            names, lays = sorted(quant), sorted(next(iter(quant.values())))
            out += [f"### {title}Quantization error per layer", "",
                    "Relative L2 error of the routed-expert output against the same layer with BF16 "
                    "weights (`bf16_weights_fp32_math`), on the unmodified model's hidden states.",
                    "", table(["Layer", *[f"`{n}`" for n in names]],
                              [[lay, *[f"{quant[n][lay]:.3e}" for n in names]] for lay in lays]),
                    "", source(f), ""]
        out += [f"## {title}Whole model: perplexity and logits", "",
                f"All {n} MoE layers replaced at once. {j['predicted_tokens']} predicted tokens of "
                "held-out WikiText-2.", "",
                table(["Routed experts", "Perplexity"],
                      [[k, f"{v:.4f}"] for k, v in j["perplexity"].items()]), "",
                table(["Model", "Compared with", "Mean KL", "Top-1 agreement", "Change in NLL",
                       "Std. error", "Largest log-prob change"],
                      [[r["a"], r["b"], f"{r['mean_kl']:.2e}", f"{100 * r['top1_agreement']:.2f}%",
                        f"{r['delta_nll']:+.5f}", f"{r['delta_nll_stderr']:.5f}",
                        f"{r['max_abs_logprob_diff']:.2f}"] for r in j["model_rows"]]), "",
                source(f), ""]
    f = d / "model_speed.json"
    if f.exists():
        j = load(f)
        hf = next(r for r in j["rows"] if r["backend"] == "hf_bf16")
        out += ["## Batch-1 decode in the Hugging Face model", "",
                "**Hugging Face eager model, not vLLM end to end.** Only the routed experts are "
                "swapped. HF's own layer is a Python loop over experts, so compare with "
                "`triton_bf16` and `vllm_triton_bf16`, which run the same BF16 weights in "
                "compiled kernels, before crediting the W4A16 format.", "",
                table(["Routed experts", "Tokens/s", "ms per token", "p10-p90 ms", "vs HF BF16",
                       "Routed experts, ms per token (with syncs)"],
                      [[r["backend"], f"{r['tokens_per_s']:.1f}", f"{r['ms_per_token']:.2f}",
                        f"{r['p10_ms']:.2f}-{r['p90_ms']:.2f}",
                        f"{hf['ms_per_token'] / r['ms_per_token']:.2f}x",
                        f"{r['experts_ms_per_token_synced']:.2f}"] for r in j["rows"]]), "",
                source(f), ""]


def grid(files, fmt, cols, key=lambda r: r["backend"], ms=(1, 2, 4, 8, 16)):
    cells = {}
    for f in files:
        for r in load(f)["rows"]:
            if r.get("cache", "cold") != "cold" or r.get("fmt", fmt) != fmt or "M" not in r:
                continue
            if r.get("status") == "ok":
                cells[r["shape"], key(r), r["M"]] = f"{r['median_us']:.1f}"
            elif "unsupported" in str(r.get("reason", "")):
                cells[r["shape"], key(r), r["M"]] = "n/a"
    res = {}
    for shape in sorted({c[0] for c in cells}, key=lambda s: int(s.split("_")[0][1:])):
        res[shape] = table(["Backend", *[f"M={m}" for m in ms]], [
            [label, *[cells.get((shape, b, m), "-") for m in ms]]
            for label, b in cols])
    return res


def synthetic_tables(d2, d1, out):
    a, b = d2 / "synthetic_layer_3453171.json", d2 / "synthetic_layer_humming_main_3453171.json"
    out += ["# Synthetic controls", "", "## W4A16 layer, synthetic (us)", "",
            "**Synthetic weights, Gaussian inputs and random routing. Controls only, not the primary "
            "result.** CuTe was tuned on the same routing seed these runs use; the baselines are "
            "stock. Cold L2.", ""]
    main = load(b)
    for r in main["rows"]:
        r["backend"] += "_main"
    merged = load(a)["rows"] + main["rows"]
    cells = {(r["shape"], r["backend"], r["M"]): r["median_us"] for r in merged
             if r["status"] == "ok"}
    cols = [("CuTe", "cute_decode_w4a16"), ("Triton", "triton_decode_w4a16"),
            ("Triton, folded routing", "triton_decode_w4a16_fold"),
            ("Marlin", "vllm_marlin_w4a16"), ("Humming 0.1.20", "vllm_humming_w4a16"),
            ("Humming main", "vllm_humming_w4a16_main")]
    ms = (1, 2, 4, 8, 16)
    for shape in ("E64_N1408_H2048_k6", "E128_N768_H2048_k8"):
        out += [f"**{shape}**", "", table(["Backend", *[f"M={m}" for m in ms]], [
            [lab, *[f"{cells[shape, k, m]:.1f}" for m in ms]] for lab, k in cols]), ""]
    out += [source(a, b), "", "## FC1 alone, synthetic (us, stage / GEMM launch)", ""]
    a, b = d2 / "synthetic_fc1_3453171.json", d2 / "synthetic_fc1_humming_main_3453171.json"
    cells = {}
    for f, tag in ((a, ""), (b, "_main")):
        for r in load(f)["rows"]:
            cells[r["shape"], r["backend"] + tag, r["M"]] = (
                f"{r['stage']['median_us']:.1f} / {r['gemm']['median_us']:.1f}")
    for shape in ("E64_N1408_H2048_k6", "E128_N768_H2048_k8"):
        out += [f"**{shape}**", "", table(["Backend", *[f"M={m}" for m in ms]], [
            [lab, *[cells[shape, k, m] for m in ms]] for lab, k in (
                ("CuTe", "cute"), ("Triton", "triton"), ("Marlin", "marlin"),
                ("Humming 0.1.20", "humming"), ("Humming main", "humming_main"))]), ""]
    out += [source(a, b), ""]
    ms = (1, 2, 4, 8, 16, 32)
    f, fp = d1 / "bench_moe_bf16.json", d1 / "bench_moe_frost_patched.json"
    out += ["## BF16 layer, synthetic, first GPU session (us)", "",
            "Synthetic weights and random routing, cold L2. Triton kernels of this repo with their "
            "default configuration. n/a: the backend does "
            "not support this M on A100. -: not run. The patched Frost rows use the "
            "benchmark-only patch in `scripts/patches/`.", ""]
    for shape, t in grid([f, fp], "bf16", [
            ("Triton (this repo)", "triton_decode_bf16"),
            ("Triton (this repo), folded routing", "triton_decode_bf16_fold"),
            ("vLLM Triton", "vllm_triton_bf16"), ("FlashInfer Frost", "flashinfer_frost_bf16"),
            ("FlashInfer Frost, patched", "flashinfer_frost_bf16[patched]"),
            ("FlashInfer cuDNN", "flashinfer_cudnn_bf16")], ms=ms).items():
        out += [f"**{shape}**", "", t, ""]
    out += [source(f, fp), "", "## W4A16 layer, synthetic, first GPU session (us)", "",
            "Before the CuTe kernel existed. Triton autotuned for M=1 to 16; its M=32 values come "
            "from the untuned run.", ""]
    f, fu = d1 / "bench_moe_w4a16_tuned.json", d1 / "bench_moe_w4a16_untuned.json"
    cells = {}
    for path, want in ((f, lambda r: True),
                       (fu, lambda r: r["M"] == 32 and r["backend"].startswith("triton"))):
        for r in load(path)["rows"]:
            if r.get("status") == "ok" and r["cache"] == "cold" and want(r):
                cells[r["shape"], r["backend"], r["M"]] = r["median_us"]
    for shape in ("E64_N1408_H2048_k6", "E128_N768_H2048_k8"):
        out += [f"**{shape}**", "", table(["Backend", *[f"M={m}" for m in ms]], [
            [lab, *[f"{cells[shape, b, m]:.1f}" for m in ms]] for lab, b in (
                ("Triton (this repo)", "triton_decode_w4a16"),
                ("Triton (this repo), folded routing", "triton_decode_w4a16_fold"),
                ("vLLM Marlin", "vllm_marlin_w4a16"))]), ""]
    bw = load(d1 / "copy_bw.json")
    out += [source(f, fu), "", f"Measured peak read bandwidth: {bw['peak_measured_gbps']:.0f} GB/s. "
            + source(d1 / "copy_bw.json"), ""]


def byte_table(out):
    """design.md section 1. Computed from the shapes, not measured."""
    rows = []
    for name, N, H, k in (("E64 N1408 H2048 k6", 1408, 2048, 6), ("E128 N768 H2048 k8", 768, 2048, 8)):
        n = 3 * N * H
        bf, q = 2 * n, n / 2 + n / 128 * 2
        rows.append([name, f"{n:,}", f"{bf / 1e6:.2f} MB", f"{q / 1e6:.2f} MB",
                     f"{k * bf / 1e6:.1f} / {k * q / 1e6:.1f} MB"])
    out += ["# Computed, not measured", "", "## Weight bytes per expert (design.md section 1)", "",
            table(["Shape", "Weights per expert", "BF16", "INT4 g128 + scales",
                   "M=1 (k experts), BF16 / INT4"], rows), ""]


CP_COLS = (("Register ring (previous default)", "cute", "cute"),
           ("cp.async", "cute_cp", "cute_cp"),
           ("FlashInfer NVFP4", "fi_nvfp4", "fi_nvfp4+tuned1"))


def cpasync_tables(d, out):
    """CuTe with cp.async weight loads vs the register-ring kernel vs FlashInfer's SM80 NVFP4, all in
    the same job, evaluated three times (separate processes) on the same steps."""
    files = sorted(d.glob("cpasync_eval_r*.json"))
    if not files:
        return
    reps = [load(f) for f in files]
    layers = sorted({r["layer"] for r in reps[0]["rows"]})
    shape = reps[0]["rows"][0]["shape"]

    def by(rep, mode, backend, config, M):
        return {r["layer"]: r["us"] for r in rep["rows"]
                if r["status"] == "ok" and r["mode"] == mode and r["backend"] == backend
                and r["config"] == config and r["M"] == M}

    def spread(vals, fmt="{:.1f}"):
        vals = sorted(vals)
        return fmt.format(statistics.median(vals)) + " (" + fmt.format(vals[0]) + " to " + \
            fmt.format(vals[-1]) + ")"
    bad = sum(r["status"] != "ok" for rep in reps for r in rep["rows"])
    out += ["# CuTe with cp.async weight loads", "",
            f"## cp.async against the register ring and FlashInfer NVFP4, {shape}", "",
            f"Real weights, hidden states and routing; held-out text; {len(layers)} layers "
            f"({', '.join(map(str, layers))}) x 64 steps; cold L2. All three backends in one job, "
            f"evaluated {len(reps)} times in separate processes on the same steps. Each cell: the "
            f"median over the {len(reps)} repeats of the pooled median, and in brackets the range "
            "over repeats. CuTe tiles were tuned per variant on the tuning split (job 3484192); "
            "FlashInfer's tactic is its best on the tuning split, tuned the same way in this job. "
            "The new default is cp.async at M=1 and the register ring elsewhere. The comparison "
            "columns are step by step (negative: cp.async faster), with the layers where cp.async "
            "is faster, summed over repeats.", ""]
    for mode, title in (("independent", "M independent tokens from M documents"),
                        ("chain", "M consecutive tokens of one sequence")):
        rows = []
        for M in sorted({r["M"] for r in reps[0]["rows"]}):
            cols = {lab: [by(rep, mode, b, c, M) for rep in reps] for lab, b, c in CP_COLS}
            med = {lab: [pooled(x) for x in v] for lab, v in cols.items()}
            ring, cp, fi = (cols[c[0]] for c in CP_COLS)
            vs = lambda a, b: [100 * (paired(x, y) - 1) for x, y in zip(a, b)]
            wins = lambda a, b: sum(statistics.median(x[lay]) < statistics.median(y[lay])
                                    for x, y in zip(a, b) for lay in x)
            new = med[CP_COLS[1][0]] if M == 1 else med[CP_COLS[0][0]]
            rows.append([M, spread(new)] + [spread(med[c[0]]) for c in CP_COLS]
                        + [spread(vs(cp, ring), "{:+.1f}%") + f", {wins(cp, ring)}/{len(layers) * len(reps)}",
                           spread(vs(cp, fi), "{:+.1f}%") + f", {wins(cp, fi)}/{len(layers) * len(reps)}"])
        out += [f"**{title}**, median us", "",
                table(["M", "CuTe default (new)"] + [c[0] for c in CP_COLS]
                      + ["cp.async vs register ring", "cp.async vs NVFP4"], rows), ""]
    out += [f"Rows that failed or were rejected: {bad}.", "",
            source(*files), "", software(files[0]), ""]
    out += ["## cp.async at M=1, per layer", "",
            "Median us per layer, each repeat separately (r1 / r2 / r3).", ""]
    rows = []
    for mode in ("independent", "chain"):
        for lay in layers:
            cell = {lab: [statistics.median(by(rep, mode, b, c, 1)[lay]) for rep in reps]
                    for lab, b, c in CP_COLS}
            ring, cp, fi = (cell[c[0]] for c in CP_COLS)
            rows.append([mode, lay] + [" / ".join(f"{v:.1f}" for v in cell[c[0]]) for c in CP_COLS]
                        + [f"{sum(a < b for a, b in zip(cp, ring))}/{len(reps)}",
                           f"{sum(a < b for a, b in zip(cp, fi))}/{len(reps)}"])
    out += [table(["Steps", "Layer"] + [c[0] for c in CP_COLS]
                  + ["cp.async faster than register ring", "cp.async faster than NVFP4"], rows), ""]


def build(root=ROOT) -> str:
    d1, d2 = root / "gpu_day1", root / "gpu_day2"
    out = ["# Results", "",
           "Generated by `bench/make_tables.py` from the JSON in this folder. Do not edit.", ""]
    if any(d2.glob("real_*.json")) or any(d2.glob("model_*.json")) or any(d2.glob("nsys_*.json")):
        out += ["# Real model: DeepSeek-V2-Lite", ""]
    real_tables(d2, out)
    routing_table(d2, out)
    tuning_table(d2, out)
    cute_holdout_table(d2, out)
    model_tables(d2, out)
    nsys_table(d2, out)
    d3 = root / "gpu_day3"
    if d3.exists():
        out += ["# Speculative-decoding verification shapes", ""]
        verify_tables(d3, out)
        model_tables(d3, out, "model_quality.json", "NVFP4 against INT4 g128: ")
    d4 = root / "gpu_day4"
    if d4.exists():
        cpasync_tables(d4, out)
    synthetic_tables(d2, d1, out)
    byte_table(out)
    return "\n".join(out).rstrip() + "\n"


BLOCK = re.compile(r"(<!-- tables: (.+?) -->\n)(.*?)(<!-- /tables -->)", re.S)


def sections(text):
    """{heading text: body up to the next heading of any level}"""
    out, name = {}, None
    for line in text.splitlines():
        if line.startswith("#"):
            name = line.lstrip("#").strip()
            if name in out:
                raise ValueError(f"heading {name!r} appears twice in TABLES.md")
            out[name] = []
        elif name is not None:
            out[name].append(line)
    return {k: "\n".join(v).strip("\n") for k, v in out.items()}


def fill(doc, tables):
    """doc with every marker block replaced by its TABLES.md section."""
    sec = sections(tables)

    def one(m):
        if m.group(2) not in sec:
            raise KeyError(f"README block names a missing TABLES.md section: {m.group(2)!r}")
        return m.group(1) + "\n" + sec[m.group(2)] + "\n\n" + m.group(4)
    return BLOCK.sub(one, doc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    text = build()
    targets = [(ROOT / "TABLES.md", text)]
    if README.exists():
        targets.append((README, fill(README.read_text(), text)))
    bad = [p for p, t in targets if not p.exists() or p.read_text() != t]
    if args.check:
        for p in bad:
            print(f"{p} does not match the JSON; run bench/make_tables.py", file=sys.stderr)
        return 1 if bad else 0
    for p, t in targets:
        p.write_text(t)
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
