#!/usr/bin/env python3
"""Put the W4A16 kernels inside the real Hugging Face DeepSeek-V2-Lite model.

Only the routed-expert computation of each MoE layer is replaced. The router, the shared experts,
the routed scaling factor, the dense first layer, attention and the LM head stay the model's own.

  correct: layer outputs, logits and perplexity on real text, split into INT4 quantization error
           and kernel error.
  speed:   batch-1 greedy decode tokens per second. An HF-based measurement, not vLLM end to end.
  profile: one batch-1 decode step with CuTe experts, inside an nsys capture range, with NVTX
           ranges per decoder layer and per routed-expert call (see bench/nsys_layers.py).
"""
from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

import real_data as R
from common import environment, write_json

CHUNK = 16  # the CuTe kernel takes at most 16 tokens per call
BACKENDS = {"cute": "cute_decode_w4a16", "triton": "triton_decode_w4a16",
            "marlin": "vllm_marlin_w4a16", "humming": "vllm_humming_w4a16",
            "triton_bf16": "triton_decode_bf16", "vllm_triton_bf16": "vllm_triton_bf16",
            # FlashInfer main's SM80 NVFP4 kernel, on its own quantization of the BF16 weights
            "fi_nvfp4": "flashinfer_sm80_nvfp4_w4a16"}
# Variants that use the BF16 weights to make their own format (not our INT4 integers)
OWN_FORMAT = {"fi_nvfp4"}


def experts_f32(w13, w2, x, ids, w):
    """Routed experts in FP32 arithmetic; only the result is rounded, to x's dtype."""
    import torch
    import torch.nn.functional as F
    N, out = w13.shape[1] // 2, torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xf, w = x.float(), w.float()
    for e in ids.unique().tolist():
        t, s = torch.where(ids == e)
        g, u = F.linear(xf[t], w13[e].float()).split(N, dim=-1)
        out.index_add_(0, t, F.linear(F.silu(g) * u, w2[e].float()) * w[t, s, None])
    return out


class Swapped:
    """Every MoE layer's experts in each variant. `use(name)` picks the one the model runs."""

    def __init__(self, model, variants, dev):
        import torch

        from moe_decode_kernels.backend import MoEWeights, get
        from moe_decode_kernels.ref import quant as Q
        self.layers, self.fns = R.moe_layers(model), {}
        self.hf = {i: m.experts.forward for i, m in self.layers.items()}
        for i, m in self.layers.items():
            w13, w2 = m.experts.gate_up_proj.data, m.experts.down_proj.data
            k = m.gate.top_k
            q = Q.quantize_moe(w13.float(), w2.float(), scale_dtype=torch.bfloat16)
            fns = {"hf_bf16": self.hf[i]}
            for v in variants:
                if v == "hf_bf16":
                    continue
                if v == "bf16_weights_fp32_math":
                    fns[v] = lambda x, ids, w, a=w13, b=w2: experts_f32(a, b, x, ids, w).to(x.dtype)
                elif v == "int4_dequant_fp32_math":
                    ref = Q.QuantizedMoEWeights(*(t.cpu().pin_memory() for t in (
                        q.q13, q.s13, q.q2, q.s2)))  # 14 GB for all layers, so kept on the host
                    fns[v] = lambda x, ids, w, q=ref: self._dequant(q, x, ids, w).to(x.dtype)
                elif v == "nvfp4_dequant_fp32_math":
                    # FlashInfer's NVFP4 quantization of the same BF16 weights, the format its
                    # SM80 kernel runs; codes and scales kept on the host like the INT4 ones
                    from moe_decode_kernels.baselines.flashinfer_main import nvfp4_quantize
                    nv = [tuple(t.cpu().pin_memory() for t in nvfp4_quantize(a, dev))
                          for a in (w13, w2)]
                    fns[v] = lambda x, ids, w, nv=nv: self._dequant_nvfp4(nv, x, ids, w).to(
                        x.dtype)
                else:
                    inst = get(BACKENDS[v])()
                    inst.prepare(MoEWeights.from_quant(q, w13, w2, top_k=k) if v in OWN_FORMAT
                                 else MoEWeights.from_quant(q, top_k=k)
                                 if inst.weight_format == "w4a16"
                                 else MoEWeights.from_dense(w13, w2, top_k=k), dev)
                    if v in OWN_FORMAT:
                        inst.drop_reference()
                    fns[v] = lambda x, ids, w, inst=inst: self._chunks(inst, x, ids, w)
            del q
            self.fns[i] = fns
            torch.cuda.empty_cache()

    @staticmethod
    def _dequant(q, x, ids, w):
        """Dequantize only the routed experts, so 26 layers of FP32 weights are never held."""
        import torch

        from moe_decode_kernels.ref import quant as Q
        used, inv = ids.unique(return_inverse=True)
        u = used.cpu()
        w13 = Q.dequantize(q.q13[u].to(x.device), q.s13[u].to(x.device), q.group_size,
                           torch.float32)
        w2 = Q.dequantize(q.q2[u].to(x.device), q.s2[u].to(x.device), q.group_size, torch.float32)
        return experts_f32(w13, w2, x, inv, w)

    @staticmethod
    def _dequant_nvfp4(nv, x, ids, w):
        from moe_decode_kernels.baselines.flashinfer_main import nvfp4_dequant
        used, inv = ids.unique(return_inverse=True)
        u = used.cpu()
        w13, w2 = (nvfp4_dequant(c[u].to(x.device), s[u].to(x.device), g[u])
                   for c, s, g in nv)
        return experts_f32(w13, w2, x, inv, w)

    @staticmethod
    def _chunks(inst, x, ids, w):
        import torch
        ids, w = ids.to(torch.int32), w.float()
        if len(x) <= CHUNK:
            return inst.forward(x.contiguous(), ids.contiguous(), w.contiguous())
        return torch.cat([inst.forward(a.contiguous(), b.contiguous(), c.contiguous())
                          for a, b, c in zip(x.split(CHUNK), ids.split(CHUNK), w.split(CHUNK))])

    def use(self, name):
        for i, m in self.layers.items():
            m.experts.forward = self.fns[i][name]


def correct(args, dev):
    import torch
    import torch.nn.functional as F
    tok, model = R.load_model(dev)
    kernels = [b for b in args.backends if not b.endswith("bf16")]
    refs = ["int4_dequant_fp32_math"] + (["nvfp4_dequant_fp32_math"] if args.nvfp4 else [])
    names = ["hf_bf16", "bf16_weights_fp32_math", *refs, *kernels]

    def own(kn):  # the dequantized weights a kernel's output should match
        return "nvfp4_dequant_fp32_math" if kn in OWN_FORMAT else "int4_dequant_fp32_math"
    sw = Swapped(model, names, dev)
    toks, owner = R.token_windows(tok, args.text_dir / R.SPLITS["eval"], args.windows, args.length)
    toks = toks.to(dev)

    # 1. Each layer alone, on the inputs the unmodified model gives it.
    pairs = [("total", k, "hf_bf16") for k in [*refs, *kernels]]
    pairs += [("quantization", r, "bf16_weights_fp32_math") for r in refs]
    pairs += [("hf_bf16_rounding", "hf_bf16", "bf16_weights_fp32_math")]
    pairs += [("kernel", k, own(k)) for k in kernels]
    layer_rows, inputs = [], {}
    hooks = []
    sw.use("hf_bf16")
    for i, m in sw.layers.items():
        hooks.append(m.register_forward_pre_hook(
            lambda mod, a, i=i: inputs.__setitem__(i, a[0].detach())))
    acc = {}
    with torch.no_grad():
        for t in toks[:args.layer_windows]:
            model(t[None], use_cache=False, logits_to_keep=1)
            for i, m in sw.layers.items():
                h = inputs[i]
                x = h.view(-1, h.shape[-1])
                _, w, ids = m.gate(h)
                shared = m.shared_experts(h).view(x.shape)
                outs = {n: sw.fns[i][n](x, ids, w) for n in names}
                for what, a, b in pairs:
                    e = acc.setdefault((i, what, a, b), [0.0] * 4)
                    d = outs[a].float() - outs[b].float()
                    e[0] += d.pow(2).sum().item()
                    e[1] += outs[b].float().pow(2).sum().item()
                    full_b = outs[b].float() + shared.float()
                    e[2] += full_b.pow(2).sum().item()
                    e[3] = max(e[3], (d.norm(dim=-1) / outs[b].float().norm(dim=-1)).max().item())
    for hk in hooks:
        hk.remove()
    for (i, what, a, b), e in acc.items():
        layer_rows.append({"layer": i, "what": what, "a": a, "b": b,
                           "rel_err_routed": math.sqrt(e[0] / e[1]),
                           "rel_err_with_shared_experts": math.sqrt(e[0] / e[2]),
                           "worst_token_rel_err_routed": e[3]})
    for what, a, b in pairs:
        v = [r["rel_err_routed"] for r in layer_rows if (r["what"], r["a"], r["b"]) == (what, a, b)]
        print(f"layer {what:17s} {a:24s} vs {b:24s} median {statistics.median(v):.2e} "
              f"max {max(v):.2e}", flush=True)

    # 2. All 26 MoE layers swapped at once.
    logp, nll, model_rows = {}, {}, []
    with torch.no_grad():
        for n in [*names, "hf_bf16_repeat"]:
            sw.use("hf_bf16" if n == "hf_bf16_repeat" else n)
            lp = [F.log_softmax(model(t[None], use_cache=False).logits[0, :-1].float(), -1).cpu()
                  for t in toks]
            logp[n] = torch.stack(lp)
            nll[n] = -logp[n].gather(-1, toks[:, 1:, None].cpu())[..., 0]
    def compare(a, b):
        kl = (logp[b].exp() * (logp[b] - logp[a])).sum(-1)
        d = (nll[a] - nll[b]).mean(-1)  # one value per window
        return {"a": a, "b": b, "mean_kl": kl.mean().item(), "max_kl": kl.max().item(),
                "top1_agreement": (logp[a].argmax(-1) == logp[b].argmax(-1)).float().mean().item(),
                "delta_nll": d.mean().item(),
                "delta_nll_stderr": (d.std() / len(d) ** 0.5).item(),
                "max_abs_logprob_diff": (logp[a] - logp[b]).abs().max().item()}
    ppl = {n: math.exp(v.mean().item()) for n, v in nll.items()}
    cmp_pairs = [("hf_bf16_repeat", "hf_bf16"), ("bf16_weights_fp32_math", "hf_bf16")]
    for r in refs:
        cmp_pairs += [(r, "bf16_weights_fp32_math"), (r, "hf_bf16")]
    if args.nvfp4:
        cmp_pairs += [("nvfp4_dequant_fp32_math", "int4_dequant_fp32_math")]
    for kn in kernels:
        cmp_pairs += [(kn, "hf_bf16"), (kn, own(kn))]
    model_rows = [compare(a, b) for a, b in cmp_pairs]
    for n, v in ppl.items():
        print(f"perplexity {n:24s} {v:.4f}")
    for r in model_rows:
        print(f"{r['a']:24s} vs {r['b']:24s} KL {r['mean_kl']:.2e}  top-1 "
              f"{r['top1_agreement']:.4f}  dNLL {r['delta_nll']:+.5f} +- {r['delta_nll_stderr']:.5f}")
    write_json(args.out, {
        "kind": "model_correct", "env": environment(), "args": vars(args), "model": R.MODEL,
        "revision": R.REVISION, "text": R.SPLITS["eval"], "weights": "real", "routing": "real",
        "layer_tokens": args.layer_windows * args.length,
        "predicted_tokens": int(nll["hf_bf16"].numel()), "layer_rows": layer_rows,
        "perplexity": ppl, "model_rows": model_rows})


def speed(args, dev):
    import torch
    tok, model = R.load_model(dev)
    names = ["hf_bf16", *args.backends]
    sw = Swapped(model, names, dev)
    toks, _ = R.token_windows(tok, args.text_dir / R.SPLITS["eval"], args.prompts, args.length)
    toks, res = toks.to(dev), {n: [] for n in names}
    generated = {}

    def decode(prompt, n, forced=None):
        out = model(prompt[None], use_cache=True, logits_to_keep=1)
        cache, nxt, ids = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True), []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for j in range(n):
            ids.append(nxt)
            out = model(nxt if forced is None else forced[None, j:j + 1], past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, torch.cat(ids, 1)[0].tolist()

    # Every backend decodes the same tokens (those hf_bf16 generates), so the routed work matches.
    with torch.no_grad():
        for p in range(len(toks)):
            sw.use("hf_bf16")
            _, forced = decode(toks[p], args.new_tokens)
            generated[p] = forced
            f = torch.tensor(forced, device=dev)
            for rep in range(args.repeats + 1):
                order = names if rep % 2 else names[::-1]
                for n in order:
                    sw.use(n)
                    dt, _ = decode(toks[p], args.new_tokens, f)
                    if rep:  # the first round warms up kernels
                        res[n].append(dt / args.new_tokens * 1e3)
    # Time in the routed experts alone, to show what the swap can change.
    inner = {}
    with torch.no_grad():
        for n in names:
            sw.use(n)
            ev = []
            orig = {i: m.experts.forward for i, m in sw.layers.items()}
            for i, m in sw.layers.items():
                def timed(x, ids, w, f=orig[i]):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    o = f(x, ids, w)
                    torch.cuda.synchronize()
                    ev.append(time.perf_counter() - t)
                    return o
                m.experts.forward = timed
            model_len = len(sw.layers)
            decode(toks[0], 32, torch.tensor(generated[0][:32], device=dev))
            inner[n] = sum(ev[model_len:]) / 32 * 1e3
    rows = []
    for n in names:
        s = sorted(res[n])
        ms = statistics.median(s)
        rows.append({"backend": n, "ms_per_token": ms, "tokens_per_s": 1e3 / ms,
                     "p10_ms": s[len(s) // 10], "p90_ms": s[9 * len(s) // 10], "runs": len(s),
                     "experts_ms_per_token_synced": inner[n]})
        print(f"{n:18s} {1e3 / ms:6.1f} tok/s  {ms:6.2f} ms/token  "
              f"routed experts {inner[n]:.2f} ms/token (with syncs)", flush=True)
    write_json(args.out, {
        "kind": "model_speed", "env": environment(), "args": vars(args), "model": R.MODEL,
        "revision": R.REVISION, "weights": "real", "routing": "real",
        "note": "Hugging Face eager model, batch 1, KV cache, no CUDA graphs. Not vLLM end to end.",
        "rows": rows, "raw_ms_per_token": res})


def profile(args, dev):
    """One decode step for nsys, timed like `speed` times the routed experts: a sync before and
    after each call, so the range's wall time is the number `speed` reports per layer."""
    import torch
    nvtx = torch.cuda.nvtx
    tok, model = R.load_model(dev)
    sw = Swapped(model, ["hf_bf16", "cute"], dev)
    sw.use("cute")
    for i, m in sw.layers.items():
        def experts(x, ids, w, f=m.experts.forward, i=i):
            torch.cuda.synchronize()
            nvtx.range_push(f"experts L{i}")
            o = f(x, ids, w)
            torch.cuda.synchronize()
            nvtx.range_pop()
            return o
        m.experts.forward = experts
    for i, lay in enumerate(model.model.layers):
        def layer(*a, f=lay.forward, i=i, **kw):
            nvtx.range_push(f"layer L{i}")
            o = f(*a, **kw)
            nvtx.range_pop()
            return o
        lay.forward = layer
    toks, _ = R.token_windows(tok, args.text_dir / R.SPLITS["eval"], 1, args.length)
    walls = []
    with torch.no_grad():
        out = model(toks[0].to(dev)[None], use_cache=True, logits_to_keep=1)
        cache, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
        for j in range(args.warmup + 1):
            torch.cuda.synchronize()
            if j == args.warmup:
                torch.cuda.cudart().cudaProfilerStart()
                nvtx.range_push("decode step")
            t = time.perf_counter()
            out = model(nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t) * 1e3)
            if j == args.warmup:
                nvtx.range_pop()
                torch.cuda.cudart().cudaProfilerStop()
    print(f"captured step: {walls[-1]:.2f} ms; warm-up steps median "
          f"{statistics.median(walls[-11:-1]):.2f} ms", flush=True)
    write_json(args.out, {
        "kind": "model_profile", "env": environment(), "args": vars(args), "model": R.MODEL,
        "revision": R.REVISION, "weights": "real", "routing": "real", "backend": "cute",
        "note": "Hugging Face eager model, batch 1, KV cache, no CUDA graphs. One decode step "
                "after warm-up; a sync before and after each routed-expert call, as in `speed`.",
        "prompt_tokens": int(toks.shape[1]), "captured_step_ms": walls[-1],
        "warmup_step_ms": walls[:-1]})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["correct", "speed", "profile"])
    ap.add_argument("--text-dir", type=Path, required=True)
    ap.add_argument("--backends", nargs="+", default=["cute", "triton", "marlin", "humming"],
                    choices=list(BACKENDS))
    ap.add_argument("--windows", type=int, default=16, help="correct: text windows for the logits")
    ap.add_argument("--layer-windows", type=int, default=4, help="correct: windows for layer errors")
    ap.add_argument("--nvfp4", action="store_true",
                    help="correct: add FlashInfer's NVFP4 quantization of the same BF16 weights "
                    "(needs a FlashInfer with fp4_quantize on SM80)")
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=32, help="profile: decode steps before the capture")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    import torch
    {"correct": correct, "speed": speed, "profile": profile}[args.cmd](args, torch.device("cuda"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
