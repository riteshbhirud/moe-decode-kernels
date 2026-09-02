from __future__ import annotations

from dataclasses import dataclass

import torch

SHAPES = {
    "E64_N1408_H2048_k6": (64, 1408, 2048, 6),
    "E128_N768_H2048_k8": (128, 768, 2048, 8),
}


@dataclass(frozen=True)
class Routing:
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor


def route(router_logits: torch.Tensor, top_k: int, norm_topk_prob: bool = False) -> Routing:
    probs = torch.softmax(router_logits.float(), dim=-1)
    w, ids = torch.topk(probs, top_k, dim=-1, sorted=True)
    if norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    return Routing(ids.to(torch.int32), w.float())


def _round(x: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    return x if dtype is None else x.to(dtype).float()


def moe_ref(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    intermediate_dtype: torch.dtype | None = None,
    expert_out_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    M, H = x.shape
    E, two_n, H2 = w13.shape
    assert H2 == H and two_n % 2 == 0 and w2.shape == (E, H, two_n // 2)
    N = two_n // 2
    k = topk_ids.shape[1]
    xf = x.float()
    out = torch.zeros(M, H, dtype=torch.float32, device=x.device)
    for t in range(M):
        acc = torch.zeros(H, dtype=torch.float32, device=x.device)
        for s in range(k):
            e = int(topk_ids[t, s])
            if e < 0 or e >= E:
                continue
            g = w13[e, :N].float() @ xf[t]
            u = w13[e, N:].float() @ xf[t]
            h = _round(torch.nn.functional.silu(g) * u, intermediate_dtype)
            y = _round(w2[e].float() @ h, expert_out_dtype)
            acc = acc + topk_weights[t, s].float() * y
        out[t] = acc
    return out.to(out_dtype or x.dtype)


def make_problem(
    E: int,
    N: int,
    H: int,
    k: int,
    M: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    seed: int = 0,
    routing: str = "random",
    norm_topk_prob: bool = False,
    weight_scale: float | None = None,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ws = weight_scale if weight_scale is not None else 1.0 / (H ** 0.5)
    x = torch.randn(M, H, generator=g)
    w13 = torch.randn(E, 2 * N, H, generator=g) * ws
    w2 = torch.randn(E, H, N, generator=g) * (1.0 / (N ** 0.5))
    logits = torch.randn(M, E, generator=g)
    if routing == "random":
        pass
    elif routing == "shared":
        logits = torch.full((M, E), -10.0)
        logits[:, :k] = torch.arange(k, 0, -1).float()
    elif routing == "disjoint":
        logits = torch.full((M, E), -10.0)
        for t in range(M):
            for s in range(k):
                logits[t, (t * k + s) % E] = float(k - s)
    elif routing == "skewed":
        logits[:, 0] = 100.0
    elif routing == "hot_tail":
        logits[:, : E - k] = -100.0
    else:
        raise ValueError(routing)
    r = route(logits, k, norm_topk_prob)
    to = dict(device=device)
    return (
        x.to(dtype=dtype, **to),
        w13.to(dtype=dtype, **to),
        w2.to(dtype=dtype, **to),
        r.topk_ids.to(**to),
        r.topk_weights.to(**to),
    )
