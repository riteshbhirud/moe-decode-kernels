from __future__ import annotations

import importlib.util

import pytest
import torch

from conftest import DEVICE, assert_close, needs_gpu
from moe_decode_kernels.ref import quant as Q

pytestmark = [needs_gpu, pytest.mark.skipif(importlib.util.find_spec("cutlass") is None,
                                            reason="nvidia-cutlass-dsl not installed")]

E64, E128, SMALL = (64, 1408, 2048, 6), (128, 768, 2048, 8), (8, 128, 1024, 2)


def _cfg(*a):
    from moe_decode_kernels.kernels.gemm_cute import CuteCfg
    return CuteCfg(*a)


def _ids(E, M, k, routing, g):
    if routing == "shared":
        return torch.arange(k).repeat(M, 1).to(torch.int32)
    return torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(M)]).to(torch.int32)


def _problem(E, N, K, k, M, seed, routing="random"):
    g = torch.Generator().manual_seed(seed)
    q13, s13 = Q.quantize_rtn(torch.randn(E, 2 * N, K, generator=g) * 0.02)
    x = torch.randn(M, K, generator=g).to(torch.bfloat16)
    return x, q13, s13, _ids(E, M, k, routing, g)


def _ref(x, q13, s13, ids):
    """[M * k, N]; the pair order of the kernels."""
    out = []
    for t, row in enumerate(ids.tolist()):
        w = Q.dequantize(q13[row], s13[row]).to(DEVICE, torch.float64)
        gate, up = (w @ x[t].to(DEVICE, torch.float64)).chunk(2, dim=-1)
        out.append(torch.nn.functional.silu(gate) * up)
    return torch.cat(out).float()


def _run(x, q13, s13, ids, **kw):
    from moe_decode_kernels.kernels.gemm_cute import fc1_forward
    return fc1_forward(x.to(DEVICE), Q.pack_mma(q13).to(DEVICE),
                       Q.pack_scales_mma(s13).to(DEVICE), ids.to(DEVICE), **kw)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("shape", [E64, E128, SMALL])
def test_fc1_matches_dequantized_reference(shape, M, seed):
    p = _problem(*shape, M, seed)
    assert_close(_run(*p), _ref(*p), torch.bfloat16, f"fc1 {shape} M={M} seed={seed}")


@pytest.mark.parametrize("M,tokens", [(3, 2), (8, 8), (16, 2), (16, 4), (16, 8)])
def test_fc1_shared_routing_needs_several_passes(M, tokens):
    p = _problem(*SMALL, M, 3, "shared")
    assert_close(_run(*p, cfg=_cfg(2, 2, tokens)), _ref(*p), torch.bfloat16, f"shared M={M}")


@pytest.mark.parametrize("cfg", [(1, 1, 1), (2, 1, 2), (2, 4, 8), (4, 2, 4), (4, 4, 1)])
def test_fc1_tile_choice_does_not_change_the_output(cfg):
    p = _problem(*E64, 8, 5)
    assert torch.equal(_run(*p, cfg=_cfg(*cfg)), _run(*p))


@pytest.mark.parametrize("M", [1, 4])
def test_fc1_invalid_ids_are_skipped(M):
    E, N, K, k = E64
    x, q13, s13, ids = _problem(E, N, K, k, M, 7)
    good = ids.clone()
    ids[0, 1], ids[M - 1, 4] = -1, E
    bad = ((ids < 0) | (ids >= E)).reshape(-1)
    out = torch.full((M * k, N), 123.0, dtype=torch.bfloat16, device=DEVICE)
    _run(x, q13, s13, ids, out=out)
    assert (out[bad.to(DEVICE)] == 123.0).all(), "rows of invalid ids must not be written"
    ref = _ref(x, q13, s13, good)
    keep = (~bad).to(DEVICE)
    assert_close(out[keep], ref[keep], torch.bfloat16, "fc1 invalid ids")


def _fc2(E, N, H, k, M, seed, routing="random", **kw):
    from moe_decode_kernels.kernels.gemm_cute import fc2_forward
    g = torch.Generator().manual_seed(seed)
    q2, s2 = Q.quantize_rtn(torch.randn(E, H, N, generator=g) * 0.02)
    inter = torch.randn(M * k, N, generator=g).to(torch.bfloat16)
    ids = _ids(E, M, k, routing, g)
    out = fc2_forward(inter.to(DEVICE), Q.pack_mma(q2).to(DEVICE),
                      Q.pack_scales_mma(s2).to(DEVICE), ids.to(DEVICE), **kw)
    ref = torch.stack([Q.dequantize(q2[e], s2[e]).to(DEVICE) @ inter[p].to(DEVICE).float()
                       for p, e in enumerate(ids.reshape(-1).tolist())])
    return out, ref


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("shape", [E64, E128, SMALL])
def test_fc2_matches_dequantized_reference(shape, M, seed):
    assert_close(*_fc2(*shape, M, seed), torch.bfloat16, f"fc2 {shape} M={M} seed={seed}")


@pytest.mark.parametrize("M,tokens", [(3, 2), (16, 4), (16, 8)])
def test_fc2_shared_routing_needs_several_passes(M, tokens):
    assert_close(*_fc2(*SMALL, M, 3, "shared", cfg=_cfg(2, 2, tokens)), torch.bfloat16,
                 f"fc2 shared M={M}")


@pytest.mark.parametrize("cfg", [(1, 1, 1), (2, 1, 2), (2, 4, 8), (4, 2, 4)])
def test_fc2_tile_choice_does_not_change_the_output(cfg):
    assert torch.equal(_fc2(*E64, 8, 5, cfg=_cfg(*cfg))[0], _fc2(*E64, 8, 5)[0])


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("routing", ["random", "shared"])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("shape", [E64, E128, SMALL])
def test_layer_matches_dequantized_reference(shape, M, routing, invalid):
    from moe_decode_kernels.backend import MoEWeights, get
    from moe_decode_kernels.ref.moe_ref import moe_ref
    E, N, H, k = shape
    g = torch.Generator().manual_seed(M)
    q = Q.quantize_moe(torch.randn(E, 2 * N, H, generator=g) / H ** 0.5,
                       torch.randn(E, H, N, generator=g) / N ** 0.5)
    x = torch.randn(M, H, generator=g).to(torch.bfloat16).to(DEVICE)
    ids = _ids(E, M, k, routing, g)
    if invalid:
        ids[0, 1], ids[M - 1, 0] = -1, E
    ids, tw = ids.to(DEVICE), torch.rand(M, k, generator=g).to(DEVICE)
    be = get("cute_decode_w4a16")()
    be.prepare(MoEWeights.from_quant(q, top_k=k), DEVICE)
    out = be.forward(x, ids, tw)
    d13, d2 = (d.to(DEVICE) for d in q.dequant())
    ref = moe_ref(x, d13, d2, ids, tw, intermediate_dtype=torch.bfloat16,
                  out_dtype=torch.float32)
    assert_close(out, ref, torch.bfloat16, f"layer {shape} M={M} {routing}")
    assert torch.equal(out, be.forward(x, ids, tw))


def test_triton_stays_the_default():
    from moe_decode_kernels.backend import select
    assert select(DEVICE, torch.bfloat16, "w4a16", 1).name == "triton_decode_w4a16"


def test_rejects_bad_arguments():
    from moe_decode_kernels.kernels.gemm_cute import compile_fc1
    E, N, K, k = SMALL
    with pytest.raises(ValueError):
        compile_fc1(E, N, K, k, 1, _cfg(2, 4, 4))
    with pytest.raises(ValueError):
        compile_fc1(E, N, K, k, 200, _cfg(2, 4, 4))
    with pytest.raises(ValueError):
        compile_fc1(E, N, K + 64, k, 2, _cfg(2, 4, 2))
