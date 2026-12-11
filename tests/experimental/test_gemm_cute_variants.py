"""Experimental CuTe variants: cp.async weight loads and the record layout.

Each variant does the same MMAs and scale products in the same order as the default kernel, so its
output must be bitwise equal to the default's, and the layer must match the dequantized reference.
"""
from __future__ import annotations

import importlib.util

import pytest
import torch

from conftest import DEVICE, assert_close, needs_gpu
from moe_decode_kernels.ref import quant as Q

E64, E128, SMALL = (64, 1408, 2048, 6), (128, 768, 2048, 8), (8, 128, 1024, 2)
VARIANTS = [(False, True), (True, False), (True, True)]  # (record, cp_async)


@pytest.mark.parametrize("K", [128, 384])
def test_record_round_trip(K):
    g = torch.Generator().manual_seed(0)
    q, s = Q.quantize_rtn(torch.randn(3, 64, K, generator=g))
    s = s.to(torch.bfloat16)
    rec = Q.pack_record(q, s)
    assert rec.shape == (3, 4, K // 128, 264) and rec.dtype == torch.int32
    q2, s2 = Q.unpack_record(rec)
    assert torch.equal(q2, q) and torch.equal(s2, s)
    assert torch.equal(rec[..., :256].reshape(3, 4, K // 64, 32, 4), Q.pack_mma(q))


needs_cutlass = pytest.mark.skipif(importlib.util.find_spec("cutlass") is None,
                                   reason="nvidia-cutlass-dsl not installed")


def _cfg(warps, ahead, tokens, cp):
    from moe_decode_kernels.kernels.gemm_cute import CuteCfg
    return CuteCfg(warps, ahead, tokens, cp)


def _ids(E, M, k, routing, g):
    if routing == "shared":
        return torch.arange(k).repeat(M, 1).to(torch.int32)
    return torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(M)]).to(torch.int32)


def _gemm(fc1, shape, M, seed, routing, record, cfg):
    """One GEMM on random weights: (variant output, default-kernel output with the same tile
    minus cp_async)."""
    from moe_decode_kernels.kernels.gemm_cute import fc1_forward, fc2_forward
    E, N, H, k = shape
    R, K = (2 * N, H) if fc1 else (H, N)
    g = torch.Generator().manual_seed(seed)
    q, s = Q.quantize_rtn(torch.randn(E, R, K, generator=g) * 0.02)
    s = s.to(torch.bfloat16)
    ids = _ids(E, M, k, routing, g).to(DEVICE)
    a = torch.randn(M if fc1 else M * k, K, generator=g).to(torch.bfloat16).to(DEVICE)
    fwd = fc1_forward if fc1 else fc2_forward
    base = fwd(a, Q.pack_mma(q).to(DEVICE), Q.pack_scales_mma(s).to(DEVICE), ids,
               cfg=_cfg(cfg[0], cfg[1], cfg[2], False))
    if record:
        out = fwd(a, Q.pack_record(q, s).to(DEVICE), None, ids, cfg=_cfg(*cfg))
    else:
        out = fwd(a, Q.pack_mma(q).to(DEVICE), Q.pack_scales_mma(s).to(DEVICE), ids,
                  cfg=_cfg(*cfg))
    return out, base


def _tok(M):
    return 1 if M == 1 else 2 if M == 2 else 4


@pytest.mark.parametrize("record,cp", VARIANTS)
@pytest.mark.parametrize("fc1", [True, False])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("shape", [E64, E128, SMALL])
@pytest.mark.parametrize("ahead", [1, 8])
@needs_gpu
@needs_cutlass
def test_variant_is_bitwise_the_default(shape, M, fc1, record, cp, ahead):
    out, base = _gemm(fc1, shape, M, M + ahead, "random", record, (2, ahead, _tok(M), cp))
    assert torch.equal(out, base), f"fc1={fc1} {shape} M={M} record={record} cp={cp}"


@pytest.mark.parametrize("record,cp", VARIANTS)
@pytest.mark.parametrize("warps,tokens", [(1, 2), (4, 4), (2, 8)])
@needs_gpu
@needs_cutlass
def test_variant_shared_routing_several_passes(record, cp, warps, tokens):
    for fc1 in (True, False):
        out, base = _gemm(fc1, SMALL, 16, 3, "shared", record, (warps, 6, tokens, cp))
        assert torch.equal(out, base)


@pytest.mark.parametrize("cp", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("shape", [E64, E128])
@needs_gpu
@needs_cutlass
def test_record_layer_matches_dequantized_reference(shape, M, invalid, cp):
    from moe_decode_kernels.backend import MoEWeights, get
    from moe_decode_kernels.ref.moe_ref import moe_ref
    E, N, H, k = shape
    g = torch.Generator().manual_seed(M)
    q = Q.quantize_moe(torch.randn(E, 2 * N, H, generator=g) / H ** 0.5,
                       torch.randn(E, H, N, generator=g) / N ** 0.5, scale_dtype=torch.bfloat16)
    x = torch.randn(M, H, generator=g).to(torch.bfloat16).to(DEVICE)
    ids = _ids(E, M, k, "random", g)
    if invalid:
        ids[0, 1], ids[M - 1, 0] = -1, E
    ids, tw = ids.to(DEVICE), torch.rand(M, k, generator=g).to(DEVICE)
    be = get("cute_decode_w4a16_rec")()
    be.prepare(MoEWeights.from_quant(q, top_k=k), DEVICE)
    be.set_tile((_cfg(2, 4, _tok(M), cp), _cfg(2, 4, _tok(M), cp)))
    out = be.forward(x, ids, tw)
    d13, d2 = (d.to(DEVICE) for d in q.dequant())
    ref = moe_ref(x, d13, d2, ids, tw, intermediate_dtype=torch.bfloat16,
                  out_dtype=torch.float32)
    assert_close(out, ref, torch.bfloat16, f"record layer {shape} M={M} cp={cp}")
    base = get("cute_decode_w4a16")()
    base.prepare(MoEWeights.from_quant(q, top_k=k), DEVICE)
    base.set_tile((_cfg(2, 4, _tok(M), False), _cfg(2, 4, _tok(M), False)))
    assert torch.equal(out, base.forward(x, ids, tw))
