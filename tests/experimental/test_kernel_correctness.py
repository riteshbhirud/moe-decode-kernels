from __future__ import annotations

import pytest
import torch

from conftest import DEVICE, DTYPES, INTERPRET, assert_close, needs_triton
from moe_decode_kernels.ref import quant as Q
from moe_decode_kernels.ref.moe_ref import SHAPES, make_problem, moe_ref

pytestmark = needs_triton

MS = [1, 2, 3, 4, 8, 16, 17, 32]
ROUTINGS = ["random", "shared", "disjoint", "skewed", "hot_tail"]


def _cfg(bw, bk, warps=4, stages=2):
    from moe_decode_kernels.kernels.moe_triton import GemmCfg, MoECfg
    g = GemmCfg(bw, bk, warps, stages)
    return MoECfg(fc1=g, fc2=g, combine_block_h=64)


def _ref(x, w13, w2, ids, tw):
    inter = None if x.dtype == torch.float32 else x.dtype
    return moe_ref(x.cpu(), w13.cpu().float(), w2.cpu().float(), ids.cpu(), tw.cpu(),
                   intermediate_dtype=inter, out_dtype=torch.float32)


def run_bf16(E, N, H, k, M, dtype, routing, cfg, seed=0):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    x, w13, w2, ids, tw = make_problem(E, N, H, k, M, dtype=dtype, routing=routing,
                                       seed=seed, device=DEVICE)
    out = moe_forward(x, w13, w2, ids, tw, cfg=cfg)
    return out, _ref(x, w13, w2, ids, tw)


def run_w4(E, N, H, k, M, dtype, routing, cfg, seed=0):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    x, w13, w2, ids, tw = make_problem(E, N, H, k, M, dtype=torch.float32,
                                       routing=routing, seed=seed)
    q = Q.quantize_moe(w13, w2, scale_dtype=dtype)
    d13, d2 = q.dequant(torch.float32)
    xd = x.to(dtype)
    out = moe_forward(xd.to(DEVICE), Q.pack_kmajor(q.q13).to(DEVICE),
                      Q.pack_kmajor(q.q2).to(DEVICE), ids.to(DEVICE), tw.to(DEVICE),
                      s13=q.s13.to(DEVICE), s2=q.s2.to(DEVICE), cfg=cfg)
    return out, _ref(xd, d13, d2, ids, tw)


SMALL_BF16 = [(8, 96, 160, 2), (13, 48, 80, 3)]
SMALL_W4 = [(8, 128, 256, 2), (5, 256, 128, 3)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M", MS)
@pytest.mark.parametrize("shape", SMALL_BF16)
def test_bf16_path_small(shape, M, dtype):
    E, N, H, k = shape
    out, ref = run_bf16(E, N, H, k, M, dtype, "random", _cfg(64, 64), seed=M)
    assert_close(out, ref, dtype, f"bf16-path {shape} M={M} {dtype}")


@pytest.mark.parametrize("routing", ROUTINGS)
@pytest.mark.parametrize("M", [1, 4, 17])
def test_bf16_path_routing_patterns(routing, M):
    dtype = DTYPES[-1]
    out, ref = run_bf16(8, 96, 160, 2, M, dtype, routing, _cfg(32, 64), seed=3)
    assert_close(out, ref, dtype, f"{routing} M={M}")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M", MS)
@pytest.mark.parametrize("shape", SMALL_W4)
def test_w4a16_small(shape, M, dtype):
    E, N, H, k = shape
    out, ref = run_w4(E, N, H, k, M, dtype, "random", _cfg(32, 64), seed=M)
    assert_close(out, ref, dtype, f"w4a16 {shape} M={M} {dtype}")


@pytest.mark.parametrize("routing", ROUTINGS)
@pytest.mark.parametrize("bk", [32, 64, 128])
def test_w4a16_routing_and_kchunk(routing, bk):
    dtype = DTYPES[-1]
    out, ref = run_w4(8, 128, 256, 2, 5, dtype, routing, _cfg(16, bk), seed=bk)
    assert_close(out, ref, dtype, f"w4a16 {routing} bk={bk}")


@pytest.mark.parametrize("shape", [(8, 512, 1024, 2), (6, 640, 512, 2)])
@pytest.mark.parametrize("bk", [256, 512])
@pytest.mark.parametrize("M", [1, 5])
def test_w4a16_multi_group_block_k(shape, bk, M):
    # N=640 is not a multiple of 256 or 512, so the last FC2 step is partly masked.
    E, N, H, k = shape
    dtype = DTYPES[-1]
    out, ref = run_w4(E, N, H, k, M, dtype, "random", _cfg(32, bk), seed=bk + M)
    assert_close(out, ref, dtype, f"w4a16 {shape} bk={bk} M={M}")
    same, _ = run_w4(E, N, H, k, M, dtype, "random", _cfg(32, 128), seed=bk + M)
    assert torch.equal(out, same), "each group keeps its own dot, so results match block_k=128"


@pytest.mark.parametrize("fmt", ["bf16", "w4a16"])
def test_invalid_ids_contribute_zero(fmt):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    dtype = DTYPES[-1]
    E, N, H, k, M = 8, 128, 256, 3, 4
    x, w13, w2, ids, tw = make_problem(E, N, H, k, M, seed=11)
    ids[:, 1] = -1
    ids[0, 2] = E
    if fmt == "bf16":
        out = moe_forward(x.to(DEVICE, dtype), w13.to(DEVICE, dtype), w2.to(DEVICE, dtype),
                          ids.to(DEVICE), tw.to(DEVICE), cfg=_cfg(32, 64))
        ref = _ref(x.to(dtype), w13.to(dtype), w2.to(dtype), ids, tw)
    else:
        q = Q.quantize_moe(w13, w2, scale_dtype=dtype)
        d13, d2 = q.dequant()
        out = moe_forward(x.to(DEVICE, dtype), Q.pack_kmajor(q.q13).to(DEVICE),
                          Q.pack_kmajor(q.q2).to(DEVICE), ids.to(DEVICE), tw.to(DEVICE),
                          s13=q.s13.to(DEVICE), s2=q.s2.to(DEVICE), cfg=_cfg(32, 64))
        ref = _ref(x.to(dtype), d13, d2, ids, tw)
    assert_close(out, ref, dtype, f"invalid ids {fmt}")


def test_default_config_path():
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    dtype = DTYPES[-1]
    x, w13, w2, ids, tw = make_problem(8, 128, 256, 2, 3, dtype=dtype, device=DEVICE)
    assert_close(moe_forward(x, w13, w2, ids, tw), _ref(x, w13, w2, ids, tw), dtype)


def test_rejects_large_m_and_bad_group_tile():
    from moe_decode_kernels.kernels.moe_triton import MAX_M, moe_forward
    x, w13, w2, ids, tw = make_problem(4, 128, 128, 1, MAX_M + 1, device=DEVICE)
    with pytest.raises(ValueError):
        moe_forward(x, w13, w2, ids, tw)
    q = Q.quantize_moe(w13.cpu(), w2.cpu(), scale_dtype=torch.float32)
    with pytest.raises(ValueError):
        moe_forward(x[:2], Q.pack_kmajor(q.q13).to(DEVICE), Q.pack_kmajor(q.q2).to(DEVICE),
                    ids[:2], tw[:2], s13=q.s13.to(DEVICE), s2=q.s2.to(DEVICE),
                    cfg=_cfg(32, 256))


@pytest.mark.slow
@pytest.mark.parametrize("fmt", ["bf16", "w4a16"])
@pytest.mark.parametrize("M", MS if not INTERPRET else [1, 3])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_target_shapes(shape, M, fmt):
    E, N, H, k = SHAPES[shape]
    dtype = DTYPES[-1]
    runner = run_bf16 if fmt == "bf16" else run_w4
    out, ref = runner(E, N, H, k, M, dtype, "random", None, seed=M)
    assert_close(out, ref, dtype, f"{shape} {fmt} M={M}")
