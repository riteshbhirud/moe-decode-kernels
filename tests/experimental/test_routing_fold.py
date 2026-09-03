from __future__ import annotations

import dataclasses

import pytest
import torch

from conftest import DEVICE, DTYPES, assert_close, needs_gpu, needs_triton
from moe_decode_kernels.ref import quant as Q
from moe_decode_kernels.ref.moe_ref import make_problem, moe_ref

pytestmark = needs_triton


def _cfg(bw=32, bk=64, fold=False):
    from moe_decode_kernels.kernels.moe_triton import GemmCfg, MoECfg
    g = GemmCfg(bw, bk, 4, 2)
    return MoECfg(fc1=g, fc2=g, combine_block_h=64, fold_routing=fold)


def _args(fmt, E, N, H, k, M, routing, seed, dtype):
    x, w13, w2, ids, tw = make_problem(E, N, H, k, M, routing=routing, seed=seed)
    if fmt == "bf16":
        return (x.to(DEVICE, dtype), w13.to(DEVICE, dtype), w2.to(DEVICE, dtype),
                ids.to(DEVICE), tw.to(DEVICE)), {}, (w13.to(dtype), w2.to(dtype), x, ids, tw)
    q = Q.quantize_moe(w13, w2, scale_dtype=dtype)
    d13, d2 = q.dequant()
    return ((x.to(DEVICE, dtype), Q.pack_kmajor(q.q13).to(DEVICE), Q.pack_kmajor(q.q2).to(DEVICE),
             ids.to(DEVICE), tw.to(DEVICE)),
            dict(s13=q.s13.to(DEVICE), s2=q.s2.to(DEVICE)), (d13, d2, x, ids, tw))


@pytest.mark.parametrize("fmt", ["bf16", "w4a16"])
@pytest.mark.parametrize("routing", ["random", "shared", "disjoint", "skewed", "hot_tail"])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 8, 16, 17, 32])
def test_fold_bitwise_equals_unfolded(fmt, routing, M):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    E, N, H, k = (13, 128, 256, 3) if fmt == "w4a16" else (13, 48, 80, 3)
    args, kw, _ = _args(fmt, E, N, H, k, M, routing, M, DTYPES[-1])
    a = moe_forward(*args, cfg=_cfg(fold=False), **kw)
    b = moe_forward(*args, cfg=_cfg(fold=True), **kw)
    assert torch.equal(a, b)


@pytest.mark.parametrize("fmt", ["bf16", "w4a16"])
def test_fold_vs_reference_and_invalid_ids(fmt):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    dtype = DTYPES[-1]
    args, kw, (r13, r2, x, ids, tw) = _args(fmt, 8, 128, 256, 3, 5, "random", 1, dtype)
    ids_d = args[3].clone()
    ids_d[:, 1] = -1
    ids_d[0, 2] = 8
    args = (*args[:3], ids_d, args[4])
    out = moe_forward(*args, cfg=_cfg(fold=True), **kw)
    ref = moe_ref(x.to(dtype), r13.float(), r2.float(), ids_d.cpu(), tw,
                  intermediate_dtype=None if dtype == torch.float32 else dtype,
                  out_dtype=torch.float32)
    assert_close(out, ref, dtype, f"fold {fmt}")


def test_fold_env_override(monkeypatch):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    args, kw, _ = _args("bf16", 8, 48, 80, 2, 4, "random", 0, DTYPES[-1])
    a = moe_forward(*args, cfg=_cfg(fold=False), **kw)
    monkeypatch.setenv("MOE_DECODE_FOLD_ROUTING", "1")
    assert torch.equal(moe_forward(*args, cfg=_cfg(fold=False), **kw), a)


def test_fold_backend_variant_registered():
    from moe_decode_kernels.backend import get
    cls = get("triton_decode_w4a16_fold")
    assert cls.force_fold and not cls.auto_select


@needs_gpu
@pytest.mark.parametrize("fmt", ["bf16", "w4a16"])
def test_fold_cuda_graph_replay(fmt):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    args, kw, _ = _args(fmt, 16, 128, 256, 4, 4, "random", 2, torch.bfloat16)
    x, a, b, ids, tw = (t.clone() for t in args)
    cfg = dataclasses.replace(_cfg(), fold_routing=True)
    moe_forward(x, a, b, ids, tw, cfg=cfg, **kw)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = moe_forward(x, a, b, ids, tw, cfg=cfg, **kw)
    for seed, routing in [(3, "shared"), (4, "disjoint"), (5, "hot_tail")]:
        args2, _, _ = _args(fmt, 16, 128, 256, 4, 4, routing, seed, torch.bfloat16)
        x.copy_(args2[0])
        ids.copy_(args2[3])
        tw.copy_(args2[4])
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, moe_forward(*args2[:1], a, b, *args2[3:], cfg=cfg, **kw))
