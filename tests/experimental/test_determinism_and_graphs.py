from __future__ import annotations

import pytest
import torch

from conftest import DEVICE, DTYPES, assert_close, needs_gpu, needs_triton
from moe_decode_kernels.ref import quant as Q
from moe_decode_kernels.ref.moe_ref import make_problem

pytestmark = needs_triton


def _setup(fmt, E=8, N=128, H=256, k=2, M=5, dtype=None, routing="random", seed=0):
    dtype = dtype or DTYPES[-1]
    x, w13, w2, ids, tw = make_problem(E, N, H, k, M, routing=routing, seed=seed)
    if fmt == "bf16":
        args = (x.to(DEVICE, dtype), w13.to(DEVICE, dtype), w2.to(DEVICE, dtype))
        kw = {}
    else:
        q = Q.quantize_moe(w13, w2, scale_dtype=dtype)
        args = (x.to(DEVICE, dtype), Q.pack_kmajor(q.q13).to(DEVICE), Q.pack_kmajor(q.q2).to(DEVICE))
        kw = dict(s13=q.s13.to(DEVICE), s2=q.s2.to(DEVICE))
    return args, kw, ids.to(DEVICE), tw.to(DEVICE)


def _poison_allocator():
    if DEVICE.type == "cuda":
        junk = torch.full((1 << 24,), float("nan"), device=DEVICE)
        del junk


@pytest.mark.parametrize("fmt", ["bf16", "w4a16"])
@pytest.mark.parametrize("routing", ["random", "shared", "skewed"])
def test_bitwise_deterministic(fmt, routing):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    (x, a, b), kw, ids, tw = _setup(fmt, routing=routing, M=17)
    outs = []
    for _ in range(3):
        _poison_allocator()
        outs.append(moe_forward(x, a, b, ids, tw, **kw))
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


@pytest.mark.parametrize("fmt", ["bf16", "w4a16"])
def test_output_buffer_is_fully_overwritten(fmt):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    (x, a, b), kw, ids, tw = _setup(fmt)
    ref = moe_forward(x, a, b, ids, tw, **kw)
    out = torch.full_like(ref, float("nan"))
    moe_forward(x, a, b, ids, tw, out=out, **kw)
    assert torch.equal(out, ref)


@needs_gpu
@pytest.mark.parametrize("fmt", ["bf16", "w4a16"])
@pytest.mark.parametrize("M", [1, 4, 17])
def test_cuda_graph_replay_with_changing_routes(fmt, M):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    (x, a, b), kw, ids, tw = _setup(fmt, E=16, M=M, k=4, seed=1)
    s_x, s_ids, s_tw = x.clone(), ids.clone(), tw.clone()
    moe_forward(s_x, a, b, s_ids, s_tw, **kw)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s_out = moe_forward(s_x, a, b, s_ids, s_tw, **kw)
    for seed, routing in [(2, "random"), (3, "shared"), (4, "disjoint"), (5, "hot_tail")]:
        (x2, _, _), _, ids2, tw2 = _setup(fmt, E=16, M=M, k=4, seed=seed, routing=routing)
        s_x.copy_(x2)
        s_ids.copy_(ids2)
        s_tw.copy_(tw2)
        g.replay()
        torch.cuda.synchronize()
        eager = moe_forward(x2, a, b, ids2, tw2, **kw)
        assert torch.equal(s_out, eager), f"graph replay differs ({routing})"


@needs_gpu
def test_custom_op_under_cuda_graph_and_compile():
    from moe_decode_kernels.backend import ops  # noqa: F401  (registers torch.ops.moe_decode_kernels.*)
    (x, a, b), kw, ids, tw = _setup("w4a16", M=4)
    f = torch.compile(lambda x, i, w: torch.ops.moe_decode_kernels.moe_w4a16(
        x, a, kw["s13"], b, kw["s2"], i, w, 128), fullgraph=True)
    eager = torch.ops.moe_decode_kernels.moe_w4a16(x, a, kw["s13"], b, kw["s2"], ids, tw, 128)
    assert torch.equal(f(x, ids, tw), eager)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out = torch.ops.moe_decode_kernels.moe_w4a16(x, a, kw["s13"], b, kw["s2"], ids, tw, 128)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_custom_op_opcheck_and_fake():
    from moe_decode_kernels.backend import ops  # noqa: F401
    (x, a, b), kw, ids, tw = _setup("bf16", dtype=torch.float32 if DEVICE.type == "cpu"
                                    else torch.bfloat16)
    torch.library.opcheck(torch.ops.moe_decode_kernels.moe_bf16.default, (x, a, b, ids, tw),
                          test_utils=("test_schema", "test_faketensor"))
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode() as m:
        fx = m.from_tensor(x)
        out = torch.ops.moe_decode_kernels.moe_bf16(fx, m.from_tensor(a), m.from_tensor(b),
                                      m.from_tensor(ids), m.from_tensor(tw))
    assert out.shape == x.shape and out.dtype == x.dtype


def test_registry_dispatch_and_backend_roundtrip():
    from moe_decode_kernels.backend import MoEWeights, select
    dtype = DTYPES[-1]
    x, w13, w2, ids, tw = make_problem(8, 128, 256, 2, 3, routing="skewed")
    q = Q.quantize_moe(w13, w2, scale_dtype=dtype)
    cls = select(DEVICE, dtype, "w4a16", 3, allow=["triton_decode_w4a16"])
    be = cls()
    be.prepare(MoEWeights.from_quant(q), DEVICE)
    ref_cls = select(DEVICE, dtype, "w4a16", 3, allow=["torch_ref_w4a16"])
    rb = ref_cls()
    rb.prepare(MoEWeights.from_quant(q), DEVICE)
    xd = x.to(DEVICE, dtype)
    assert_close(be.forward(xd, ids.to(DEVICE), tw.to(DEVICE)),
                 rb.forward(xd, ids.to(DEVICE), tw.to(DEVICE)), dtype)
    with pytest.raises(RuntimeError):
        select(DEVICE, dtype, "w4a16", 3, allow=["triton_decode_bf16"])
