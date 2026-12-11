from __future__ import annotations

import importlib.util
import os

import pytest
import torch

from conftest import DEVICE, DTYPES, assert_close, needs_gpu, needs_triton
from moe_decode_kernels.ref import quant as Q
from moe_decode_kernels.ref.moe_ref import make_problem, moe_ref, route

REAL = os.environ.get("MOE_DECODE_REAL_WEIGHTS")
needs_real = pytest.mark.skipif(not REAL, reason="set MOE_DECODE_REAL_WEIGHTS")
needs_vllm = pytest.mark.skipif(importlib.util.find_spec("vllm") is None,
                                reason="vllm not installed")


@pytest.fixture(scope="module")
def real():
    d = torch.load(REAL, map_location="cpu")
    q = Q.quantize_moe(d["w13"], d["w2"], scale_dtype=torch.bfloat16)
    return d, q


def _real_inputs(d, M, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, d["w13"].shape[2], generator=g)
    logits = x @ d["router"].float().t()
    r = route(logits, d["meta"]["top_k"], d["meta"]["norm_topk_prob"])
    return x.to(dtype), r.topk_ids, r.topk_weights


@pytest.mark.real_weights
@needs_real
def test_real_requant_idempotent_and_error(real):
    d, q = real
    d13, d2 = q.dequant()
    q2 = Q.quantize_moe(d13, d2, scale_dtype=torch.bfloat16)
    assert torch.equal(q2.q13, q.q13) and torch.equal(q2.s13, q.s13)
    rel = ((d13 - d["w13"].float()).norm() / d["w13"].float().norm()).item()
    print(f"\nRTN g128 weight rel err (w13): {rel:.4f}")
    assert rel < 0.2


@pytest.mark.real_weights
@pytest.mark.slow
@needs_real
@needs_triton
@pytest.mark.parametrize("M", [1, 4, 16])
def test_real_w4a16_kernel_vs_dequant_ref(real, M):
    from moe_decode_kernels.kernels.moe_triton import moe_forward
    d, q = real
    dtype = DTYPES[-1]
    x, ids, tw = _real_inputs(d, M, dtype, seed=M)
    s13, s2 = q.s13.to(dtype), q.s2.to(dtype)
    out = moe_forward(x.to(DEVICE), Q.pack_kmajor(q.q13).to(DEVICE), Q.pack_kmajor(q.q2).to(DEVICE),
                      ids.to(DEVICE), tw.to(DEVICE), s13=s13.to(DEVICE), s2=s2.to(DEVICE))
    d13 = Q.dequantize(q.q13, s13)
    d2 = Q.dequantize(q.q2, s2)
    ref = moe_ref(x, d13, d2, ids, tw, intermediate_dtype=None if dtype == torch.float32
                  else dtype, out_dtype=torch.float32)
    print(f"\nM={M}: W4A16 kernel vs dequantized reference (same ints and scales) output rel err "
          f"{((out.float().cpu() - ref).norm() / ref.norm()).item():.3e}")
    assert_close(out, ref, dtype, f"real W4A16 M={M}")
    full = moe_ref(x, d["w13"].float(), d["w2"].float(), ids, tw, out_dtype=torch.float32)
    print(f"M={M}: W4A16 vs BF16-weight output rel err (quantization error) "
          f"{((out.float().cpu() - full).norm() / full.norm()).item():.4f}")


def _marlin_vs_triton(w13, w2, x, ids, tw,
                      backends=("vllm_marlin_w4a16", "triton_decode_w4a16")):
    from moe_decode_kernels.backend import MoEWeights, get
    q = Q.quantize_moe(w13, w2, scale_dtype=torch.bfloat16)
    mw = MoEWeights.from_quant(q, top_k=ids.shape[1])
    outs = {}
    for name in backends:
        be = get(name)()
        be.prepare(mw, DEVICE)
        outs[name] = be.forward(x.to(DEVICE, torch.bfloat16), ids.to(DEVICE).int(),
                                tw.to(DEVICE).float())
    d13, d2 = q.dequant()
    ref = moe_ref(x.to(torch.bfloat16), d13, d2, ids, tw, intermediate_dtype=torch.bfloat16,
                  out_dtype=torch.float32)
    return outs, ref


@needs_gpu
@needs_vllm
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("shape", [(64, 1408, 2048, 6), (128, 768, 2048, 8)])
def test_marlin_parity_synthetic(shape, M):
    E, N, H, k = shape
    x, w13, w2, ids, tw = make_problem(E, N, H, k, M, seed=M)
    outs, ref = _marlin_vs_triton(w13, w2, x, ids, tw)
    for name, o in outs.items():
        assert_close(o, ref, torch.bfloat16, f"{name} {shape} M={M}")


@needs_gpu
@needs_vllm
@needs_real
@pytest.mark.real_weights
@pytest.mark.parametrize("M", [1, 4, 16])
def test_marlin_parity_real(real, M):
    d, _ = real
    x, ids, tw = _real_inputs(d, M, torch.float32, seed=M)
    outs, ref = _marlin_vs_triton(d["w13"], d["w2"], x, ids, tw)
    for name, o in outs.items():
        assert_close(o, ref, torch.bfloat16, f"{name} real M={M}")


@needs_gpu
@needs_vllm
@pytest.mark.parametrize("name", ["vllm_humming_w4a16", "cute_decode_w4a16"])
@pytest.mark.parametrize("M", [1, 4, 16])
@pytest.mark.parametrize("shape", [(64, 1408, 2048, 6), (128, 768, 2048, 8)])
def test_other_backends_parity_synthetic(shape, M, name):
    from moe_decode_kernels.backend import get
    ok, why = get(name).is_available()
    if not ok:
        pytest.skip(why)
    x, w13, w2, ids, tw = make_problem(*shape, M, seed=M)
    outs, ref = _marlin_vs_triton(w13, w2, x, ids, tw, (name,))
    assert_close(outs[name], ref, torch.bfloat16, f"{name} {shape} M={M}")


@needs_gpu
@needs_vllm
def test_vllm_layers_survive_collection_of_an_older_layer():
    import gc
    from moe_decode_kernels.backend import MoEWeights, get
    from moe_decode_kernels.ref.quant import quantize_moe
    cls = get("vllm_humming_w4a16")
    if not cls.is_available()[0]:
        pytest.skip(cls.is_available()[1])
    x, w13, w2, ids, tw = make_problem(8, 256, 512, 2, 1, seed=0)
    q = quantize_moe(w13.float(), w2.float(), scale_dtype=torch.bfloat16)
    dev, layers = torch.device("cuda"), []
    for _ in range(2):
        layers.append(cls())
        layers[-1].prepare(MoEWeights.from_quant(q, top_k=2), dev)
    del layers[0]
    gc.collect()
    out = layers[0].forward(x.to(dev, torch.bfloat16), ids.to(dev, torch.int32), tw.to(dev))
    assert torch.isfinite(out).all()


@needs_gpu
@needs_real
@pytest.mark.real_weights
@pytest.mark.parametrize("M", [1, 4, 16])
def test_cute_parity_real(real, M):
    d, _ = real
    x, ids, tw = _real_inputs(d, M, torch.float32, seed=M)
    outs, ref = _marlin_vs_triton(d["w13"], d["w2"], x, ids, tw, ("cute_decode_w4a16",))
    assert_close(outs["cute_decode_w4a16"], ref, torch.bfloat16, f"cute real M={M}")


@needs_gpu
@needs_real
@pytest.mark.real_weights
@pytest.mark.parametrize("record,cp", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
def test_cute_variants_real(real, M, record, cp):
    """Experimental CuTe variants on real weights: against the dequantized reference, and
    bitwise equal to the default kernel with the same tiles."""
    from moe_decode_kernels.backend import MoEWeights, get
    from moe_decode_kernels.kernels.gemm_cute import CuteCfg
    d, q = real
    x, ids, tw = _real_inputs(d, M, torch.float32, seed=M)
    x, ids, tw = x.to(DEVICE, torch.bfloat16), ids.to(DEVICE).int(), tw.to(DEVICE).float()
    tok = 1 if M == 1 else 2 if M == 2 else 4
    mw = MoEWeights.from_quant(q, top_k=ids.shape[1])
    outs = []
    for name, c in (("cute_decode_w4a16", False),
                    ("cute_decode_w4a16_rec" if record else "cute_decode_w4a16", cp)):
        be = get(name)()
        be.prepare(mw, DEVICE)
        be.set_tile((CuteCfg(2, 4, tok, c), CuteCfg(2, 4, tok, c)))
        outs.append(be.forward(x, ids, tw))
    d13, d2 = q.dequant()
    ref = moe_ref(x.cpu(), d13, d2, ids.cpu(), tw.cpu(), intermediate_dtype=torch.bfloat16,
                  out_dtype=torch.float32)
    assert_close(outs[1], ref, torch.bfloat16, f"cute variant record={record} cp={cp} M={M}")
    assert torch.equal(outs[1], outs[0])
