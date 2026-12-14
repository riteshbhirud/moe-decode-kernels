from __future__ import annotations

import pytest
import torch

from moe_decode_kernels.ref import quant as Q
from moe_decode_kernels.ref.moe_ref import SHAPES, make_problem, moe_ref, route


def _vectorised_ref(x, w13, w2, ids, tw):
    E, two_n, H = w13.shape
    N = two_n // 2
    gu = torch.einsum("enh,mh->men", w13.double(), x.double())
    h = torch.nn.functional.silu(gu[..., :N]) * gu[..., N:]
    y = torch.einsum("ehn,men->meh", w2.double(), h)
    M, k = ids.shape
    out = torch.zeros(M, H, dtype=torch.float64)
    for s in range(k):
        e = ids[:, s].long()
        ok = (e >= 0) & (e < E)
        ys = y[torch.arange(M), e.clamp(0, E - 1)]
        out += torch.where(ok[:, None], tw[:, s, None].double() * ys, 0.0)
    return out


@pytest.mark.parametrize("routing", ["random", "shared", "disjoint", "skewed", "hot_tail"])
@pytest.mark.parametrize("M", [1, 3, 17])
def test_ref_matches_independent_formulation(routing, M):
    x, w13, w2, ids, tw = make_problem(8, 24, 40, 3, M, routing=routing, seed=M)
    torch.testing.assert_close(moe_ref(x, w13, w2, ids, tw).double(),
                               _vectorised_ref(x, w13, w2, ids, tw), rtol=1e-5, atol=1e-5)


def test_ref_invalid_ids_contribute_zero():
    x, w13, w2, ids, tw = make_problem(8, 24, 40, 3, 4)
    ids2 = ids.clone()
    ids2[:, 1] = -1
    ids2[0, 2] = 8
    a = moe_ref(x, w13, w2, ids2, tw)
    keep = ids.clone()
    w_keep = tw.clone()
    w_keep[:, 1] = 0
    w_keep[0, 2] = 0
    torch.testing.assert_close(a, moe_ref(x, w13, w2, keep, w_keep))


def test_routing_norm_topk_prob():
    logits = torch.randn(5, 16)
    r0 = route(logits, 4, norm_topk_prob=False)
    r1 = route(logits, 4, norm_topk_prob=True)
    assert torch.equal(r0.topk_ids, r1.topk_ids)
    assert (r0.topk_weights.sum(-1) < 1).all()
    torch.testing.assert_close(r1.topk_weights.sum(-1), torch.ones(5))


def test_target_shapes_declared():
    assert SHAPES["E64_N1408_H2048_k6"] == (64, 1408, 2048, 6)
    assert SHAPES["E128_N768_H2048_k8"] == (128, 768, 2048, 8)
    for E, N, H, k in SHAPES.values():
        assert H % Q.GROUP_SIZE == 0 and N % Q.GROUP_SIZE == 0


def test_pack_roundtrip_and_gptq_is_transpose():
    q, _ = Q.quantize_rtn(torch.randn(3, 40, 256))
    assert q.min() >= 0 and q.max() <= 15
    assert torch.equal(Q.unpack_kmajor(Q.pack_kmajor(q)), q)
    assert torch.equal(Q.unpack_gptq(Q.pack_gptq(q)), q)
    assert torch.equal(Q.pack_gptq(q), Q.pack_kmajor(q).transpose(-1, -2))


def test_gptq_nibble_order():
    q = torch.randint(0, 16, (1, 3, 16), dtype=torch.uint8)
    qw = Q.pack_gptq(q).to(torch.int64) & 0xFFFFFFFF
    for n in range(3):
        for k in range(16):
            assert (qw[0, k // 8, n] >> (4 * (k % 8))) & 0xF == q[0, n, k]


def test_pack_mma_roundtrip():
    q = torch.randint(0, 16, (3, 48, 256), dtype=torch.uint8)
    words = Q.pack_mma(q)
    assert words.shape == (3, 3, 4, 32, 4) and words.is_contiguous()
    assert words.numel() == Q.pack_kmajor(q).numel()
    assert torch.equal(Q.unpack_mma(words), q)


def test_pack_mma_follows_the_m16n8k16_a_operand():
    q = torch.randint(0, 16, (32, 128), dtype=torch.uint8)
    words = Q.pack_mma(q).to(torch.int64) & 0xFFFFFFFF
    for rb in range(2):
        for k16 in range(8):
            for lane in range(32):
                w = int(words[rb, k16 // 4, lane, k16 % 4])
                g, c = lane // 4, 2 * (lane % 4)
                regs = [(g, c), (g + 8, c), (g, c + 8), (g + 8, c + 8)]
                for r, (row, col) in enumerate(regs):
                    pair = (w >> (4 * r)) & 0x000F000F
                    assert pair & 0xFFFF == q[16 * rb + row, 16 * k16 + col]
                    assert pair >> 16 == q[16 * rb + row, 16 * k16 + col + 1]


@pytest.mark.parametrize("shape", [(40, 128), (32, 96)])
def test_pack_mma_rejects_partial_blocks(shape):
    with pytest.raises(ValueError):
        Q.pack_mma(torch.zeros(shape, dtype=torch.uint8))


@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_requantize_is_idempotent(scale_dtype):
    w = torch.randn(2, 16, 384) * 0.02
    q, s = Q.quantize_rtn(w, scale_dtype=scale_dtype)
    q2, s2 = Q.quantize_rtn(Q.dequantize(q, s), scale_dtype=scale_dtype)
    assert torch.equal(s, s2) and torch.equal(q, q2)


def test_zero_group_and_error_bound():
    w = torch.randn(4, 256)
    w[1, :128] = 0
    q, s = Q.quantize_rtn(w)
    assert (q[1, :128] == Q.ZERO_POINT).all() and s[1, 0] == 1
    d = Q.dequantize(q, s)
    err = (d - w).abs()
    bound = s.float().repeat_interleave(128, dim=1) * 0.5 * 1.01
    assert (err <= bound + 1e-6).all()


def test_rejects_non_group_multiple():
    with pytest.raises(ValueError):
        Q.quantize_rtn(torch.randn(4, 200))


@pytest.mark.parametrize("groups", [6, 8, 11, 16])
def test_pack_scales_mma_pads_rows_to_16_bytes(groups):
    s = torch.rand(3, 32, groups).to(torch.bfloat16)
    p = Q.pack_scales_mma(s)
    assert p.shape[-1] % 8 == 0 and p.shape[-1] - groups < 8 and p.is_contiguous()
    assert torch.equal(p[..., :groups], s)
