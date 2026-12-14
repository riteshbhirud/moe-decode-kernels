"""The MXINT4 view given to FlashInfer main holds exactly our integers and scales."""
import torch

from moe_decode_kernels.baselines.flashinfer_main import pack_signed_k, up_gate
from moe_decode_kernels.ref import quant as Q


def _decode_signed(b):  # FlashInfer's own decoding (tests/moe/test_frost_low_latency_mxint4_w4a16.py)
    code = torch.stack((b & 15, b >> 4), dim=-1).flatten(-2).long()
    return torch.where(code < 8, code, code - 16)


def test_signed_nibbles_are_our_integers():
    u = torch.arange(16, dtype=torch.uint8).repeat(3, 8)  # every code, K = 128
    assert torch.equal(_decode_signed(pack_signed_k(u)), u.long() - 8)


def test_dequantized_weights_are_bitwise_ours():
    torch.manual_seed(0)
    E, N, H = 2, 128, 256
    q = Q.quantize_moe(torch.randn(E, 2 * N, H), torch.randn(E, H, N),
                       scale_dtype=torch.bfloat16)
    ours13, ours2 = q.dequant(torch.float32)
    for mine, qi, s, gated in ((ours13, q.q13, q.s13, True), (ours2, q.q2, q.s2, False)):
        qi, s = (up_gate(qi, N), up_gate(s, N)) if gated else (qi, s)
        theirs = (_decode_signed(pack_signed_k(qi)).float()
                  * s.float().repeat_interleave(4, -1).repeat_interleave(32, -1))
        if gated:
            theirs = up_gate(theirs, N)
        assert torch.equal(theirs, mine)
