from __future__ import annotations

from dataclasses import dataclass

import torch

GROUP_SIZE = 128
ZERO_POINT = 8


@dataclass
class QuantizedMoEWeights:
    q13: torch.Tensor
    s13: torch.Tensor
    q2: torch.Tensor
    s2: torch.Tensor
    group_size: int = GROUP_SIZE

    def dequant(self, dtype=torch.float32):
        return (dequantize(self.q13, self.s13, self.group_size, dtype),
                dequantize(self.q2, self.s2, self.group_size, dtype))


def quantize_rtn(w: torch.Tensor, group_size: int = GROUP_SIZE,
                 scale_dtype: torch.dtype = torch.bfloat16):
    *lead, n, k = w.shape
    if k % group_size:
        raise ValueError(f"K={k} not a multiple of group_size={group_size}")
    wg = w.float().reshape(*lead, n, k // group_size, group_size)
    s = (wg.abs().amax(dim=-1) / 7.0).to(scale_dtype)
    s = torch.where(s.float() == 0, torch.ones_like(s), s)
    q = torch.clamp(torch.round(wg / s.float().unsqueeze(-1)), -8, 7) + ZERO_POINT
    return q.to(torch.uint8).reshape(*lead, n, k), s


def dequantize(q: torch.Tensor, s: torch.Tensor, group_size: int = GROUP_SIZE,
               dtype=torch.float32) -> torch.Tensor:
    *lead, n, k = q.shape
    w = (q.float() - ZERO_POINT).reshape(*lead, n, k // group_size, group_size)
    return (w * s.float().unsqueeze(-1)).reshape(*lead, n, k).to(dtype)


def quantize_moe(w13: torch.Tensor, w2: torch.Tensor, group_size: int = GROUP_SIZE,
                 scale_dtype: torch.dtype = torch.bfloat16) -> QuantizedMoEWeights:
    q13, s13 = quantize_rtn(w13, group_size, scale_dtype)
    q2, s2 = quantize_rtn(w2, group_size, scale_dtype)
    return QuantizedMoEWeights(q13, s13, q2, s2, group_size)


def _pack_last(q: torch.Tensor) -> torch.Tensor:
    *lead, k = q.shape
    if k % 8:
        raise ValueError("K must be a multiple of 8")
    q = q.to(torch.int64).reshape(*lead, k // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=q.device)
    words = (q << shifts).sum(dim=-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words)
    return words.to(torch.int32)


def _unpack_last(words: torch.Tensor) -> torch.Tensor:
    w = words.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=words.device)
    q = (w.unsqueeze(-1) >> shifts) & 0xF
    return q.reshape(*words.shape[:-1], words.shape[-1] * 8).to(torch.uint8)


def pack_kmajor(q: torch.Tensor) -> torch.Tensor:
    return _pack_last(q).contiguous()


def unpack_kmajor(words: torch.Tensor) -> torch.Tensor:
    return _unpack_last(words)


def pack_gptq(q: torch.Tensor) -> torch.Tensor:
    return _pack_last(q).transpose(-1, -2).contiguous()


def unpack_gptq(qweight: torch.Tensor) -> torch.Tensor:
    return _unpack_last(qweight.transpose(-1, -2))


def _mma_order(device=None):
    """Row and column, inside a 16x16 block, of nibble b of the word that lane l holds.

    This is the A operand of mma.sync.m16n8k16: lane l has rows g, g + 8 and columns
    2q, 2q + 1, 2q + 8, 2q + 9 (g = l // 4, q = l % 4), two BF16 values per register. Register r
    takes nibble r for its low half and nibble r + 4 for its high half, so
    (word >> 4r) & 0x000F000F gives both values of register r in place.
    """
    lane = torch.arange(32, device=device).unsqueeze(-1)
    b = torch.arange(8, device=device).unsqueeze(0)
    reg, high = b % 4, b // 4
    row = lane // 4 + 8 * (reg % 2)
    col = 2 * (lane % 4) + high + 8 * (reg // 2)
    return row, col


def pack_mma(q: torch.Tensor) -> torch.Tensor:
    """[..., R, K] -> int32 [..., R/16, K/64, 32 lanes, 4 words], the same number of bytes.

    The four words of a lane cover four consecutive 16-wide K blocks, so one 16-byte load gives a
    lane its A operands for 64 K values.
    """
    *lead, r, k = q.shape
    if r % 16 or k % 64:
        raise ValueError(f"pack_mma needs rows % 16 == 0 and K % 64 == 0, got {r}, {k}")
    row, col = _mma_order(q.device)
    blocks = q.reshape(*lead, r // 16, 16, k // 64, 4, 16).movedim(-4, -2)
    lanes = blocks[..., row, col]
    return _pack_last(lanes).squeeze(-1).transpose(-1, -2).contiguous()


def unpack_mma(words: torch.Tensor) -> torch.Tensor:
    *lead, rb, kb, _, _ = words.shape
    row, col = _mma_order(words.device)
    lanes = _unpack_last(words.transpose(-1, -2).unsqueeze(-1))
    blocks = torch.empty(*lead, rb, kb, 4, 16, 16, dtype=torch.uint8, device=words.device)
    blocks[..., row, col] = lanes
    return blocks.movedim(-2, -4).reshape(*lead, rb * 16, kb * 64)


def pack_scales_mma(s: torch.Tensor) -> torch.Tensor:
    """[..., R, G] -> [..., R, G rounded up to 8], so each row of scales is 16-byte aligned."""
    return torch.nn.functional.pad(s, (0, -s.shape[-1] % 8), value=1.0).contiguous()


# Rows of a 16-row block in the order the record layout stores their scales: (0, 8), (1, 9), ...
_REC_ROWS = [r for g in range(8) for r in (g, g + 8)]


def pack_record(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Experimental record layout. q [..., R, K] codes, s [..., R, K/128] BF16 scales ->
    int32 [..., R/16, K/128, 264]: for each 16-row block and scale group, the group's two k64
    blocks of pack_mma codes (256 words), then the 16 rows' scales (8 words) with rows g and g + 8
    in word g (g in the low half)."""
    *lead, r, k = q.shape
    if k % 128 or s.shape[-1] != k // 128 or s.dtype != torch.bfloat16:
        raise ValueError("pack_record needs K % 128 == 0 and one BF16 scale per 128")
    codes = pack_mma(q).reshape(*lead, r // 16, k // 128, 256)
    sc = s.reshape(*lead, r // 16, 16, k // 128)[..., _REC_ROWS, :].transpose(-1, -2)
    # flatten first: a size-1 group dim can keep a stride that view() rejects
    sc = sc.contiguous().reshape(-1, 16).view(torch.int32).reshape(*lead, r // 16, k // 128, 8)
    return torch.cat([codes, sc], dim=-1).contiguous()


def unpack_record(rec: torch.Tensor):
    """Inverse of pack_record: (codes [..., R, K], scales [..., R, K/128] BF16)."""
    *lead, rb, groups, _ = rec.shape
    q = unpack_mma(rec[..., :256].reshape(*lead, rb, groups * 2, 32, 4))
    sc = rec[..., 256:].contiguous().view(torch.bfloat16).transpose(-1, -2)
    s = torch.empty_like(sc)
    s[..., _REC_ROWS, :] = sc
    return q, s.reshape(*lead, rb * 16, groups)


def gptq_scales(s: torch.Tensor) -> torch.Tensor:
    return s.transpose(-1, -2).contiguous()
