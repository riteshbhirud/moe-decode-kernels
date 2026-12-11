from __future__ import annotations

import dataclasses
import importlib.util
import os

import torch

from ..ref.moe_ref import moe_ref
from ..ref.quant import pack_kmajor, pack_mma, pack_record, pack_scales_mma
from .base import Experts, MoEWeights
from .registry import register

_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_GPU_ARCHS = frozenset({"sm80", "sm86", "sm89"})


def _triton_ok():
    if importlib.util.find_spec("triton") is None:
        return False, "triton not installed"
    return True, ""


class _TritonDecode(Experts):
    priority = 10
    force_fold = False

    @classmethod
    def supported_arch(cls):
        return _GPU_ARCHS | ({"cpu"} if _INTERP else frozenset())

    @classmethod
    def is_available(cls):
        return _triton_ok()

    def __init__(self, cfg=None):
        self.cfg = cfg

    def forward(self, x, topk_ids, topk_weights):
        from ..kernels.moe_triton import moe_forward
        cfg = self.cfg
        if self.force_fold:
            if cfg is None:
                from ..kernels.configs import get_config
                E, N = self.w13.shape[0], self.w13.shape[1] // 2
                cfg = get_config(E, N, x.shape[1], x.shape[0], self.weight_format, x.device)
            cfg = dataclasses.replace(cfg, fold_routing=True)
        return moe_forward(x, self.w13, self.w2, topk_ids, topk_weights,
                           s13=self.s13, s2=self.s2, group_size=self.group_size,
                           cfg=cfg)


@register
class TritonDecodeBF16(_TritonDecode):
    name = "triton_decode_bf16"
    weight_format = "bf16"

    @classmethod
    def supported_dtypes(cls):
        return frozenset({torch.bfloat16, torch.float16, torch.float32})

    def prepare(self, weights: MoEWeights, device):
        assert weights.fmt == "bf16"
        self.w13 = weights.w13.to(device).contiguous()
        self.w2 = weights.w2.to(device).contiguous()
        self.s13 = self.s2 = None
        self.group_size = 128


@register
class TritonDecodeW4A16(_TritonDecode):
    name = "triton_decode_w4a16"
    weight_format = "w4a16"

    @classmethod
    def supported_dtypes(cls):
        return frozenset({torch.bfloat16, torch.float16, torch.float32})

    def prepare(self, weights: MoEWeights, device, scale_dtype=None):
        q = weights.quant
        self.w13 = pack_kmajor(q.q13).to(device)
        self.w2 = pack_kmajor(q.q2).to(device)
        self.s13 = q.s13.to(device=device, dtype=scale_dtype or q.s13.dtype).contiguous()
        self.s2 = q.s2.to(device=device, dtype=scale_dtype or q.s2.dtype).contiguous()
        self.group_size = q.group_size


@register
class TritonDecodeBF16Fold(TritonDecodeBF16):
    name = "triton_decode_bf16_fold"
    force_fold = True
    auto_select = False


@register
class TritonDecodeW4A16Fold(TritonDecodeW4A16):
    name = "triton_decode_w4a16_fold"
    force_fold = True
    auto_select = False


@register
class CuteDecodeW4A16(Experts):
    """FC1 and FC2 in CuTe DSL, SM80 only. Opt-in: the Triton kernels stay the default."""
    name = "cute_decode_w4a16"
    weight_format = "w4a16"
    priority = 20
    auto_select = False
    max_tokens = 16
    tile = None  # (fc1, fc2) CuteCfg, or None for the tuned table

    @classmethod
    def supported_arch(cls):
        return frozenset({"sm80"})

    @classmethod
    def supported_dtypes(cls):
        return frozenset({torch.bfloat16})

    @classmethod
    def is_available(cls):
        if importlib.util.find_spec("cutlass") is None:
            return False, "nvidia-cutlass-dsl not installed"
        return _triton_ok()

    def prepare(self, weights: MoEWeights, device):
        q = weights.quant
        assert q.group_size == 128
        self.w13, self.w2 = pack_mma(q.q13).to(device), pack_mma(q.q2).to(device)
        self.s13, self.s2 = (pack_scales_mma(s).to(device, torch.bfloat16)
                             for s in (q.s13, q.s2))

    def set_tile(self, tile):
        self.tile = tile

    def forward(self, x, topk_ids, topk_weights):
        from ..kernels.gemm_cute import moe_forward
        fc1, fc2 = self.tile or (None, None)
        return moe_forward(x, self.w13, self.s13, self.w2, self.s2, topk_ids, topk_weights,
                           fc1=fc1, fc2=fc2)


@register
class CuteDecodeW4A16Record(CuteDecodeW4A16):
    """Experimental: the CuTe kernels on the record layout (codes and scales of each 16 x 128
    tile together, quant.pack_record)."""
    name = "cute_decode_w4a16_rec"
    priority = 21

    def prepare(self, weights: MoEWeights, device):
        q = weights.quant
        assert q.group_size == 128
        self.w13, self.w2 = (pack_record(c, s.to(torch.bfloat16)).to(device)
                             for c, s in ((q.q13, q.s13), (q.q2, q.s2)))
        self.s13 = self.s2 = None


class _TorchRef(Experts):
    priority = 1000
    max_tokens = 1 << 20

    @classmethod
    def supported_arch(cls):
        return frozenset({"cpu"}) | _GPU_ARCHS | frozenset({"sm90", "sm100", "sm120"})

    @classmethod
    def supported_dtypes(cls):
        return frozenset({torch.bfloat16, torch.float16, torch.float32})

    def prepare(self, weights, device):
        w13, w2 = weights.dense(torch.float32)
        self.w13, self.w2 = w13.to(device), w2.to(device)

    def forward(self, x, topk_ids, topk_weights):
        return moe_ref(x, self.w13, self.w2, topk_ids, topk_weights,
                       intermediate_dtype=x.dtype if x.dtype != torch.float32 else None)


@register
class TorchRefBF16(_TorchRef):
    name = "torch_ref_bf16"
    weight_format = "bf16"


@register
class TorchRefW4A16(_TorchRef):
    name = "torch_ref_w4a16"
    weight_format = "w4a16"
