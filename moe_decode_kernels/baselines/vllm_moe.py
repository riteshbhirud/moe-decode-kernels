from __future__ import annotations

import contextlib
import importlib.util
import inspect

import torch

from ..backend.base import Experts, MoEWeights
from ..backend.registry import register
from ..ref.quant import gptq_scales, pack_gptq

_ARCHS = frozenset({"sm80", "sm86", "sm89", "sm90"})


def _vllm_ok():
    if importlib.util.find_spec("vllm") is None:
        return False, "vllm not installed"
    return True, ""


def _vllm_ctx():
    try:
        from vllm.config import VllmConfig, set_current_vllm_config
        return set_current_vllm_config(VllmConfig())
    except Exception:  # pragma: no cover - older/newer vLLM layouts
        return contextlib.nullcontext()


def _call_filtered(fn, **kwargs):
    params = inspect.signature(fn).parameters
    if "gating_output" in params and "gating_output" not in kwargs:
        kwargs["gating_output"] = None
    accepted = {k: v for k, v in kwargs.items() if k in params}
    return fn(**accepted)


@register
class VllmTritonBF16(Experts):
    name = "vllm_triton_bf16"
    weight_format = "bf16"
    priority = 500
    auto_select = False
    max_tokens = 1 << 16

    @classmethod
    def supported_arch(cls):
        return _ARCHS

    @classmethod
    def supported_dtypes(cls):
        return frozenset({torch.bfloat16, torch.float16})

    @classmethod
    def is_available(cls):
        return _vllm_ok()

    def prepare(self, weights: MoEWeights, device):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        self._fn = fused_experts
        self.w13 = weights.w13.to(device).contiguous()
        self.w2 = weights.w2.to(device).contiguous()
        self._ctx = _vllm_ctx()
        self._ctx.__enter__()

    def forward(self, x, topk_ids, topk_weights):
        return self._fn(x, self.w13, self.w2, topk_weights, topk_ids)


@register
class VllmMarlinW4A16(Experts):
    name = "vllm_marlin_w4a16"
    weight_format = "w4a16"
    priority = 500
    auto_select = False
    max_tokens = 1 << 16

    @classmethod
    def supported_arch(cls):
        return _ARCHS

    @classmethod
    def supported_dtypes(cls):
        return frozenset({torch.bfloat16, torch.float16})

    @classmethod
    def is_available(cls):
        return _vllm_ok()

    def prepare(self, weights: MoEWeights, device):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_moe_permute_scales,
        )
        from vllm.scalar_type import scalar_types
        try:
            from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
                fused_marlin_moe,
            )
        except ImportError:
            from vllm.model_executor.layers.fused_moe.fused_marlin_moe import (
                fused_marlin_moe,
            )
        q = weights.quant
        assert q.group_size == 128
        E, N, H = weights.E, weights.N, weights.H
        self._fn = fused_marlin_moe
        self._qtype = scalar_types.uint4b8.id

        def repack(qint, size_k, size_n):
            qw = pack_gptq(qint).to(device)
            params = inspect.signature(ops.gptq_marlin_moe_repack).parameters
            if "perm" in params:
                perm = torch.empty((E, 0), dtype=torch.int32, device=device)
                return ops.gptq_marlin_moe_repack(qw, perm, size_k, size_n, 4)
            return ops.gptq_marlin_moe_repack(qw, size_k, size_n, 4)

        self.w1 = repack(q.q13, H, 2 * N)
        self.w2 = repack(q.q2, N, H)
        self.s1 = marlin_moe_permute_scales(gptq_scales(q.s13).to(device), H, 2 * N, 128)
        self.s2 = marlin_moe_permute_scales(gptq_scales(q.s2).to(device), N, H, 128)
        self._ctx = _vllm_ctx()
        self._ctx.__enter__()

    def forward(self, x, topk_ids, topk_weights):
        return _call_filtered(
            self._fn, hidden_states=x, w1=self.w1, w2=self.w2, bias1=None, bias2=None,
            w1_scale=self.s1, w2_scale=self.s2, topk_weights=topk_weights.float(),
            topk_ids=topk_ids, quant_type_id=self._qtype,
            global_num_experts=self.w1.shape[0])
