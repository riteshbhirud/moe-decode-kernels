from __future__ import annotations

import importlib.util
import inspect

import torch

from ..backend.base import Experts, MoEWeights
from ..backend.registry import register

PATCH_MARKER = "MOE_DECODE_EXTRA_SM80_SHAPES"


def _fi_ok():
    if importlib.util.find_spec("flashinfer") is None:
        return False, "flashinfer not installed"
    return True, ""


def frost_patched() -> bool:
    try:
        from flashinfer.fused_moe.backends.frost_low_latency import runner
        return PATCH_MARKER in inspect.getsource(runner)
    except Exception:
        return False


class _FlashInferMoE(Experts):
    weight_format = "bf16"
    priority = 500
    auto_select = False

    @classmethod
    def supported_dtypes(cls):
        return frozenset({torch.bfloat16})

    @classmethod
    def is_available(cls):
        return _fi_ok()

    def _backend_cfg(self):
        raise NotImplementedError

    def _prepare_view(self, w1_up_gate, w2, weights, device):
        raise NotImplementedError

    def prepare(self, weights: MoEWeights, device):
        import flashinfer.fused_moe as fm
        assert weights.top_k is not None, "MoEWeights.top_k is required"
        N = weights.N
        w1 = torch.cat([weights.w13[:, N:], weights.w13[:, :N]], dim=1)
        w1 = w1.to(device).contiguous()
        w2 = weights.w2.to(device).contiguous()
        self._fm = fm
        self.pack = fm.MoEWeightPack()
        self.pack.prepare_for(self.view_name, self._prepare_view(w1, w2, weights, device))
        cfg = fm.MoEConfig(
            routing=fm.RoutingConfig(num_experts=weights.E, top_k=weights.top_k),
            quant=fm.QuantConfig(weight=fm.QuantFormat.BF16, activation=fm.QuantFormat.BF16),
            experts=fm.ExpertConfig(intermediate_size=N),
            activation=fm.SwiGLU(),
            backend=fm.BackendOptions((self._backend_cfg(),)),
        )
        self.layer = fm.MoELayer(cfg)

    def warmup(self, x, topk_ids, topk_weights):
        from flashinfer import autotune
        with autotune(True):
            self.forward(x, topk_ids, topk_weights)
        self.forward(x, topk_ids, topk_weights)

    def forward(self, x, topk_ids, topk_weights):
        act = self._fm.MoEActivationPack(x, None, topk_ids, topk_weights)
        return self.layer(act, self.pack)


@register
class FlashInferFrostBF16(_FlashInferMoE):
    name = "flashinfer_frost_bf16"
    view_name = "frost_low_latency"
    max_tokens = 8

    @classmethod
    def supported_arch(cls):
        return frozenset({"sm80", "sm90", "sm100", "sm103", "sm120"})

    def _backend_cfg(self):
        return self._fm.FrostLowLatencyConfig(max_num_tokens=8)

    def _prepare_view(self, w1, w2, weights, device):
        return self._fm.FrostLowLatencyConfig.prepare_bf16_weights(
            w1, w2, activation=self._fm.SwiGLU())


@register
class FlashInferCudnnBF16(_FlashInferMoE):
    name = "flashinfer_cudnn_bf16"
    view_name = "cudnn_grouped_gemm_bf16"
    max_tokens = 1 << 16

    @classmethod
    def supported_arch(cls):
        return frozenset({"sm80", "sm86", "sm89", "sm90", "sm100", "sm120"})

    def _backend_cfg(self):
        return self._fm.CudnnGroupedGemmBf16Config()

    def _prepare_view(self, w1, w2, weights, device):
        return self._fm.CudnnGroupedGemmBf16Config.prepare_weights(
            w1, w2, num_local_experts=weights.E, hidden_size=weights.H,
            intermediate_size=weights.N, activation=self._fm.SwiGLU(), device=device)
