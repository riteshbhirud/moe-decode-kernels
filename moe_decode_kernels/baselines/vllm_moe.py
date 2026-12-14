from __future__ import annotations

import functools
import importlib.util
import inspect

import torch

from ..backend.base import Experts, MoEWeights
from ..backend.registry import register
from ..ref.quant import gptq_scales, pack_gptq, pack_kmajor

_ARCHS = frozenset({"sm80", "sm86", "sm89", "sm90"})


def _vllm_ok():
    if importlib.util.find_spec("vllm") is None:
        return False, "vllm not installed"
    return True, ""


@functools.cache
def _enter_vllm():
    """Set vLLM's global config and forward context once, for the life of the process.

    A context per layer is not safe: these are generators, so collecting an old layer would reset
    the globals under the layers made after it.
    """
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    cfg = VllmConfig()
    ctxs = [set_current_vllm_config(cfg), set_forward_context(None, cfg)]
    for c in ctxs:
        c.__enter__()
    return ctxs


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
        _enter_vllm()

    def forward(self, x, topk_ids, topk_weights):
        return self._fn(x, self.w13, self.w2, topk_weights, topk_ids)


@register
class VllmMarlinW4A16(Experts):
    tile = None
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
        self._fn, self.N = fused_marlin_moe, N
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
        _enter_vllm()

    def set_tile(self, tile):
        """None for vLLM's own choices, or {"block_m", "fc1", "fc2"}.

        fc1 and fc2 are (thread_k, thread_n, blocks_per_sm) for vLLM's Marlin op, which vLLM
        itself always leaves at (-1, -1, -1): automatic. The op rejects tiles it has no kernel for.
        """
        if tile is not None:
            from vllm.model_executor.layers.quantization.utils.marlin_utils import (
                MARLIN_MAX_BLOCKS_PER_SM)
            if max(tile["fc1"][2], tile["fc2"][2]) > MARLIN_MAX_BLOCKS_PER_SM:
                # The op does not check this; it would run past the lock table and can hang.
                raise ValueError(f"blocks_per_sm is limited to {MARLIN_MAX_BLOCKS_PER_SM}")
        self.tile = tile

    def _forward_tile(self, x, topk_ids, topk_weights, tile):
        """vLLM's fused_marlin_moe with the block size and the GEMM tiles given."""
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.fused_moe.activation import (
            ApplyMoEActivationConfig, MoEActivation, apply_moe_activation)
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size)
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            get_marlin_workspace)
        from vllm.scalar_type import scalar_types
        (M, H), k, bm = x.shape, topk_ids.shape[1], tile["block_m"]
        E, N, dev = self.w1.shape[0], self.N, x.device
        al = moe_align_block_size(topk_ids, bm, E, None, ignore_invalid_experts=True)[:3]
        ws, P = get_marlin_workspace(dev), M * k

        def gemm(a, w, s, n_out, n_in, size_m, top_k, mul, t):
            out = torch.empty(P, n_out, dtype=x.dtype, device=dev)
            return ops.moe_wna16_marlin_gemm(
                a, out, w, None, s, None, None, ws, *al, topk_weights, moe_block_size=bm,
                top_k=top_k, mul_topk_weights=mul, b_q_type=scalar_types.uint4b8, size_m=size_m,
                size_n=n_out, size_k=n_in, use_atomic_add=False, use_fp32_reduce=True,
                is_zp_float=False, thread_k=t[0], thread_n=t[1], blocks_per_sm=t[2])

        gate_up = gemm(x, self.w1, self.s1, 2 * N, H, M, k, False, tile["fc1"])
        inter = torch.empty(P, N, dtype=x.dtype, device=dev)
        apply_moe_activation(MoEActivation.SILU, inter, gate_up,
                             activation_config=ApplyMoEActivationConfig())
        y = gemm(inter, self.w2, self.s2, H, N, P, 1, True, tile["fc2"])
        return torch.sum(y.view(M, k, H), dim=1, out=torch.empty_like(x))

    def forward(self, x, topk_ids, topk_weights):
        if self.tile is not None:
            return self._forward_tile(x, topk_ids, topk_weights.float(), self.tile)
        return _call_filtered(
            self._fn, hidden_states=x, w1=self.w1, w2=self.w2, bias1=None, bias2=None,
            w1_scale=self.s1, w2_scale=self.s2, topk_weights=topk_weights.float(),
            topk_ids=topk_ids, quant_type_id=self._qtype,
            global_num_experts=self.w1.shape[0])


@register
class VllmHummingW4A16(Experts):
    """vLLM's HummingIndexedExperts with its own weight conversion and tile heuristics.

    The humming package is the installed one; put another build first on PYTHONPATH to test it.
    """
    name = "vllm_humming_w4a16"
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
        if importlib.util.find_spec("humming") is None:
            return False, "humming-kernels not installed"
        return _vllm_ok()

    def prepare(self, weights: MoEWeights, device):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
        )
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            HummingIndexedExperts,
        )
        from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
            _MoeWNA16HummingWeightSchema,
        )
        from vllm.model_executor.layers.quantization.utils.humming.moe import (
            convert_to_humming_moe_kernel_format,
            get_humming_moe_quant_config,
        )
        from vllm.utils.humming import HummingInputSchema
        q = weights.quant
        if weights.top_k is None:
            raise ValueError("the Humming baseline needs top_k at prepare time")
        self.device = device = torch.device(device)
        self._act = MoEActivation.SILU
        _enter_vllm()
        mc = FusedMoEConfig(
            num_experts=weights.E, experts_per_token=weights.top_k, hidden_dim=weights.H,
            intermediate_size=weights.N, num_local_experts=weights.E,
            num_logical_experts=weights.E, activation=self._act,
            device=torch.device("cuda", torch.cuda.current_device()), routing_method="greedy",
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(), in_dtype=q.s13.dtype)
        layer = torch.nn.Module()
        layer.moe_config, layer.params_dtype = mc, q.s13.dtype
        layer.layer_name, layer.group_size = "experts", q.group_size
        for name, qint, s in (("w13", q.q13, q.s13), ("w2", q.q2, q.s2)):
            # Names and layout of vLLM's MoeWNA16 format: rows first, scales per row and group.
            for key, v in (("qweight", pack_kmajor(qint)), ("scales", s.contiguous())):
                # A copy: vLLM's conversion below may write to these in place.
                layer.register_parameter(f"{name}_{key}", torch.nn.Parameter(
                    v.to(device, copy=True), requires_grad=False))
        convert_to_humming_moe_kernel_format(
            layer, weight_schema=_MoeWNA16HummingWeightSchema(4, q.group_size, False),
            input_schema=HummingInputSchema())
        self.layer, self.E = layer, weights.E
        self.ex = HummingIndexedExperts(mc, get_humming_moe_quant_config(layer))
        self._stock = {"w13": self.ex.w13_tuning_config, "w2": self.ex.w2_tuning_config}
        try:
            from humming.ops import get_stream_k_locks_numel
        except ImportError:
            pass
        else:  # newer builds need more locks than vLLM 0.35.0 allocates
            self.ex.locks = torch.zeros(get_stream_k_locks_numel(device), dtype=torch.int32,
                                        device=device)

    def set_tile(self, tile):
        """None for the package's heuristics, or {"fc1": config, "fc2": config}: one Humming tuning
        config per GEMM, used for every M."""
        import json
        for name, key in (("w13", "fc1"), ("w2", "fc2")):
            cfg = self._stock[name] if tile is None else [(0, 1 << 30, tile[key])]
            setattr(self.ex, f"{name}_tuning_config", cfg)
            setattr(self.ex, f"{name}_tuning_config_str", json.dumps(cfg))

    def stock_tile(self, pairs):
        """The tile the package's heuristics pick for this many (token, expert) pairs."""
        return {key: next(c for lo, hi, c in self._stock[name] if lo < pairs <= hi)
                for name, key in (("w13", "fc1"), ("w2", "fc2"))}

    def _workspaces(self, M, k):
        a, b, _ = self.ex._workspace_shapes(M, k, self._act)
        return [torch.empty(n, dtype=self.ex.moe_config.in_dtype, device=self.device)
                for n in (a, b)]

    def fc1(self, x, topk_ids):
        """Routing, gate/up GEMM and SwiGLU exactly as apply() runs them: [M * k, N]."""
        ex, (M, k) = self.ex, topk_ids.shape
        buf = ex.prepare_buffers(*self._workspaces(M, k), M, k, self._act)
        kw, _, _ = ex.prepare_humming_moe_kwargs(topk_ids, None, None)
        self.fc1_gemm(x, buf["gate_up_output"], kw)
        return ex.process_input("w2", inputs=buf["gate_up_output"],
                                quanted_input=buf["quanted_down_input"],
                                activation=self._act)[0]

    def fc1_gemm(self, x, out, kwargs):
        return self.ex.humming_forward("w13", inputs=x, weight=self.layer.w13_weight,
                                       input_scale=None, outputs=out, **kwargs)

    def forward(self, x, topk_ids, topk_weights):
        out = torch.empty_like(x)
        w13, w2 = self._workspaces(*topk_ids.shape)
        self.ex.apply(
            output=out, hidden_states=x, w1=self.layer.w13_weight, w2=self.layer.w2_weight,
            topk_weights=topk_weights.float(), topk_ids=topk_ids, activation=self._act,
            global_num_experts=self.E, expert_map=None, a1q_scale=None, a2_scale=None,
            workspace13=w13, workspace2=w2, expert_tokens_meta=None,
            apply_router_weight_on_input=False)
        return out
