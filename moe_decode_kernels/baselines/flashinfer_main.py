"""Four-bit MoE backends of FlashInfer main on SM80, as baselines.

Both need a FlashInfer newer than 0.7.6.post1 (main after PR #9959). They are kept apart from
`flashinfer_moe.py` so the installed FlashInfer is never asked for them.

- `flashinfer_frost_mxint4_w4a16`: Frost low-latency, signed INT4 weights with BF16 scales per 32
  K values. It is given exactly our integers and scales: each nibble u (= q + 8) becomes the
  two's-complement nibble of q, and each group-128 scale is repeated over its four K32 groups. The
  dequantized weights are bitwise those of our format; the scales take 4x the bytes.
- `flashinfer_sm80_nvfp4_w4a16`: the SM8x FP4 W4A16 kernel (`csrc/w4a16_moe_sm80.cu`). NVFP4 is a
  different format (E2M1 values, E4M3 scales per 16, an FP32 scale per expert matrix), so its
  weights are FlashInfer's own quantization of the BF16 checkpoint, not our integers. Speed
  reference only: its output is checked against its own dequantized weights
  (`dense_reference`), not against ours.

`set_tile(tactic)` selects a FlashInfer tactic; None is the library's untuned default.
"""
from __future__ import annotations

import importlib.util

import torch

from ..backend.base import Experts, MoEWeights
from ..backend.registry import register

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _has(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def _fi_main_ok():
    if not _has("flashinfer"):
        return False, "flashinfer not installed"
    if not _has("flashinfer.fused_moe.w4a16_moe_sm80"):
        return False, "this FlashInfer has no SM8x four-bit MoE (needs main after PR #9959)"
    return True, ""


def pack_signed_k(u: torch.Tensor) -> torch.Tensor:
    """uint4b8 values u [..., K] (one per byte) -> uint8 [..., K/2] of signed nibbles q = u - 8,
    the even K value in the low nibble."""
    s = (u.to(torch.uint8) ^ 8) & 15
    return (s[..., 0::2] | (s[..., 1::2] << 4)).contiguous()


def up_gate(t: torch.Tensor, N: int) -> torch.Tensor:
    """Our FC1 rows are [gate; up]; FlashInfer's are [up; gate]."""
    return torch.cat([t[:, N:], t[:, :N]], dim=1).contiguous()


def nvfp4_quantize(w: torch.Tensor, device):
    """FlashInfer's NVFP4 quantization of [E, R, K] weights, one global scale per expert matrix
    (as in its SM80 tests): E2M1 codes uint8 [E, R, K/2], E4M3 scales as uint8 [E, R, K/16], and
    the dequantizing global scale FP32 [E]."""
    import flashinfer
    w = w.to(device, torch.bfloat16)
    gs = 448 * 6 / w.float().abs().amax((1, 2)).clamp_min(1e-12)
    c, s = zip(*(flashinfer.fp4_quantize(w[e], gs[e:e + 1], 16, is_sf_swizzled_layout=False)
                 for e in range(w.shape[0])))
    codes = torch.stack([v.view(torch.uint8) for v in c])
    sfs = torch.stack([v.view(torch.uint8).reshape(w.shape[1], -1) for v in s])
    return codes, sfs, (1 / gs).float().contiguous()


def nvfp4_dequant(codes, sfs, g, dtype=torch.float32):
    """The weights those codes and scales stand for: E2M1 value x E4M3 scale x global scale."""
    lut = torch.tensor(E2M1, device=codes.device)
    v = lut[torch.stack((codes & 15, codes >> 4), -1).flatten(-2).long()]
    s = sfs.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return (v * s * g.to(codes.device)[:, None, None]).to(dtype)


class _FiMain(Experts):
    weight_format = "w4a16"
    priority = 500
    auto_select = False

    @classmethod
    def supported_arch(cls):
        return frozenset({"sm80"})

    @classmethod
    def supported_dtypes(cls):
        return frozenset({torch.bfloat16})

    @classmethod
    def is_available(cls):
        return _fi_main_ok()

    tactic = None

    def set_tile(self, tile):
        self.tactic = None if tile is None else tuple(tile)


@register
class FlashInferFrostMxInt4(_FiMain):
    name = "flashinfer_frost_mxint4_w4a16"
    max_tokens = 8

    def prepare(self, weights: MoEWeights, device):
        import flashinfer.fused_moe as fm
        from flashinfer.fused_moe.api import RoutingInputMode
        from flashinfer.fused_moe.backends.frost_low_latency.runner import FrostLowLatencyRunner
        q, N = weights.quant, weights.N
        assert q.group_size == 128 and weights.top_k is not None
        rep = 128 // 32
        w1 = pack_signed_k(up_gate(q.q13, N)).to(device)
        w2 = pack_signed_k(q.q2).to(device)
        s1 = up_gate(q.s13, N).to(device, torch.bfloat16).repeat_interleave(rep, -1).contiguous()
        s2 = q.s2.to(device, torch.bfloat16).repeat_interleave(rep, -1).contiguous()
        view = fm.FrostLowLatencyConfig.prepare_mxint4_weight_only_weights(
            w1, s1, w2, s2, activation=fm.SwiGLU())
        self.pack = fm.MoEWeightPack()
        self.pack.prepare_for("frost_low_latency", view)
        cfg = fm.MoEConfig(
            fm.RoutingConfig(weights.E, weights.top_k),
            fm.QuantConfig(weight=fm.QuantFormat.MXINT4, activation=fm.QuantFormat.BF16),
            fm.ExpertConfig(N), activation=fm.SwiGLU(),
            backend=fm.BackendOptions((fm.FrostLowLatencyConfig(max_num_tokens=8),)))
        self.runner = FrostLowLatencyRunner(cfg, torch.device(device))
        self.runner.check_support()
        self.runner.build()
        self._fm, self._mode, self._packed = fm, RoutingInputMode.UnpackedPrecomputed, {}

    def _inputs(self, x, ids, w):
        k = (x.data_ptr(), ids.data_ptr(), w.data_ptr(), x.shape[0])
        if k not in self._packed:
            act = self._fm.MoEActivationPack(x, None, ids, w, routing_input_mode=self._mode)
            self._packed[k] = self.runner.pack_inputs(act, self.pack)
        return self._packed[k]

    def tactics(self, x, ids, w):
        return [tuple(t) for t in self.runner.get_valid_tactics(self._inputs(x, ids, w), None)]

    def forward(self, x, topk_ids, topk_weights):
        inputs = self._inputs(x, topk_ids, topk_weights)
        return self.runner.forward(inputs, -1 if self.tactic is None else self.tactic)


@register
class FlashInferSm80Nvfp4(_FiMain):
    name = "flashinfer_sm80_nvfp4_w4a16"
    max_tokens = 256

    def prepare(self, weights: MoEWeights, device):
        import flashinfer.fused_moe as fm
        from flashinfer.fused_moe.prepare import W4A16_SM80_TACTICS
        assert weights.w13 is not None, "needs the BF16 weights: NVFP4 is quantized from them"
        N, E = weights.N, weights.E
        self.N, self.H, self.E = N, weights.H, E
        codes, sfs, gscale = {}, {}, {}
        for name, w in (("w1", up_gate(weights.w13, N)), ("w2", weights.w2)):
            codes[name], sfs[name], gscale[name] = nvfp4_quantize(w, device)
        f8 = torch.float8_e4m3fn
        rec = fm.prepare_sm80_nvfp4_weights(
            codes["w1"], sfs["w1"].view(f8), gscale["w1"], codes["w2"], sfs["w2"].view(f8),
            gscale["w2"], activation_type=fm.ActivationType.Swiglu, num_local_experts=E,
            hidden_size=self.H, intermediate_size=N)
        self.r1, self.r2 = rec["w1"], rec["w2"]
        self.a1, self.a2 = gscale["w1"], gscale["w2"]
        self._codes, self._sfs = codes, sfs  # for dense_reference; freed by drop_reference()
        self.all_tactics = [tuple(t) for t in W4A16_SM80_TACTICS]

    def dense_reference(self):
        """This backend's own weights, dequantized, as FP32 (w13 [gate; up], w2)."""
        w1 = nvfp4_dequant(self._codes["w1"], self._sfs["w1"], self.a1)
        w2 = nvfp4_dequant(self._codes["w2"], self._sfs["w2"], self.a2)
        return up_gate(w1, self.N), w2

    def drop_reference(self):
        self._codes = self._sfs = None

    def tactics(self, x, ids, w):
        return self.all_tactics

    def forward(self, x, topk_ids, topk_weights):
        from flashinfer.fused_moe.w4a16_moe_sm80 import _sm80_moe
        out = x.new_empty(x.shape[0], self.H)
        inputs = [x, topk_ids, topk_weights, self.r1, self.a1, self.r2, self.a2, out]
        _sm80_moe(inputs, self.N, True, 8192, self.tactic)
        return out
