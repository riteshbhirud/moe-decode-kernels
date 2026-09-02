from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
HAS_TRITON = importlib.util.find_spec("triton") is not None
HAS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if HAS_CUDA and not INTERPRET else "cpu")
CAN_RUN_TRITON = HAS_TRITON and (INTERPRET or HAS_CUDA)

needs_triton = pytest.mark.skipif(
    not CAN_RUN_TRITON, reason="needs triton plus a CUDA GPU or TRITON_INTERPRET=1")
needs_gpu = pytest.mark.skipif(
    not (HAS_CUDA and HAS_TRITON and not INTERPRET), reason="needs a CUDA GPU (no interpreter)")

DTYPES = [torch.float32, torch.float16] + ([torch.bfloat16] if DEVICE.type == "cuda" else [])

TOL = {
    torch.float32: dict(rel=2e-5 if INTERPRET else 2e-4, atol=1e-5),
    torch.float16: dict(rel=2e-3, atol=2e-3),
    torch.bfloat16: dict(rel=1.2e-2, atol=1.5e-2),
}


def assert_close(out: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype, what=""):
    o, r = out.float().cpu(), ref.float().cpu()
    assert torch.isfinite(o).all(), f"{what}: non-finite output"
    t = TOL[dtype]
    denom = r.norm().clamp_min(1e-12)
    rel = ((o - r).norm() / denom).item()
    scale = r.abs().max().clamp_min(1e-6).item()
    max_abs = (o - r).abs().max().item()
    assert rel <= t["rel"], f"{what}: rel err {rel:.3e} > {t['rel']:.1e}"
    assert max_abs <= t["atol"] + 4 * t["rel"] * scale, (
        f"{what}: max abs err {max_abs:.3e} (scale {scale:.3e})")


@pytest.fixture
def device():
    return DEVICE
