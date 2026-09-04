from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import torch

from ..ref.quant import QuantizedMoEWeights


@dataclass
class MoEWeights:
    fmt: str
    E: int
    N: int
    H: int
    w13: torch.Tensor | None = None
    w2: torch.Tensor | None = None
    quant: QuantizedMoEWeights | None = None
    top_k: int | None = None

    @staticmethod
    def from_dense(w13: torch.Tensor, w2: torch.Tensor, top_k=None) -> "MoEWeights":
        E, two_n, H = w13.shape
        return MoEWeights("bf16", E, two_n // 2, H, w13=w13, w2=w2, top_k=top_k)

    @staticmethod
    def from_quant(q: QuantizedMoEWeights, w13=None, w2=None, top_k=None) -> "MoEWeights":
        E, two_n, H = q.q13.shape
        return MoEWeights("w4a16", E, two_n // 2, H, w13=w13, w2=w2, quant=q, top_k=top_k)

    def dense(self, dtype=None):
        if self.fmt == "bf16":
            return self.w13, self.w2
        return self.quant.dequant(dtype or torch.float32)


class Experts(ABC):
    name: ClassVar[str]
    weight_format: ClassVar[str]
    priority: ClassVar[int] = 100
    max_tokens: ClassVar[int] = 64
    auto_select: ClassVar[bool] = True

    @classmethod
    @abstractmethod
    def supported_arch(cls) -> frozenset[str]:
        pass

    @classmethod
    @abstractmethod
    def supported_dtypes(cls) -> frozenset[torch.dtype]:
        pass

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        return True, ""

    @classmethod
    def supports(cls, arch: str, dtype: torch.dtype, fmt: str, M: int) -> bool:
        return (fmt == cls.weight_format and arch in cls.supported_arch()
                and dtype in cls.supported_dtypes() and 1 <= M <= cls.max_tokens)

    @abstractmethod
    def prepare(self, weights: MoEWeights, device: torch.device) -> None:
        pass

    def warmup(self, x: torch.Tensor, topk_ids: torch.Tensor,
               topk_weights: torch.Tensor) -> None:
        self.forward(x, topk_ids, topk_weights)

    @abstractmethod
    def forward(self, x: torch.Tensor, topk_ids: torch.Tensor,
                topk_weights: torch.Tensor) -> torch.Tensor:
        pass
