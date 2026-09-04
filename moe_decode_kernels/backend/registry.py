from __future__ import annotations

import torch

from ..utils import arch_of  # noqa: F401

from .base import Experts

_REGISTRY: dict[str, type[Experts]] = {}


def register(cls: type[Experts]) -> type[Experts]:
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"duplicate backend name {cls.name!r}")
    _REGISTRY[cls.name] = cls
    return cls


def get(name: str) -> type[Experts]:
    _ensure_builtin()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown backend {name!r}; known: {sorted(_REGISTRY)}") from None


def names() -> list[str]:
    _ensure_builtin()
    return sorted(_REGISTRY)


def select(device, dtype: torch.dtype, fmt: str, M: int,
           allow: list[str] | None = None) -> type[Experts]:
    _ensure_builtin()
    arch = arch_of(device)
    rejected = []
    for cls in sorted(_REGISTRY.values(), key=lambda c: (c.priority, c.name)):
        if allow is not None and cls.name not in allow:
            continue
        if allow is None and not cls.auto_select:
            continue
        if not cls.supports(arch, dtype, fmt, M):
            rejected.append(f"{cls.name}: unsupported ({arch}, {dtype}, {fmt}, M={M})")
            continue
        ok, why = cls.is_available()
        if not ok:
            rejected.append(f"{cls.name}: unavailable ({why})")
            continue
        return cls
    raise RuntimeError("no backend for request:\n  " + "\n  ".join(rejected))


def _ensure_builtin():
    from . import builtin  # noqa: F401  (registers on import)
    from .. import baselines  # noqa: F401  (adapters; import is dependency-free)
