from __future__ import annotations

from dataclasses import dataclass

MAX_M = 64


@dataclass(frozen=True)
class GemmCfg:
    block_w: int = 32
    block_k: int = 128
    num_warps: int = 4
    num_stages: int = 3


@dataclass(frozen=True)
class MoECfg:
    fc1: GemmCfg = GemmCfg()
    fc2: GemmCfg = GemmCfg()
    combine_block_h: int = 256
    combine_warps: int = 4
    fold_routing: bool = False

    def to_dict(self):
        return {"fc1": vars(self.fc1), "fc2": vars(self.fc2),
                "combine_block_h": self.combine_block_h,
                "combine_warps": self.combine_warps,
                "fold_routing": self.fold_routing}

    @staticmethod
    def from_dict(d):
        return MoECfg(GemmCfg(**d["fc1"]), GemmCfg(**d["fc2"]),
                      d.get("combine_block_h", 256), d.get("combine_warps", 4),
                      bool(d.get("fold_routing", False)))
