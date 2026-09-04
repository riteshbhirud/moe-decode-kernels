from __future__ import annotations

import torch
from torch.library import custom_op


def _fwd():
    from ..kernels.moe_triton import moe_forward
    return moe_forward


@custom_op("moe_decode_kernels::moe_bf16", mutates_args=())
def moe_bf16(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor,
             topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    return _fwd()(x, w13, w2, topk_ids, topk_weights)


@moe_bf16.register_fake
def _(x, w13, w2, topk_ids, topk_weights):
    return torch.empty_like(x)


@custom_op("moe_decode_kernels::moe_w4a16", mutates_args=())
def moe_w4a16(x: torch.Tensor, w13_q: torch.Tensor, w13_s: torch.Tensor,
              w2_q: torch.Tensor, w2_s: torch.Tensor, topk_ids: torch.Tensor,
              topk_weights: torch.Tensor, group_size: int) -> torch.Tensor:
    return _fwd()(x, w13_q, w2_q, topk_ids, topk_weights,
                         s13=w13_s, s2=w2_s, group_size=group_size)


@moe_w4a16.register_fake
def _(x, w13_q, w13_s, w2_q, w2_s, topk_ids, topk_weights, group_size):
    return torch.empty_like(x)
