from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .config_types import MAX_M, GemmCfg, MoECfg  # noqa: F401

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def t_pad(M: int) -> int:
    return max(16, triton.next_power_of_2(M))


@triton.jit
def _route_kernel(ids_ptr, active_ptr, pairs_ptr, nact_ptr,
                  E, P, MAX_SLOTS,
                  T_PAD: tl.constexpr, BLOCK_P: tl.constexpr,
                  BLOCK_E: tl.constexpr, BLOCK_INIT: tl.constexpr):
    for i0 in range(0, MAX_SLOTS * T_PAD, BLOCK_INIT):
        offs = i0 + tl.arange(0, BLOCK_INIT)
        tl.store(pairs_ptr + offs, tl.full([BLOCK_INIT], -1, tl.int32),
                 mask=offs < MAX_SLOTS * T_PAD)
    for i0 in range(0, MAX_SLOTS, BLOCK_INIT):
        offs = i0 + tl.arange(0, BLOCK_INIT)
        tl.store(active_ptr + offs, tl.full([BLOCK_INIT], -1, tl.int32),
                 mask=offs < MAX_SLOTS)
    tl.debug_barrier()

    offs_p = tl.arange(0, BLOCK_P)
    ids = tl.load(ids_ptr + offs_p, mask=offs_p < P, other=-1)
    base = tl.sum(tl.zeros([1], dtype=tl.int32), axis=0)
    for e0 in range(0, E, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        match = (ids[None, :] == offs_e[:, None]) & (offs_e[:, None] < E)
        mi = match.to(tl.int32)
        count = tl.sum(mi, axis=1)
        act = (count > 0).to(tl.int32)
        slot = base + tl.cumsum(act, axis=0) - 1
        pos = tl.cumsum(mi, axis=1) - 1
        tl.store(active_ptr + slot, offs_e.to(tl.int32),
                 mask=(act > 0) & (slot < MAX_SLOTS))
        dst = pairs_ptr + slot[:, None] * T_PAD + pos
        val = tl.zeros([BLOCK_E, BLOCK_P], dtype=tl.int32) + offs_p[None, :]
        tl.store(dst, val, mask=match & (pos < T_PAD) & (slot[:, None] < MAX_SLOTS))
        base += tl.sum(act, axis=0)
    tl.store(nact_ptr, base)


@triton.jit
def _slot_meta(ids_ptr, P, E, slot_j, T_PAD: tl.constexpr, BLOCK_P: tl.constexpr,
               BLOCK_E: tl.constexpr):
    offs_p = tl.arange(0, BLOCK_P)
    ids = tl.load(ids_ptr + offs_p, mask=offs_p < P, other=-1)
    zero = tl.sum(tl.zeros([1], dtype=tl.int32), axis=0)
    base = zero
    e_sel = zero
    found = zero
    for e0 in range(0, E, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        match = (ids[None, :] == offs_e[:, None]) & (offs_e[:, None] < E)
        act = (tl.sum(match.to(tl.int32), axis=1) > 0).to(tl.int32)
        slot = base + tl.cumsum(act, axis=0) - 1
        hit = (act > 0) & (slot == slot_j)
        e_sel += tl.sum(tl.where(hit, offs_e, 0), axis=0)
        found += tl.sum(hit.to(tl.int32), axis=0)
        base += tl.sum(act, axis=0)
    found_b = tl.zeros([BLOCK_P], dtype=tl.int32) + found
    m = (ids == e_sel) & (found_b > 0)
    pos = tl.cumsum(m.to(tl.int32), axis=0) - 1
    offs_t = tl.arange(0, T_PAD)
    sel = m[None, :] & (pos[None, :] == offs_t[:, None])
    has = tl.sum(sel.to(tl.int32), axis=1) > 0
    pidx = tl.sum(tl.where(sel, offs_p[None, :], 0), axis=1)
    return e_sel, tl.where(has, pidx, -1), found


@triton.jit
def _dot(a, b, DOT_F32: tl.constexpr, DOT_PRECISION: tl.constexpr):
    if DOT_F32:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")
    else:
        return tl.dot(a, b, input_precision=DOT_PRECISION)


@triton.jit
def _centred_weight(q, DTYPE: tl.constexpr):
    # q in 0..15, OR-ed into the mantissa of 128.0, reads back as 128 + q; subtracting 136 gives
    # q - 8 exactly. Small integers have zero low mantissa bits, so BF16 is the top half as is.
    f = ((q << 16) | 0x43000000).to(tl.float32, bitcast=True) - 136.0
    if DTYPE == tl.bfloat16:
        return (f.to(tl.int32, bitcast=True) >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True)
    else:
        return f.to(DTYPE)


@triton.jit
def _wtile(w_ptr, s_ptr, e, offs_w, wmask, k0, offs_k, kmask,
           stride_we, stride_wn, stride_wk, stride_se, stride_sn, stride_sg,
           xt, W4: tl.constexpr, GROUP: tl.constexpr, BLOCK_W: tl.constexpr,
           BLOCK_K: tl.constexpr, DOT_F32: tl.constexpr,
           DOT_PRECISION: tl.constexpr):
    if W4:
        offs_kw = k0 // 8 + tl.arange(0, BLOCK_K // 8)
        words = tl.load(w_ptr + e * stride_we + offs_w[:, None] * stride_wn
                        + offs_kw[None, :] * stride_wk,
                        mask=wmask[:, None], other=0)
        shifts = tl.arange(0, 8) * 4
        q = (words[:, :, None] >> shifts[None, None, :]) & 0xF
        w = _centred_weight(tl.reshape(q, (BLOCK_W, BLOCK_K)), xt.dtype)
        s = tl.load(s_ptr + e * stride_se + offs_w * stride_sn
                    + (k0 // GROUP) * stride_sg, mask=wmask, other=0.0)
        part = _dot(w, xt, DOT_F32, DOT_PRECISION)
        return part * s.to(tl.float32)[:, None]
    else:
        w = tl.load(w_ptr + e * stride_we + offs_w[:, None] * stride_wn
                    + offs_k[None, :] * stride_wk,
                    mask=wmask[:, None] & kmask[None, :], other=0.0)
        return _dot(w, xt, DOT_F32, DOT_PRECISION)


@triton.jit
def _gemm_kernel(a_ptr, w_ptr, s_ptr, out_ptr, active_ptr, pairs_ptr, nact_ptr,
                 ids_ptr, P, E, N_OUT, K, top_k,
                 stride_am, stride_we, stride_wn, stride_wk,
                 stride_se, stride_sn, stride_sg, stride_om,
                 FC1: tl.constexpr, W4: tl.constexpr, GROUP: tl.constexpr,
                 T_PAD: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_K: tl.constexpr,
                 DOT_F32: tl.constexpr, DOT_PRECISION: tl.constexpr,
                 FOLD: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_E: tl.constexpr,
                 K_GROUPS: tl.constexpr):
    # BLOCK_K is the K extent of one dot. K_GROUPS > 1 (W4 only) loads that many scale groups per
    # loop step; each group keeps its own dot and scale, so the arithmetic does not change.
    pid_s = tl.program_id(0)
    pid_w = tl.program_id(1)
    offs_t = tl.arange(0, T_PAD)
    if FOLD:
        e32, pairs, live = _slot_meta(ids_ptr, P, E, pid_s, T_PAD, BLOCK_P, BLOCK_E)
    else:
        live = (pid_s < tl.load(nact_ptr)).to(tl.int32)
        e32 = tl.load(active_ptr + pid_s)
        pairs = tl.load(pairs_ptr + pid_s * T_PAD + offs_t)
    if live == 0:
        return
    e = e32.to(tl.int64)
    tvalid = pairs >= 0
    if FC1:
        arow = tl.where(tvalid, pairs // top_k, 0).to(tl.int64)
    else:
        arow = tl.where(tvalid, pairs, 0).to(tl.int64)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = offs_w < N_OUT

    acc = tl.zeros([BLOCK_W, T_PAD], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_W, T_PAD], dtype=tl.float32)
    for kb in range(0, K, BLOCK_K * K_GROUPS):
        for kg in tl.static_range(K_GROUPS):
            k0 = kb + kg * BLOCK_K
            offs_k = k0 + tl.arange(0, BLOCK_K)
            kmask = offs_k < K
            if K_GROUPS > 1:
                # A block comparison: the interpreter gives a broadcast scalar comparison int32 data.
                wm = wmask & (tl.zeros([BLOCK_W], dtype=tl.int32) + k0 < K)
            else:
                wm = wmask
            xt = tl.load(a_ptr + arow[None, :] * stride_am + offs_k[:, None],
                         mask=kmask[:, None] & tvalid[None, :], other=0.0)
            acc += _wtile(w_ptr, s_ptr, e, offs_w, wm, k0, offs_k, kmask,
                          stride_we, stride_wn, stride_wk, stride_se, stride_sn,
                          stride_sg, xt, W4, GROUP, BLOCK_W, BLOCK_K, DOT_F32,
                          DOT_PRECISION)
            if FC1:
                acc_u += _wtile(w_ptr, s_ptr, e, offs_w + N_OUT, wm, k0, offs_k,
                                kmask, stride_we, stride_wn, stride_wk, stride_se,
                                stride_sn, stride_sg, xt, W4, GROUP, BLOCK_W,
                                BLOCK_K, DOT_F32, DOT_PRECISION)

    omask = wmask[:, None] & tvalid[None, :]
    optr = out_ptr + pairs.to(tl.int64)[None, :] * stride_om + offs_w[:, None]
    if FC1:
        h = acc / (1.0 + tl.exp(-acc)) * acc_u
        tl.store(optr, h.to(out_ptr.dtype.element_ty), mask=omask)
    else:
        tl.store(optr, acc, mask=omask)


@triton.jit
def _combine_kernel(y_ptr, ids_ptr, w_ptr, out_ptr, H, E,
                    stride_ym, stride_om,
                    TOPK: tl.constexpr, BLOCK_H: tl.constexpr):
    t = tl.program_id(0)
    offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = offs_h < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.static_range(TOPK):
        p = t * TOPK + s
        eid = tl.load(ids_ptr + p)
        eid_b = tl.zeros([BLOCK_H], dtype=tl.int32) + eid
        valid_b = (eid_b >= 0) & (eid_b < E)
        w = tl.load(w_ptr + p).to(tl.float32)
        y = tl.load(y_ptr + p.to(tl.int64) * stride_ym + offs_h,
                    mask=hmask & valid_b, other=0.0)
        acc += tl.where(valid_b, w * y, 0.0)
    tl.store(out_ptr + t.to(tl.int64) * stride_om + offs_h,
             acc.to(out_ptr.dtype.element_ty), mask=hmask)


def _dot_flags(dtype: torch.dtype):
    dot_f32 = INTERPRET and dtype == torch.bfloat16
    precision = "ieee" if dtype == torch.float32 else None
    return dot_f32, precision


def route(topk_ids: torch.Tensor, E: int, M: int, k: int):
    P = M * k
    max_slots = min(E, P)
    tp = t_pad(M)
    dev = topk_ids.device
    active = torch.empty(max_slots, dtype=torch.int32, device=dev)
    pairs = torch.empty(max_slots * tp, dtype=torch.int32, device=dev)
    nact = torch.empty(1, dtype=torch.int32, device=dev)
    ids = topk_ids.reshape(-1).to(torch.int32)
    _route_kernel[(1,)](ids, active, pairs, nact, E, P, max_slots,
                        T_PAD=tp, BLOCK_P=max(16, triton.next_power_of_2(P)),
                        BLOCK_E=min(64, triton.next_power_of_2(E)),
                        BLOCK_INIT=1024, num_warps=4)
    return active, pairs, nact, tp


def moe_forward(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor,
                topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                *, s13: torch.Tensor | None = None, s2: torch.Tensor | None = None,
                group_size: int = 128, cfg: MoECfg | None = None,
                out: torch.Tensor | None = None) -> torch.Tensor:
    w4 = s13 is not None
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    M, H = x.shape
    E = w13.shape[0]
    N = w13.shape[1] // 2
    k = topk_ids.shape[1]
    if M > MAX_M:
        raise ValueError(f"decode kernel supports M <= {MAX_M}, got {M}")
    if w4:
        assert s2 is not None
        assert w13.dtype == torch.int32 and w13.shape[2] * 8 == H
        assert w2.shape == (E, H, N // 8)
        assert H % group_size == 0 and N % group_size == 0
    else:
        assert w13.shape == (E, 2 * N, H) and w2.shape == (E, H, N)
        assert w13.dtype == x.dtype == w2.dtype
    assert x.is_contiguous() and w13.stride(-1) == 1 and w2.stride(-1) == 1
    if cfg is None:
        from .configs import get_config
        cfg = get_config(E, N, H, M, "w4a16" if w4 else "bf16", x.device)
    for g, K in ((cfg.fc1, H), (cfg.fc2, N)):
        if w4 and group_size % g.block_k and (g.block_k % group_size or g.block_k > K):
            raise ValueError("W4A16 needs block_k | group_size, or group_size | block_k <= K")

    P = M * k
    ids = topk_ids.reshape(-1).to(torch.int32)
    fold = cfg.fold_routing or os.environ.get("MOE_DECODE_FOLD_ROUTING", "0") == "1"
    tp = t_pad(M)
    max_slots = min(E, P)
    if fold:
        active = pairs = nact = ids
    else:
        active, pairs, nact, tp = route(ids, E, M, k)
    meta = dict(FOLD=fold, BLOCK_P=max(16, triton.next_power_of_2(P)),
                BLOCK_E=min(64, triton.next_power_of_2(E)))
    inter = torch.empty(P, N, dtype=x.dtype, device=x.device)
    y = torch.empty(P, H, dtype=torch.float32, device=x.device)
    if out is None:
        out = torch.empty(M, H, dtype=x.dtype, device=x.device)
    dot_f32, prec = _dot_flags(x.dtype)
    dummy = w13
    sa = s13 if w4 else dummy
    sb = s2 if w4 else dummy
    sst13 = s13.stride() if w4 else (0, 0, 0)
    sst2 = s2.stride() if w4 else (0, 0, 0)

    g = cfg.fc1
    kg = max(1, g.block_k // group_size) if w4 else 1
    _gemm_kernel[(max_slots, triton.cdiv(N, g.block_w))](
        x, w13, sa, inter, active, pairs, nact, ids, P, E, N, H, k,
        x.stride(0), *w13.stride(), *sst13, inter.stride(0),
        FC1=True, W4=w4, GROUP=group_size, T_PAD=tp, BLOCK_W=g.block_w,
        BLOCK_K=g.block_k // kg, K_GROUPS=kg, DOT_F32=dot_f32, DOT_PRECISION=prec, **meta,
        num_warps=g.num_warps, num_stages=g.num_stages)
    g = cfg.fc2
    kg = max(1, g.block_k // group_size) if w4 else 1
    _gemm_kernel[(max_slots, triton.cdiv(H, g.block_w))](
        inter, w2, sb, y, active, pairs, nact, ids, P, E, H, N, k,
        inter.stride(0), *w2.stride(), *sst2, y.stride(0),
        FC1=False, W4=w4, GROUP=group_size, T_PAD=tp, BLOCK_W=g.block_w,
        BLOCK_K=g.block_k // kg, K_GROUPS=kg, DOT_F32=dot_f32, DOT_PRECISION=prec, **meta,
        num_warps=g.num_warps, num_stages=g.num_stages)
    _combine_kernel[(M, triton.cdiv(H, cfg.combine_block_h))](
        y, ids, topk_weights, out, H, E, y.stride(0), out.stride(0),
        TOPK=k, BLOCK_H=cfg.combine_block_h, num_warps=cfg.combine_warps)
    return out
