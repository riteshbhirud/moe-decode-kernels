from __future__ import annotations

import triton
import triton.language as tl

from moe_decode_kernels.kernels.moe_triton import _slot_meta


@triton.jit
def _fc1_ablate(w_ptr, s_ptr, out_ptr, ids_ptr, P, E, N_OUT, K,
                stride_we, stride_wn, stride_se, stride_sn,
                DEQUANT: tl.constexpr, RESHAPE: tl.constexpr,
                GROUP: tl.constexpr, T_PAD: tl.constexpr,
                BLOCK_W: tl.constexpr, BLOCK_K: tl.constexpr, K_GROUPS: tl.constexpr,
                BLOCK_P: tl.constexpr, BLOCK_E: tl.constexpr):
    # Same grid, routing prologue, K loop, weight loads and masks as _gemm_kernel with
    # FC1=True, W4=True, FOLD=True.
    pid_s = tl.program_id(0)
    pid_w = tl.program_id(1)
    e32, pairs, live = _slot_meta(ids_ptr, P, E, pid_s, T_PAD, BLOCK_P, BLOCK_E)
    if live == 0:
        return
    e = e32.to(tl.int64)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = offs_w < N_OUT
    # The sinks are elementwise, so no reduction runs inside the loop: integer adds of the packed
    # words, or xor of the converted BF16 bit patterns. A sum over K there would cost more than
    # the dot it stands in for.
    # RESHAPE=False converts each nibble in the layout the words were loaded in. RESHAPE=True
    # builds the [W, K] tile as the kernel does; with no dot to set the layout, Triton then adds a
    # convert_layout per weight load that the kernel does not have.
    if DEQUANT:
        if RESHAPE:
            acc = tl.zeros([BLOCK_W, BLOCK_K], dtype=tl.int16)
            acc_u = tl.zeros([BLOCK_W, BLOCK_K], dtype=tl.int16)
        else:
            acc = tl.zeros([BLOCK_W, BLOCK_K // 8], dtype=tl.int16)
            acc_u = tl.zeros([BLOCK_W, BLOCK_K // 8], dtype=tl.int16)
        acc_s = tl.zeros([BLOCK_W], dtype=tl.float32)
        acc_su = tl.zeros([BLOCK_W], dtype=tl.float32)
    else:
        acc = tl.zeros([BLOCK_W, BLOCK_K // 8], dtype=tl.int32)
        acc_u = tl.zeros([BLOCK_W, BLOCK_K // 8], dtype=tl.int32)
    shifts = tl.arange(0, 8) * 4
    for kb in range(0, K, BLOCK_K * K_GROUPS):
        for kg in tl.static_range(K_GROUPS):
            k0 = kb + kg * BLOCK_K
            offs_kw = k0 // 8 + tl.arange(0, BLOCK_K // 8)
            base = w_ptr + e * stride_we + offs_w[:, None] * stride_wn + offs_kw[None, :]
            wg = tl.load(base, mask=wmask[:, None], other=0)
            wu = tl.load(base + N_OUT * stride_wn, mask=wmask[:, None], other=0)
            if DEQUANT:
                sbase = s_ptr + e * stride_se + offs_w * stride_sn + k0 // GROUP
                sg = tl.load(sbase, mask=wmask, other=0.0)
                su = tl.load(sbase + N_OUT * stride_sn, mask=wmask, other=0.0)
                if RESHAPE:
                    qg = (wg[:, :, None] >> shifts[None, None, :]) & 0xF
                    qg = tl.reshape(qg, (BLOCK_W, BLOCK_K)) - 8
                    qu = (wu[:, :, None] >> shifts[None, None, :]) & 0xF
                    qu = tl.reshape(qu, (BLOCK_W, BLOCK_K)) - 8
                    acc ^= qg.to(tl.bfloat16).to(tl.int16, bitcast=True)
                    acc_u ^= qu.to(tl.bfloat16).to(tl.int16, bitcast=True)
                else:
                    for i in tl.static_range(8):
                        qg = ((wg >> (4 * i)) & 0xF) - 8
                        qu = ((wu >> (4 * i)) & 0xF) - 8
                        acc ^= qg.to(tl.bfloat16).to(tl.int16, bitcast=True)
                        acc_u ^= qu.to(tl.bfloat16).to(tl.int16, bitcast=True)
                acc_s += sg.to(tl.float32)
                acc_su += su.to(tl.float32)
            else:
                acc += wg
                acc_u += wu
    optr = out_ptr + pid_s * 2 * N_OUT + offs_w
    if DEQUANT:
        bits = tl.sum(acc.to(tl.int32), axis=1).to(tl.float32)
        bits_u = tl.sum(acc_u.to(tl.int32), axis=1).to(tl.float32)
        tl.store(optr, bits + acc_s, mask=wmask)
        tl.store(optr + N_OUT, bits_u + acc_su, mask=wmask)
    else:
        tl.store(optr, tl.sum(acc, axis=1), mask=wmask)
        tl.store(optr + N_OUT, tl.sum(acc_u, axis=1), mask=wmask)
