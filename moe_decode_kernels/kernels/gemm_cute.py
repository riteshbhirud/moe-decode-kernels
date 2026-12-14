"""W4A16 expert GEMMs in CuTe DSL for SM80. Experimental.

Nothing selects these kernels by default. They need nvidia-cutlass-dsl, which is not a declared
dependency of this package, so import this module only where it is used.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.arch.nvvm_wrappers import inline_ptx
from cutlass.memory import SmemAllocator

GROUP = 128
MAX_PAIRS = 256
# Record layout (experimental): one record per 16 rows x one scale group of 128 K values, holding
# the two 512-byte k64 blocks of codes (pack_mma order) and then the 16 BF16 scales, interleaved
# rows (0, 8), (1, 9), ... so that lane group g reads its two rows' scales as one 32-bit word.
REC_BYTES = 2 * 512 + 32
SLOT_BYTES = 4 * 512  # cp.async ring: one scale group of codes for one warp (2 row blocks x 2 k64)
# Weights reach the MMA as 16 + q (the nibble OR-ed into the top mantissa bits of 16.0). The stored
# value is q - 8, so the MMA result is too large by 24 * sum_k x. A third MMA chain whose A operand
# is the constant -24 computes that correction in the accumulator's own layout.
BASE16 = 0x41804180
NEG24 = 0xC1C0C1C0
I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32


@dataclass(frozen=True)
class CuteCfg:
    warps: int = 2   # per CTA; each warp computes 32 rows (FC1: 16 of gate and 16 of up)
    ahead: int = 4   # scale groups of weights loaded ahead of the MMA
    tokens: int = 1  # tokens per pass: 1, 2, 4 or 8. An expert with more tokens takes more passes
    cp_async: bool = False  # experimental: codes go global -> shared by cp.async, `ahead` groups
                            # in flight in a per-warp ring of ahead + 1 slots, instead of registers


# Cold-L2 tile search on A100 80GB, bench/tune_cute.py: (E, N, H, k) -> {M: tile}
TUNED_FC1: dict[tuple, dict[int, CuteCfg]] = {
    # M=1: cp.async, tuned on real layers (job 3484192); 13% faster than the register-ring tile on
    # held-out steps (job 3494341). Other M and the E128 shape keep the register ring.
    (64, 1408, 2048, 6): {1: CuteCfg(1, 2, 1, True), 2: CuteCfg(4, 2, 2), 4: CuteCfg(1, 4, 4),
                          8: CuteCfg(4, 1, 4), 16: CuteCfg(2, 4, 4)},
    (128, 768, 2048, 8): {1: CuteCfg(4, 6, 1), 2: CuteCfg(1, 4, 2), 4: CuteCfg(1, 1, 2),
                          8: CuteCfg(4, 4, 4), 16: CuteCfg(4, 4, 4)},
}
TUNED_FC2: dict[tuple, dict[int, CuteCfg]] = {
    (64, 1408, 2048, 6): {1: CuteCfg(1, 2, 1, True), 2: CuteCfg(1, 4, 2), 4: CuteCfg(4, 1, 4),
                          8: CuteCfg(1, 1, 4), 16: CuteCfg(4, 2, 4)},
    (128, 768, 2048, 8): {1: CuteCfg(1, 4, 1), 2: CuteCfg(4, 1, 2), 4: CuteCfg(1, 1, 4),
                          8: CuteCfg(1, 1, 4), 16: CuteCfg(4, 2, 4)},
}


def default_cfg(M: int) -> CuteCfg:
    return CuteCfg(tokens=1 if M == 1 else 2 if M == 2 else 4)


def get_cfg(table, E, N, H, k, M) -> CuteCfg:
    tuned = table.get((E, N, H, k), {})
    return next((tuned[m] for m in sorted(tuned) if M <= m), None) or default_cfg(M)


def _op(code, out=(), args=()):
    return inline_ptx(code, write_only_types=list(out), read_only_args=list(args))


def _ld16(addr):
    return _op("ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", [I32] * 4, [addr])


def _ld4(addr):
    return _op("ld.global.b32 {$w0}, [{$r0}];", [I32], [addr])


def _lds16(addr):
    return _op("ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", [I32] * 4, [addr])


def _cp16(dst, src):
    _op("cp.async.cg.shared.global [{$r0}], [{$r1}], 16;", args=[dst, src])


def _commit():
    _op("cp.async.commit_group;")


def _wait(n: int):
    _op(f"cp.async.wait_group {n};")


def _ldmatrix_x4(addr):
    return _op("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
               [I32] * 4, [addr])


def _mma(acc, a, b):
    return _op("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, "
               "{{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, {{$r6}, {$r7}, {$r8}, {$r9}};",
               [F32] * 4, [*a, *b, *acc])


def _const_reg(bits, dtype=I32):
    """A constant held in a register: mma takes no immediates, and LLVM would fold a plain one."""
    return _op(f"mov.b32 {{$w0}}, 0x{bits:08x};", [dtype])


def _unpack(word):
    """One INT4 word to the four A registers, two BF16 values (16 + q) in each."""
    return [(((word >> (4 * r)) & 0x000F000F) << 3) | BASE16 for r in range(4)]


def _bf16_at(words, i):
    """BF16 element i of a list of 32-bit words, as Float32."""
    w = words[i // 2]
    bits = (w << 16) if i % 2 == 0 else (w & (0xFFFF0000 - (1 << 32)))
    return _op("mov.b32 {$w0}, {$r0};", [F32], [bits])


def _st_bf16(addr, v):
    _op("{ .reg .b16 t; cvt.rn.bf16.f32 t, {$r1}; st.global.b16 [{$r0}], t; }", args=[addr, v])


def _popc(w):
    return _op("popc.b32 {$w0}, {$r0};", [I32], [w])


def _nth_bit(words, n):
    """Index of the n-th set bit of a bitmap; -1 if it has fewer. Branch-free."""
    sel, rem, pos, found = I32(0), n, I32(-1), I32(0)
    for j, w in enumerate(words):
        c = _popc(w)
        here = (found == 0) & (rem < c)
        sel = cutlass.select_(here, w, sel)
        pos = cutlass.select_(here, I32(32 * j), pos)
        rem = cutlass.select_((found == 0) & (rem >= c), rem - c, rem)
        found = cutlass.select_(here, I32(1), found)
    off = I32(0)
    for width in (16, 8, 4, 2, 1):
        c = _popc(sel & ((1 << width) - 1))
        up = rem >= c
        rem = cutlass.select_(up, rem - c, rem)
        sel = cutlass.select_(up, sel >> width, sel)
        off = cutlass.select_(up, off + width, off)
    return cutlass.select_(found == 1, pos + off, I32(-1))


@cute.jit
def _copy_row(valid: cutlass.Boolean, src: I64, dst: I32):
    if valid:
        v = _ld16(src)
        _op("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", args=[dst, *v])


@cute.jit
def _store_fc1(valid: cutlass.Boolean, dst: I64, gate0: F32, up0: F32, gate8: F32, up8: F32):
    if valid:
        _st_bf16(dst, gate0 / (F32(1.0) + cute.exp(-gate0)) * up0)
        _st_bf16(dst + 16, gate8 / (F32(1.0) + cute.exp(-gate8)) * up8)


@cute.jit
def _store_fc2(valid: cutlass.Boolean, dst: I64, a0: F32, a8: F32, b0: F32, b8: F32):
    if valid:
        _op("st.global.f32 [{$r0}], {$r1}; st.global.f32 [{$r0}+32], {$r2}; "
            "st.global.f32 [{$r0}+64], {$r3}; st.global.f32 [{$r0}+96], {$r4};",
            args=[dst, a0, a8, b0, b8])


class _Gemm:
    """For each routed (token, expert) pair, weights[expert] (R rows, K columns) times one row of a.

    FC1: R = 2N (gate rows, then up rows), a = x, output [P, N] BF16 = silu(gate) * up.
    FC2: R = H, a = the FC1 output (one row per pair), output [P, H] FP32.
    """

    def __init__(self, fc1: bool, E, R, K, k, P, cfg: CuteCfg, record: bool = False):
        self.fc1, self.E, self.R, self.K, self.k, self.P, self.cfg = fc1, E, R, K, k, P, cfg
        self.record = record
        self.ahead = min(cfg.ahead, K // GROUP)

    @cute.kernel
    def kernel(self, x: I64, w: I64, s: I64, out: I64, ids: I64):
        tid = cute.arch.thread_idx()[0]
        slot, cta_w = cute.arch.block_idx()[0], cute.arch.block_idx()[1]
        smem = SmemAllocator()
        sx = smem.allocate(self.cfg.tokens * self.K * 2, 16).toint()
        ring = None
        if cutlass.const_expr(self.cfg.cp_async):  # a trace-time choice, not a runtime branch
            ring = smem.allocate(self.cfg.warps * (self.ahead + 1) * SLOT_BYTES, 16).toint()
        e, pairs_at, count = self._route(ids, slot, tid, smem)
        for first in range(0, count, self.cfg.tokens):
            self._body(x, w, s, out, sx, ring, I64(e), pairs_at(first), count - first, tid,
                       cta_w * self.cfg.warps + tid // 32)

    @staticmethod
    def _nwords(n):
        return (n + 31) // 32

    # The methods below are plain Python, not cute.jit: their loops run at trace time, so the K
    # loop is fully unrolled.
    def _route(self, ids, slot, tid, smem):
        """Expert of this slot, a function giving the pairs of one pass, and its pair count."""
        if self.P == self.k:
            e, pair = self._route_one(ids, slot)
            return e, lambda first: [pair], cutlass.select_(e >= 0, I32(1), I32(0))
        bits = smem.allocate(4 * (self._nwords(self.E) + self._nwords(self.P)), 16).toint()
        e, mask, count = self._route_many(ids, slot, tid, bits)
        return e, lambda first: [_nth_bit(mask, first + t)
                                 for t in range(self.cfg.tokens)], count

    def _route_one(self, ids, slot):
        """One token: the slot-th smallest valid id. The ids of one token are distinct."""
        pid = [_op("ld.global.b32 {$w0}, [{$r0}];", [I32], [ids + 4 * p]) for p in range(self.k)]
        one, zero = I32(1), I32(0)
        e, pair = I32(-1), zero
        for p in range(self.k):
            rank = zero
            for o in range(self.k):
                if o != p:
                    rank = rank + cutlass.select_((pid[o] >= 0) & (pid[o] < pid[p]), one, zero)
            hit = (pid[p] >= 0) & (pid[p] < self.E) & (rank == slot)
            e = cutlass.select_(hit, pid[p], e)
            pair = cutlass.select_(hit, I32(p), pair)
        return e, pair

    def _route_many(self, ids, slot, tid, bits):
        """The slot-th distinct valid expert, the bitmap of its pairs, and how many it has."""
        nthr, P = 32 * self.cfg.warps, self.P
        ne, npw = self._nwords(self.E), self._nwords(P)
        zero = I32(0)

        def set_bit(base, idx, on):
            word = cutlass.select_(on, idx >> 5, zero)
            val = cutlass.select_(on, I32(1) << (idx & 31), zero)
            _op("{ .reg .b32 t; atom.shared.or.b32 t, [{$r0}], {$r1}; }", args=[base + word * 4, val])

        def read(base, n):
            return [_op("ld.shared.b32 {$w0}, [{$r0}];", [I32], [base + 4 * j]) for j in range(n)]

        for j in range(-(-(ne + npw) // nthr)):
            at = tid + j * nthr
            at = cutlass.select_(at < ne + npw, at, zero)
            _op("st.shared.b32 [{$r0}], {$r1};", args=[bits + at * 4, zero])
        mine = []
        for j in range(-(-P // nthr)):
            p = tid + j * nthr
            inside = p < P
            e = _op("ld.global.b32 {$w0}, [{$r0}];", [I32],
                    [ids + I64(cutlass.select_(inside, p, zero)) * 4])
            mine.append((p, e, inside & (e >= 0) & (e < self.E)))
        cute.arch.sync_threads()
        for _, e, ok in mine:
            set_bit(bits, e, ok)
        cute.arch.sync_threads()
        expert = _nth_bit(read(bits, ne), slot)
        for p, e, ok in mine:
            set_bit(bits + 4 * ne, p, ok & (e == expert))
        cute.arch.sync_threads()
        mask = read(bits + 4 * ne, npw)
        count = zero
        for m in mask:
            count = count + _popc(m)
        return expert, mask, count

    def _a_rows(self, pairs):
        """Row of the input matrix each pair reads."""
        return [p // self.k for p in pairs] if self.fc1 else pairs

    def _row_blocks(self, rb):
        """The two 16-row blocks of the weight matrix a warp computes."""
        if self.fc1:
            return I64(rb), I64(rb) + self.R // 32
        return I64(rb) * 2, I64(rb) * 2 + 1

    def _body(self, x, w, s, out, sx, ring_smem, e, pairs, count, tid, rb):
        K, cfg = self.K, self.cfg
        nthr, kb_bytes, groups = 32 * cfg.warps, 512, K // GROUP
        lane = tid % 32
        g, q = lane // 4, lane % 4
        rows = self._row_blocks(rb)
        ahead = self.ahead
        if self.record:
            rec = [w + (e * (self.R // 16) + b) * (groups * REC_BYTES) for b in rows]

            def src(m, i, j):
                return rec[m] + i * REC_BYTES + j * kb_bytes + I64(lane) * 16

            def load_scale(i):
                return [_ld4(r + i * REC_BYTES + 2 * kb_bytes + I64(g) * 4) for r in rec]
        else:
            wbase = [w + ((e * (self.R // 16) + b) * (K // 64)) * kb_bytes + I64(lane) * 16
                     for b in rows]
            sgroups = -(-groups // 8) * 8

            def src(m, i, j):
                return wbase[m] + (2 * i + j) * kb_bytes

            def load_scales(part):
                return [_ld16(s + (e * self.R + b * 16 + g + 8 * hi) * (2 * sgroups)
                              + 16 * part) for b in rows for hi in range(2)]

        if cfg.cp_async:
            # Each lane copies its own 16-byte pieces and reads back only those, so the
            # cp.async group wait is enough; no barrier. Slot i % (ahead + 1) holds group i: the
            # slot written while group i is consumed is the one group i - 1 was read from.
            slots = ahead + 1
            mine = ring_smem + (tid // 32) * (slots * SLOT_BYTES) + lane * 16

            def at(i, m, j):
                return mine + (i % slots) * SLOT_BYTES + (2 * m + j) * kb_bytes

            def issue(i):
                if i < groups:
                    for m in range(2):
                        for j in range(2):
                            _cp16(at(i, m, j), src(m, i, j))
                _commit()   # empty groups past the end keep the wait count uniform

            def take(i):
                _wait(ahead)
                return [[_lds16(at(i, m, j)) for j in range(2)] for m in range(2)]

            for i in range(ahead):
                issue(i)
        else:
            def load_group(i):
                return [[_ld16(src(m, i, j)) for j in range(2)] for m in range(2)]

            ring = [load_group(i) for i in range(ahead)]
        if self.record:
            sring = [load_scale(i) for i in range(ahead)]
        else:
            scales = load_scales(0)

        # x goes to shared memory once, for ldmatrix. Rows past the last token stay unwritten; the
        # columns they feed are never stored. A clamped index copies the last 16 bytes twice.
        n16 = K * 2 // 16
        cute.arch.sync_threads()
        for t, row in enumerate(self._a_rows(pairs)):
            for j in range(-(-n16 // nthr)):
                at_ = tid + j * nthr
                at_ = cutlass.select_(at_ < n16, at_, I32(n16 - 1))
                _copy_row(t < count, x + (I64(row) * n16 + at_) * 16, sx + (t * n16 + at_) * 16)
        cute.arch.sync_threads()

        zero, neg24 = _const_reg(0, F32), _const_reg(NEG24)
        total = [[zero] * 4 for _ in range(2)]
        # Lane l of each ldmatrix octet addresses row l: token l, or token 0 if there are fewer.
        tok = lane % 8
        row_at = sx + cutlass.select_(tok < cfg.tokens, tok, I32(0)) * (K * 2) + (lane // 8) * 16
        for i in range(groups):
            if self.record:
                if i + ahead < groups:
                    sring.append(load_scale(i + ahead))
                sw = sring.pop(0)
            elif i and i % 8 == 0:
                scales = load_scales(i // 8)
            if cfg.cp_async:
                issue(i + ahead)
                words = take(i)
            else:
                if i + ahead < groups:
                    ring.append(load_group(i + ahead))
                words = ring.pop(0)
            acc = [[zero] * 4 for _ in range(3)]
            for k32 in range(GROUP // 32):
                b = _ldmatrix_x4(row_at + (i * GROUP + k32 * 32) * 2)
                for h in range(2):
                    k16 = 2 * k32 + h
                    breg = b[2 * h:2 * h + 2]
                    for m in range(2):
                        acc[m] = _mma(acc[m], _unpack(words[m][k16 // 4][k16 % 4]), breg)
                    acc[2] = _mma(acc[2], [neg24] * 4, breg)
            for m in range(2):
                for c in range(4):
                    if self.record:
                        sc = _bf16_at([sw[m]], c // 2)
                    else:
                        sc = _bf16_at(scales[2 * m + c // 2], i % 8)
                    total[m][c] = total[m][c] + sc * (acc[m][c] + acc[2][c])
        self._emit(out, pairs, count, total, rb, g, q)

    def _my_pairs(self, pairs, count, q):
        """The two tokens (columns 2q, 2q + 1) whose results this lane holds."""
        for c in range(2):
            col, pair = 2 * q + c, pairs[0]
            for t in range(1, len(pairs)):
                pair = cutlass.select_(col == t, pairs[t], pair)
            if c < len(pairs):
                yield c, (col < count) & (col < len(pairs)), pair

    def _emit(self, out, pairs, count, total, rb, g, q):
        u, v = total
        for c, valid, pair in self._my_pairs(pairs, count, q):
            if self.fc1:
                dst = out + (I64(pair) * (self.R // 2) + I64(rb) * 16 + g) * 2
                _store_fc1(valid, dst, u[c], v[c], u[2 + c], v[2 + c])
            else:
                dst = out + (I64(pair) * self.R + I64(rb) * 32 + g) * 4
                _store_fc2(valid, dst, u[c], u[2 + c], v[c], v[2 + c])

    @cute.jit
    def host(self, x: I64, w: I64, s: I64, out: I64, ids: I64, stream):
        self.kernel(x, w, s, out, ids).launch(
            grid=(min(self.E, self.P), self.R // (32 * self.cfg.warps), 1),
            block=(32 * self.cfg.warps, 1, 1), stream=stream)


@functools.cache
def _compile(fc1, E, R, K, k, M, cfg: CuteCfg, options=(), record=False):
    if K % GROUP or R % (32 * cfg.warps) or cfg.tokens not in (1, 2, 4, 8):
        raise ValueError(f"unsupported K={K}, rows={R} for {cfg}")
    if not 1 <= M * k <= MAX_PAIRS:
        raise ValueError(f"{M * k} (token, expert) pairs, the kernel supports {MAX_PAIRS}")
    if M == 1 and cfg.tokens != 1:
        raise ValueError("one token needs tokens=1")
    gemm = _Gemm(fc1, E, R, K, k, M * k, cfg, record)
    return cute.compile[(cute.GPUArch("sm_80"), *options)](
        gemm.host, *[0] * 5, cuda_driver.CUstream(0))


def compile_fc1(E, N, H, k, M, cfg: CuteCfg, options=(), record=False):
    return _compile(True, E, 2 * N, H, k, M, cfg, options, record)


def compile_fc2(E, N, H, k, M, cfg: CuteCfg, options=(), record=False):
    return _compile(False, E, H, N, k, M, cfg, options, record)


def _check_tensors(a, w_mma, s, ids, E, rows, K):
    """s None: w_mma is in the record layout (quant.pack_record), scales included."""
    if s is None:
        s = a
        if w_mma.shape != (E, rows // 16, K // GROUP, REC_BYTES // 4):
            raise ValueError("input and record shapes do not match")
    elif (w_mma.shape != (E, rows // 16, K // 64, 32, 4)
            or s.shape != (E, rows, -(-K // GROUP // 8) * 8)):
        raise ValueError("input, weight and scale shapes do not match")
    if not (a.dtype == s.dtype == torch.bfloat16 and w_mma.dtype == ids.dtype == torch.int32):
        raise TypeError("expected BF16 inputs and scales, int32 weights and ids")
    if not all(t.is_contiguous() for t in (a, w_mma, s, ids)):
        raise ValueError("inputs must be contiguous")
    if any(t.data_ptr() % 16 for t in (a, w_mma, s)):
        raise ValueError("inputs must be 16-byte aligned")


def _launch(fn, a, w, s, out, ids):
    fn(a.data_ptr(), w.data_ptr(), (w if s is None else s).data_ptr(), out.data_ptr(),
       ids.data_ptr(),
       cuda_driver.CUstream(torch.cuda.current_stream(a.device).cuda_stream))
    return out


def fc1_forward(x, w13, s13, ids, *, cfg: CuteCfg | None = None, out=None):
    """x [M, H] BF16, w13 and s13 from quant.pack_mma and quant.pack_scales_mma, ids [M, k].
    Or w13 from quant.pack_record and s13 None.

    Returns [M * k, N] BF16, the FC1 output of each routed (token, expert) pair. Rows of invalid
    ids are not written, as in the Triton kernel.
    """
    (M, H), (M2, k), (E, rb, *_) = x.shape, ids.shape, w13.shape
    N, record = rb * 8, s13 is None
    _check_tensors(x, w13, s13, ids, E, 2 * N, H)
    if M2 != M:
        raise ValueError("ids must be [M, k]")
    cfg = cfg or get_cfg(TUNED_FC1, E, N, H, k, M)
    if out is None:
        out = torch.empty(M * k, N, dtype=x.dtype, device=x.device)
    return _launch(compile_fc1(E, N, H, k, M, cfg, record=record), x, w13, s13, out, ids)


def fc2_forward(inter, w2, s2, ids, *, cfg: CuteCfg | None = None, out=None):
    """inter [M * k, N] BF16, w2 and s2 packed like FC1. Returns [M * k, H] FP32 per pair."""
    (P, N), (M, k), (E, rb, *_) = inter.shape, ids.shape, w2.shape
    H, record = rb * 16, s2 is None
    _check_tensors(inter, w2, s2, ids, E, H, N)
    if P != M * k:
        raise ValueError("inter must have one row per (token, expert) pair")
    cfg = cfg or get_cfg(TUNED_FC2, E, N, H, k, M)
    if out is None:
        out = torch.empty(P, H, dtype=torch.float32, device=inter.device)
    return _launch(compile_fc2(E, N, H, k, M, cfg, record=record), inter, w2, s2, out, ids)


def moe_forward(x, w13, s13, w2, s2, topk_ids, topk_weights, *, fc1=None, fc2=None):
    """The whole W4A16 layer: FC1 and FC2 here, the top-k combine from moe_triton."""
    import triton

    from .moe_triton import _combine_kernel
    ids = topk_ids.to(torch.int32).contiguous()
    (M, H), (_, k), E = x.shape, ids.shape, w13.shape[0]
    y = fc2_forward(fc1_forward(x, w13, s13, ids, cfg=fc1), w2, s2, ids, cfg=fc2)
    out = torch.empty_like(x)
    _combine_kernel[(M, triton.cdiv(H, 256))](
        y, ids.reshape(-1), topk_weights.contiguous(), out, H, E, y.stride(0), out.stride(0),
        TOPK=k, BLOCK_H=256, num_warps=4)
    return out
