# Design

Every point below cites the file that implements it. Byte counts are computed from the shapes; no measured numbers appear here (see [gpu-runs.md](gpu-runs.md)).

## 1. Problem: MoE decode is memory-bound

**What one decode step reads.** A routed MoE layer with E experts, hidden size H, expert intermediate size N and top-k routing sends each of the M tokens in a step to k experts.
- Each expert has `w13 [2N, H]` (gate and up) and `w2 [H, N]`, which is 3·N·H weights.
- A step must read every *distinct* routed expert once. At decode, M is 1–32, so each expert sees one or a few tokens, and the arithmetic per weight byte is about 2·(tokens per expert) FLOP.
- Time is therefore bounded by `bytes / HBM bandwidth`, not by MMA throughput. `analytic/roofline.py` computes this bound.

**Weight bytes per expert** for the two target shapes (`moe_decode_kernels/ref/moe_ref.py`, `SHAPES`):

| Shape | Weights per expert | BF16 | INT4 g128 (+ BF16 scales) | Weight bytes at M=1 (k experts), BF16 / INT4 |
|---|---:|---:|---:|---:|
| E64 N1408 H2048 k6 (DeepSeek-V2-Lite) | 8,650,752 | 17.30 MB | 4.46 MB | 103.8 MB / 26.8 MB |
| E128 N768 H2048 k8 | 4,718,592 | 9.44 MB | 2.43 MB | 75.5 MB / 19.5 MB |

- **BF16** costs 2 bytes per weight.
- **INT4 g128** costs 0.5 bytes per weight plus one 2-byte scale per 128 weights, which is 0.516 bytes per weight: 3.88× fewer bytes (`per_expert_bytes` in `bench/bench_moe.py`).

## 2. Why token-major grouped GEMM pads at small M

vLLM's SM80 path (`fused_moe.py` at commit 6711d47d) puts **tokens on the MMA M axis**:
- `moe_align_block_size` pads each expert's token list up to `BLOCK_SIZE_M`, which is 16 for M ≤ 32 in `get_default_config`.
- With 1–2 tokens per expert, 14–15 of every 16 MMA rows are padding.
- The alignment and the separate `silu_and_mul` and `moe_sum` steps are extra launches.
- When `M·k·4 ≤ E`, the "naive" block assignment skips alignment but reads an expert's weights once per (token, expert) pair rather than once per expert.

## 3. Weight-major layout

This project uses the **weight-major** mapping described in [MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding](https://arxiv.org/abs/2609.04244): **weight rows sit on the MMA M axis and the step's tokens on N** (`_gemm_kernel` in `moe_decode_kernels/kernels/moe_triton.py`).
- Each program computes `tl.dot(W[BLOCK_W, BLOCK_K], Xᵀ[BLOCK_K, T_PAD])`.
- The grid is `(min(E, M·k), ⌈N_out / BLOCK_W⌉)`: one program per (active-expert slot, block of weight rows).
- All of an expert's tokens share a single pass over its weights, so **each routed expert is read exactly once per step**, whatever the overlap between tokens.
- `T_PAD = max(16, next_pow2(M))`, because Triton's `tl.dot` needs N ≥ 16. The Ampere `mma.sync` m16n8k16 instruction allows N = 8; see [future-work.md](future-work.md).

**Launches.** There are four:
1. **Routing metadata** (`_route_kernel`, one program). It compacts the active experts in ascending id order and builds each expert's ascending (token, slot) list with prefix sums. Every store writes a unique address.
2. **FC1.**
3. **FC2.**
4. **Combine.**

**Routing inside FC1/FC2 instead** (set `MoECfg.fold_routing` or `MOE_DECODE_FOLD_ROUTING=1`; benchmarked as backends `triton_decode_*_fold`).
- Each FC1/FC2 program recomputes its own slot's expert and token list from `topk_ids` (`_slot_meta`), in the same order. That removes launch 1, and output must be bitwise identical to the four-launch path (`tests/experimental/test_routing_fold.py` checks this).
- The cost is redundant routing work in every program. Autotuning picks the faster variant per M-bucket.

## 4. Fused SwiGLU in FC1

- **One program, both halves.** An FC1 program loads gate rows `[w·BLOCK_W, …)` and the matching up rows `+N` of `w13` into two fp32 accumulators.
- **Epilogue.** It computes `h = g · sigmoid(g) · u` and stores `h` in the activation dtype to `inter[P, N]`.
- **Effect.** There is no separate activation kernel, and no `[P, 2N]` round trip (`moe_triton.py`, `FC1` branch).

## 5. Fixed-order fp32 combine

- **FC2** writes one fp32 row per (token, slot) pair to `y[P, H]`.
- **Combine** (`_combine_kernel`) computes `out[t] = Σ_s w[t,s] · y[t·k+s]` in fp32, over s = 0..k−1 in a fixed order (`tl.static_range`). Ids outside `[0, E)`, such as expert-parallel −1, contribute zero.

**Why:**
- There are no atomics, and the reduction order never depends on routing or scheduling, so results are designed to be **bitwise reproducible** (`test_determinism_and_graphs.py` checks this).
- fp32 accumulation avoids a bf16 rounding per added expert.
- The extra traffic is 2·M·k·H·4 bytes: for the E64 shape at M=1 that is 98 KB, against 26.8 MB of INT4 weights.

## 6. INT4 format

The format is symmetric INT4, group size 128 along K, BF16 scales, no act-order (`moe_decode_kernels/ref/quant.py`).
- **Scale:** `s = absmax(group) / 7`, rounded to BF16 *before* use; all-zero groups get `s = 1`.
- **Stored value:** `q = clamp(round(w / s), −8, 7) + 8`. This is GPTQ's `uint4b8` encoding, as named in vLLM's `scalar_types`.

**Marlin gets the same integers and scales; only packing differs.**
- `pack_kmajor` stores `[…, N, K/8]` int32 words (nibble j of word i is k = 8i + j), so each program reads contiguous K.
- `pack_gptq` is its exact transpose, the GPTQ `qweight` layout `[…, K/8, N]`. vLLM's production `gptq_marlin_moe_repack` consumes it, with scales prepared by `gptq_scales` and `marlin_moe_permute_scales` (`moe_decode_kernels/baselines/vllm_moe.py`).
- A test asserts the two packings are transposes of each other (`test_ref_and_quant.py`).

**In the kernel** (`_wtile`):
- Nibbles are unpacked, centred by subtracting 8, and converted *exactly* to the activation dtype; integers in [−8, 7] are exact in BF16.
- The fp32 partial of each `BLOCK_K` chunk is multiplied by the row's group scale. `BLOCK_K` must divide 128, which `moe_forward` checks.

**Validation** uses round-to-nearest quantization of real DeepSeek-V2-Lite layer-1 routed experts, fetched by `scripts/fetch_expert_weights.py` (`test_real_weights_and_marlin.py`).

## 7. Experts interface and registry

- **`Experts`** (`moe_decode_kernels/backend/base.py`) declares `supported_arch`, `supported_dtypes`, `supports(arch, dtype, fmt, M)`, `is_available`, `prepare`, `warmup` and `forward(x, topk_ids, topk_weights)`.
- **`select()`** (`registry.py`) returns the lowest-priority-value backend that supports the request. Baselines and the routing-in-GEMM variants are explicit-only.

**Registered backends:**
- `triton_decode_{bf16,w4a16}` and their `_fold` variants (`builtin.py`).
- The fp32 reference, `torch_ref_*`.
- Baseline adapters (`moe_decode_kernels/baselines/`):
  - vLLM Triton `fused_experts`.
  - vLLM `fused_marlin_moe`.
  - FlashInfer Frost low-latency, `FrostLowLatencyConfig(max_num_tokens=8)`.
  - FlashInfer cuDNN grouped GEMM BF16.
- FlashInfer expects `[up, gate]` order, so its adapters swap the halves.

## 8. Custom ops and CUDA-graph safety

**Custom ops.** `torch.ops.moe_decode_kernels.moe_bf16` and `torch.ops.moe_decode_kernels.moe_w4a16` are `torch.library.custom_op`s with fake implementations (`moe_decode_kernels/backend/ops.py`). Tests run them through `opcheck` and `torch.compile(fullgraph=True)`.

**Graph safety.** The forward path is capture-safe:
- grids depend only on M, E and the tile sizes;
- routing metadata is built on device;
- programs for inactive slots return early;
- there is no host synchronization.

So one captured CUDA graph is meant to serve every routing. `test_determinism_and_graphs.py` and `test_routing_fold.py` check this on GPU by replaying a captured graph with routing that changes between replays.

## 9. Autotune config cache

- **Where configs live.** `moe_decode_kernels/kernels/configs.py` keeps one JSON file per `(arch, format, E, N, H)`, holding one `MoECfg` per M-bucket (powers of two up to 64). Each entry has FC1/FC2 `block_w`, `block_k`, `num_warps`, `num_stages`, the combine tile, and `fold_routing`. `MOE_DECODE_CONFIG_DIR` overrides the location.
- **Fallback.** Untuned shapes use a heuristic: `block_w` 16 for M ≤ 2, else 32.
- **Search.** `bench/autotune.py` does coordinate descent per bucket: FC1 tiles, then FC2 tiles, then the routing-in-GEMM toggle. Every candidate is checked for correctness and timed with the benchmark's timing method.

## 10. Measurement and gates

**Method** (`bench/common.py`, `time_graph`). One method is used for every backend:
- R consecutive calls on R distinct weight copies are captured in one CUDA graph. R is chosen so that more than 4× L2 is touched between reuses.
- L2 is flushed (a write of 2× L2) before each timed replay.
- CUDA events bracket each replay. Results report median, p10 and p90 per call.
- A correctness check (relative L2 error ≤ 2e-2 against the fp32 reference) must pass before a row is timed.
- Bandwidth is reported against `bench/copy_bw.py`'s measured copy bandwidth.

**Gates** (`bench/gates.py`, evaluated only from result JSON):

| Gate | Test | Why |
|---|---|---|
| G0 | W4A16 beats Marlin at M = 1, 2, 4, 8, 16 on both shapes (cold L2, random routing, median, ≥ 2 % margin; a tie fails) | The W4A16 kernel is the main contribution; if it does not beat the production SM80 W4A16 path at decode, stop and report |
| G1 | FlashInfer Frost FMA reaches ≥ 85 % of measured bandwidth at M ≤ 8 | If so, a new BF16 kernel adds little at M ≤ 8 and its claim narrows to M = 9–32 |
| G2 | vLLM Triton reaches ≥ 80 % at M = 1 under CUDA graphs | Tests whether there is headroom over `fused_moe` at single-token decode |
| G3 | Marlin MoE runs without errors on A100 | The G0 baseline must itself be sound |
