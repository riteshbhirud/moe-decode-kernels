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
- **Stored value:** `u = clamp(round(w / s), −8, 7) + 8`. This is GPTQ's `uint4b8` encoding, as named in vLLM's `scalar_types`.

**Every backend gets the same integers and scales; only packing differs.**
- `pack_kmajor` stores `[…, N, K/8]` int32 words (nibble j of word i is k = 8i + j), so each Triton program reads contiguous K.
- `pack_gptq` is its exact transpose, the GPTQ `qweight` layout `[…, K/8, N]`. vLLM's production `gptq_marlin_moe_repack` consumes it, with scales prepared by `gptq_scales` and `marlin_moe_permute_scales` (`moe_decode_kernels/baselines/vllm_moe.py`). Humming is given the `pack_kmajor` words and the same scales in vLLM's MoeWNA16 layout, which `convert_to_humming_moe_kernel_format` converts.
- `pack_mma` is the CuTe kernel's layout, described below. `unpack_mma` inverts it.
- Tests check that `pack_gptq` is the transpose of `pack_kmajor`, that `pack_mma` round-trips and follows the m16n8k16 A-operand layout, and that `pack_scales_mma` pads rows to 16 bytes (`test_ref_and_quant.py`).

**Triton kernel** (`_wtile`):
- Nibbles are unpacked, centred by subtracting 8, and converted *exactly* to the activation dtype; integers in [−8, 7] are exact in BF16.
- The fp32 partial of each `BLOCK_K` chunk is multiplied by the row's group scale. `BLOCK_K` must divide 128, which `moe_forward` checks.

**CuTe kernel: offline permutation** (`pack_mma`, `_mma_order`):
- The weights are the A operand of `mma.sync.m16n8k16`: weight rows on M, tokens on N. In that instruction, lane l holds rows g and g + 8 and columns 2q, 2q + 1, 2q + 8 and 2q + 9 of each 16×16 block (g = l / 4, q = l mod 4), as two BF16 values in each of four registers.
- `pack_mma` reorders the nibbles offline so that one int32 word holds exactly the eight values of one lane for one 16×16 block: nibble r is the low half of register r, nibble r + 4 is the high half. The result has shape `[E, R/16, K/64, 32, 4]`. A lane's four words cover four consecutive 16-wide K blocks, so one 16-byte global load gives it the A operands for 64 K values.
- The packing has the same number of bytes as the other layouts. Changing it requires repacking the checkpoint, which is done once at load time (`CuteDecodeW4A16.prepare`).

**CuTe kernel: unpacking in registers** (`_unpack`, `BASE16`, `NEG24` in `moe_decode_kernels/kernels/gemm_cute.py`):
- `(word >> 4r) & 0x000F000F` isolates the two nibbles of register r in place. Shifting them left by 3 and OR-ing with `0x41804180` (two BF16 16.0) puts them in the top mantissa bits, which gives the BF16 values 16 + u = 24 + q exactly. That is at most two shifts, one AND and one OR per register, with no conversion instruction.
- The MMA therefore computes Σ(24 + q)·x instead of Σq·x. A third MMA chain per K step uses a constant A operand of −24 (`NEG24`) and the same activation operand, so the correction −24·Σx comes out in the accumulator's own layout. It is added before scaling.
- Scales are applied after the MMA, once per group of 128: `total += scale[row] · (acc + correction)`. The integers inside the MMA stay exact.
- `pack_scales_mma` pads each row of scales to a multiple of 8 so that one 16-byte load fetches the scales of eight groups. The padding (value 1.0) is loaded but never used, and is not counted in the byte figures of section 1.

**Validation** uses round-to-nearest quantization of real DeepSeek-V2-Lite routed experts, fetched by `scripts/fetch_expert_weights.py` (`test_real_weights_and_marlin.py`). Every backend is compared against the fp32 reference on the dequantized weights, not against BF16 weights.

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

## 9. Tile configuration, and what the measurements showed

### Triton config cache

- **Where configs live.** `moe_decode_kernels/kernels/configs.py` keeps one JSON file per `(arch, format, E, N, H)`, holding one `MoECfg` per M-bucket (powers of two up to 64). Each entry has FC1/FC2 `block_w`, `block_k`, `num_warps`, `num_stages`, the combine tile, and `fold_routing`. `MOE_DECODE_CONFIG_DIR` overrides the location.
- **Fallback.** Untuned shapes use a heuristic: `block_w` 16 for M ≤ 2, else 32.
- **Search.** `bench/autotune.py` does coordinate descent per bucket: FC1 tiles, then FC2 tiles, then the routing-in-GEMM toggle. Every candidate is checked for correctness and timed with the benchmark's timing method.

### CuTe tiles

- **Parameters** (`CuteCfg` in `gemm_cute.py`): `warps` per CTA (each warp computes 32 weight rows; in FC1, 16 gate rows and the 16 matching up rows, so SwiGLU needs no data exchange), `ahead` (how many 128-wide K groups of weights are loaded into registers before they are used), and `tokens` per pass (1, 2, 4 or 8). An expert with more tokens than `tokens` is processed in several passes, and each pass reads its weights again.
- **Tables.** `TUNED_FC1` and `TUNED_FC2` map `(E, N, H, k)` to one tile per M, chosen by `bench/tune_cute.py` on a cold L2. M values without an entry use the next larger entry, then `default_cfg`. Each `(tile, shape, M)` is compiled once with `cute.compile` and cached for the process.
- **Real-model tiles.** `bench/bench_real.py tune` searches tiles on decode steps of DeepSeek-V2-Lite layer 13 from WikiText-2 validation text; `eval` measures them on test text at five layers. The baselines' tiles are searched the same way. [bench/results/TABLES.md](../bench/results/TABLES.md), "CuTe: tuning data versus held-out data", compares the two splits.

### Findings

These are the mechanisms behind the results in TABLES.md. Each cites the evidence; none is a measured hardware counter, because counters were not available on the cluster used.

- **Shared-memory round trip.** In the Triton W4A16 kernel, the unpacked BF16 weight tile goes to shared memory and back through `ldmatrix` before `tl.dot` on every K step, because Triton's lowering needs it in the dot-operand layout ([mainloop-plan.md](mainloop-plan.md) gives the per-thread load and store counts from the generated code). The CuTe kernel's weights go from global memory to registers and straight into the MMA; its PTX stores only the activations to shared memory. Removing the round trip is what the CuTe kernel was built to test. Humming also dequantizes in registers without writing weights back, so this is not a difference from Humming.
- **Offline weight permutation.** Because `pack_mma` places each nibble in the lane and register the MMA expects, the kernel needs no shuffle, no shared-memory staging of weights and no conversion instruction (section 6). The cost is a layout specific to this kernel and a repack at load time.
- **Routing overhead.** The CuTe kernel has no routing kernel: each CTA finds its expert from the top-k ids (`_route_one` for M = 1, shared-memory bitmaps in `_route_many` for M > 1), and the grid's expert dimension is `min(E, M·k)` slots regardless of the routing, which keeps it valid under CUDA-graph replay. Every CTA repeats this small computation. Marlin and Humming run a separate alignment kernel before the GEMM; TABLES.md, "FC1 alone, synthetic", reports each backend's whole FC1 stage next to its GEMM launch alone, and the difference is that routing and launch cost.
- **Launch and framework overhead in a full model.** In the Hugging Face model the routed-expert call launches four kernels: the cast of the top-k ids to int32, FC1, FC2 and the combine. TABLES.md, "One HF decode step with CuTe experts, under nsys", splits each call's wall time into GPU busy time and CPU time (Python, framework, launches). Model-level decode speed in that setting is therefore not a measure of the kernel.
- **Tile sensitivity.** In the tile search, several tiles are within a few percent of each other (TABLES.md, "Tile search"), and the tiles chosen on synthetic data (`TUNED_FC1`, `TUNED_FC2`) differ from those chosen on real data for several M.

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
