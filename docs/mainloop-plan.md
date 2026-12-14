# W4A16 main loop: plan

**Status:** proposal. Nothing here is implemented.

## Why

E64, M=1, A100 80GB, cold L2:

| | FC1 | Whole layer |
|---|---|---|
| This repo (Triton, after Experiment A) | 47.0 us | 70.8 us |
| vLLM Marlin | 19.4 us | 56.8 us |
| Loading the packed FC1 weights only (Triton) | 16.1 us | – |

Removing every int-to-BF16 conversion changed FC1 by 1%, so conversion is not the bottleneck. What remains in the Triton loop is shared-memory traffic. With `block_w=32`, each thread does 64 4-byte loads, 64 2-byte stores and the `ldmatrix` reads per 128-wide K step, because Triton writes unpacked weights back to shared memory before the dot. This is the main suspect, not a proven cause: performance counters are not available. Step 2 tests it directly.

## Design

1. **Offline permutation.** In `mma.sync.m16n8k16`, each thread's A fragment is 8 values: rows `g, g+8` and columns `2q, 2q+1, 2q+8, 2q+9`, with `g = lane / 4`, `q = lane % 4`. As INT4 that is exactly one 32-bit word. Repack each 16x16 weight block as 32 words in lane order, and group four K blocks so a thread reads its words for 64 K values as one 16-byte vector. Permute the scales to match. Size is unchanged.
2. **Register-only dequant.** Order the nibbles so a shift, a mask and an OR yield two BF16 values per register. Weights never return to shared memory. Per thread and 16 rows, a 128-wide K step needs two 16-byte loads.
3. **Zero point.** The OR leaves a constant offset in every weight. Remove it after the MMA with per-group sums of x, as in Experiment A (c), which passes all tests with a base of 16. Compute the sums once per CTA; two separate launches cost about 3 us.
4. **MMA.** Weights are the A operand: output rows on M, tokens on N, K on K. M <= 8 needs one N block of 8, where the Triton kernel always pads to 16.
5. **Scales after the MMA.** One group of 128 is eight chained MMAs into a fresh accumulator, then one multiply-add by the row's scale. The math matches today's kernel.
6. **Pipeline.** A `cp.async` ring of 3 to 4 stages for weights and x, 16 bytes per thread, one K group per stage. Tune the stage count and CTA rows.

Routing, SwiGLU, the combine kernel and the output contract stay as they are.

## CuTe DSL or CUDA C++

| | CuTe DSL 4.8.0 | CUDA C++ |
|---|---|---|
| SM80 parts | `cp.async` copy, `ldmatrix`, BF16 m16n8k16 MMA are present; FlashInfer ships an SM80 kernel using them | All available |
| Build | JIT from Python, no `nvcc`; already installed | Needs `nvcc` and a compiled extension or a run-time build |
| Control | Register allocation and scheduling left to its compiler | Closest to the hardware; inline PTX |
| Risk | Beta; proprietary license; INT4 unpacking in registers not yet tried here | More code and packaging work |

**Recommendation:** CuTe DSL first, limited to step 2. Move to CUDA C++ if the generated PTX still stores weights to shared memory or step 2 misses its target.

## Steps and stop conditions

1. Permutation and its inverse, with CPU round-trip tests.
2. FC1 only, E64, M=1. Check the PTX for weight stores. **Continue at 25 us or less; stop and report above 30 us;** in between, tune the pipeline once and decide.
3. FC2, then M=2 to 16 and the E128 shape.
4. Full test suite at unchanged tolerances, then rerun gate G0.

## Targets and risks

- G0 needs a 2% margin over Marlin: at most 55.6 us at M=1 and 182.7 us at M=16 on E64. With FC2 and the rest unchanged, FC1 at 25 us gives about 49 us at M=1.
- M=16 is the hard case: 407 us tuned on day 1, so it needs about 2.2x. M=1 success does not imply it.
- A new packing means a second weight format, or repacking for the Triton kernels.
