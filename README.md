# moe-decode-kernels

Can a weight-major W4A16 kernel make MoE decode faster at small batch (1–32 tokens) on A100? And where does it sit, against vLLM's Marlin MoE, FlashInfer's Frost low-latency backend and vLLM's Triton `fused_moe`, on the memory-bandwidth roofline? At decode, a routed MoE layer reads a few experts' weights per token and does little arithmetic per byte. This project puts expert weight rows on the MMA M axis and the step's tokens on N, which is the *weight-major* layout described in [MonoMoE](https://arxiv.org/abs/2609.04244). It stores weights as INT4 with group-128 BF16 scales, and measures every backend with one timing method against measured HBM bandwidth.

## What is implemented

- **Triton kernels** (`moe_decode_kernels/kernels/moe_triton.py`). Four launches:
  - on-device routing metadata;
  - FC1 with gate and up in one pass and SwiGLU in the epilogue;
  - FC2;
  - a fixed-order fp32 combine.
  
  A variant computes routing inside FC1/FC2 (three launches). BF16 and W4A16 (symmetric INT4, g128, BF16 scales, GPTQ `uint4b8`). Static grids, no atomics, no host sync, CUDA-graph safe.
- **Reference and quantizer** (`moe_decode_kernels/ref/`). fp32 MoE reference, round-to-nearest INT4 quantizer, and the K-major and GPTQ packings of the same integers.
- **Backends** (`moe_decode_kernels/backend/`). `Experts` interface, registry and dispatch, and `torch.ops.moe_decode_kernels.{moe_bf16, moe_w4a16}` custom ops with fake implementations.
- **Baselines** (`moe_decode_kernels/baselines/`). vLLM Triton `fused_experts`, vLLM Marlin MoE (fed the same integers and scales), FlashInfer Frost low-latency, and FlashInfer cuDNN grouped GEMM.
- **Benchmarks** (`bench/`):
  - measured copy bandwidth;
  - CUDA-graph timing with an L2 flush and rotating weight copies;
  - an autotuner with a per-(arch, format, shape, M-bucket) config cache;
  - go/no-go gates G0–G3;
  - roofline plot and summary table.
- **Analytic model** (`analytic/roofline.py`). Bytes-moved lower bounds, labelled as computed.

Design details: [docs/design.md](docs/design.md). Planned work: [docs/future-work.md](docs/future-work.md).

## Quick start

```bash
pip install -e ".[test,bench]" triton

# CPU logic tests in the Triton interpreter (Linux; fp32/fp16)
TRITON_INTERPRET=1 scripts/run_cpu_tests.sh

# Check every benchmark script's plan without a GPU
python bench/bench_moe.py --dry-run

# Full A100 session (Slurm)
sbatch -p <partition> -A <account> --gres=gpu:<a100-80gb-gres-type>:1 scripts/cluster/gpu_day1.sbatch
```

[docs/gpu-runs.md](docs/gpu-runs.md) lists every step of the GPU session.

## Layout

| Path | Contents |
|---|---|
| `moe_decode_kernels/ref/` | fp32 reference, INT4 quantizer, packings |
| `moe_decode_kernels/kernels/` | Triton kernels, config cache |
| `moe_decode_kernels/backend/` | `Experts` interface, registry, custom ops |
| `moe_decode_kernels/baselines/` | vLLM and FlashInfer adapters |
| `bench/` | copy bandwidth, MoE benchmark, autotune, gates, env capture, ncu case, report |
| `analytic/` | roofline lower bounds |
| `tests/experimental/` | pytest suite (CPU interpreter and GPU) |
| `scripts/` | CPU test runner, Slurm jobs, weight fetch, benchmark-only Frost patch |

## Results

Median time in microseconds for one MoE layer call (lower is better), on one A100-SXM4-80GB.
Each value is the median of 200 CUDA-graph replays with the L2 cache flushed between replays,
using synthetic weights and random routing. M is the number of tokens per step. Measured peak
read bandwidth on this GPU is 1752 GB/s.

Versions: PyTorch 2.14.0, Triton 3.8.0, vLLM 0.35.0, FlashInfer 0.7.6.post1, driver 595.91.07.

"Folded" means routing is computed inside FC1 and FC2 instead of in a separate kernel.

### BF16

The Triton kernels in this repo use their default configuration.

**64 experts, N=1408, H=2048, top-6**

| Backend | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 |
|---|---|---|---|---|---|---|
| This repo | 97.6 | 143.0 | 238.9 | 373.1 | 521.6 | 658.1 |
| This repo, folded | 105.1 | 147.8 | 241.7 | 383.0 | 544.8 | 712.4 |
| vLLM Triton | 88.7 | 143.0 | 251.9 | 385.0 | 530.4 | 629.8 |
| FlashInfer Frost | 75.4 | 132.1 | 242.3 | 463.9 | n/a | n/a |
| FlashInfer Frost, patched | – | – | 232.8 | 403.5 | – | – |
| FlashInfer cuDNN | 116.1 | 179.5 | 295.9 | 480.6 | 663.6 | 768.0 |

**128 experts, N=768, H=2048, top-8**

| Backend | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 |
|---|---|---|---|---|---|---|
| This repo | 72.7 | 109.1 | 187.9 | 283.9 | 465.9 | 678.7 |
| This repo, folded | 73.6 | 115.2 | 191.5 | 302.1 | 624.6 | 935.8 |
| vLLM Triton | 69.6 | 106.8 | 196.1 | 284.7 | 456.7 | 627.2 |
| FlashInfer Frost | 57.3 | 94.5 | 184.4 | 335.4 | n/a | n/a |
| FlashInfer Frost, patched | – | – | 178.2 | 300.3 | – | – |
| FlashInfer cuDNN | 105.0 | 155.9 | 250.6 | 443.9 | 732.4 | 859.4 |

n/a: the backend does not support this M on A100. –: not run. The patched Frost rows use the
benchmark-only patch in `scripts/patches/`.

### W4A16

The Triton kernels in this repo are autotuned for M=1 to 16. M=32 (*) uses the default
configuration.

**64 experts, N=1408, H=2048, top-6**

| Backend | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 |
|---|---|---|---|---|---|---|
| This repo | 72.6 | 116.6 | 197.9 | 297.5 | 407.3 | 741.9* |
| This repo, folded | 72.6 | 116.6 | 199.7 | 312.3 | 458.1 | 896.8* |
| vLLM Marlin | 56.8 | 68.9 | 100.7 | 142.6 | 186.5 | 218.1 |

**128 experts, N=768, H=2048, top-8**

| Backend | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 |
|---|---|---|---|---|---|---|
| This repo | 56.5 | 91.2 | 160.4 | 234.0 | 349.1 | 774.8* |
| This repo, folded | 56.5 | 91.1 | 161.4 | 263.1 | 510.5 | 1162.2* |
| vLLM Marlin | 45.1 | 54.2 | 79.1 | 110.5 | 158.0 | 215.2 |

vLLM Marlin is faster than this repo's W4A16 kernels at every M measured. Optimization of the
W4A16 main loop is in progress.

Raw data, including warm-cache and real-weight runs, is in `bench/results/gpu_day1/`.

## Status

| Component | CPU-validated | GPU benchmarks |
|---|---|---|
| Reference MoE, INT4 quantizer, packings | passed in CI | in progress |
| Routing-metadata kernel | passed in CI (Triton interpreter) | in progress |
| FC1/FC2/combine kernels, BF16 and W4A16 | passed in CI (Triton interpreter, fp32/fp16) | in progress |
| Routing inside FC1/FC2 (bitwise equal to the four-launch path) | passed in CI (Triton interpreter, fp32/fp16) | in progress |
| Determinism, custom ops (`opcheck`), registry | passed in CI (Triton interpreter) | in progress |
| CUDA-graph capture and replay, BF16 numerics, full shapes | needs GPU | in progress |
| Baseline adapters (vLLM Triton/Marlin, FlashInfer Frost/cuDNN) | needs GPU | in progress |
| Benchmark tooling, gates, report | passed in CI | in progress |

CPU status comes from the `cpu-tests` workflow (Ubuntu, CPU torch, Triton interpreter).

## License

Apache-2.0. `scripts/patches/` modifies FlashInfer (Apache-2.0) for benchmarking only; see the file headers.
