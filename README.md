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


