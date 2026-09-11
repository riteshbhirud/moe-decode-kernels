# Future work

These items are planned but are not in this repository's code.

**vLLM plugin.** A `vllm.general_plugins` entry point that registers `torch.ops.moe_decode_kernels.*` and routes SM8x decode-time MoE calls (M ≤ 64) to the Triton kernels, falling back to vLLM's own path otherwise. Removed from the tree because it only existed as a sketch and was never run.

**CuTe DSL port.** Planned, not started; there was never a stub file. It would rewrite FC1/FC2 with the Ampere `MmaF16BF16Op` (m16n8k16) and `cp.async`, which FlashInfer already uses in merged SM80 code. It would use an 8-wide token tile instead of Triton's minimum of 16. This is the form FlashInfer expects for new MoE kernels.

**Split-K over H for FC1 at M ≤ 2.** This would add more programs per expert when there are only a few active experts and few weight-row blocks. Not implemented. The autotune search covers tile sizes and pipeline stages only.

**Interpreter bf16 `tl.dot` probe.** A script that checks whether `TRITON_INTERPRET=1` computes bf16 `tl.dot` correctly. Removed from the tree because the kernels upcast `tl.dot` operands to fp32 under the interpreter in any case, and the CPU tests run in fp32/fp16.
