# Commit hashes before and after the 2026-12-22 history rewrite

On 2026-12-22 the gpu-day1 history was rewritten to remove a trailer line from commit messages.
Files and authors did not change; commit dates and hashes did. The result files, TABLES.md
and README.md cite commits by their old hash (the `commit` field of each result). This table gives
the new hash of each one; the code at the new hash is identical to the code at the old one.

| Old | New | Commit |
|---|---|---|
| 9eaefa5 | e994709 | Add project metadata and license |
| 16d9cf8 | e7e7e9c | Add reference MoE and INT4 quantizer |
| 67192d4 | 5ea1681 | Add Triton decode kernels and config cache |
| 97a9ac3 | 1cf15f7 | Add Experts interface, registry, custom ops and baseline adapters |
| bea1cfb | e698398 | Add benchmark tools and analytic roofline model |
| 72a2139 | 763e214 | Add cluster scripts and benchmark-only Frost patch |
| b71e67f | ffc638b | Add CPU interpreter CI workflow |
| 99e5c3e | e1b952d | Add README and design docs |
| 05d0b91 | 0493670 | Build combine and slot masks from block comparisons |
| 9aa133e | 7fa20ec | Update README status from CI results |
| c3de408 | 6725734 | Pass dim to torch.sum in the copy_bw read kernel |
| 8a75b05 | 1fafa94 | Request the A100 80GB by constraint and stop at the first failing step |
| a56f9bd | da79404 | Add SKIP_TESTS=1 to the day-1 job |
| 2901bc8 | e38ca93 | Print W4A16 kernel error against the dequantized reference |
| 3e162ac | f73c94a | Load a CUDA toolkit in the day-1 job |
| 6cb0454 | 040081c | Write the report before evaluating gates |
| 491b0a7 | e9e26be | Keep rows without M in the report and show reasons |
| f654d35 | 7463453 | Add a two-stage autotune search with per-config wall time |
| c907fe3 | 0fc3e2e | Use the two-stage autotune at M 1-16 in the day-1 job |
| 5f96a8d | 99cfa7a | Let profile_case replay any backend inside a CUDA graph |
| 2781644 | 11ecb3e | Report bytes read, read bandwidth and share of the copy_bw ceiling |
| f219a09 | c0b0ec3 | Size the report plot's legend margin by its row count |
| beb5a65 | 17dc264 | Add GPU day-1 results on A100 80GB |
| 0259b89 | a9cc420 | Allow W4A16 block_k of 256 and 512 and widen its search space |
| 976eda9 | 4d992ab | Add FC1 W4A16 ablation ladder: load, dequant, full kernel |
| 2ea50f6 | 051ae04 | Add per-GEMM timing of the W4A16 layer with loop op counts |
| 66ffdc6 | c722ffc | Add a Results section to the README |
| e081ef1 | 636d320 | Convert W4A16 weights to BF16 with bit operations |
| b43a22d | fe7b232 | Fix the shared-store pattern in time_gemms op counts |
| e12672f | 67fd086 | Add Experiment A timings for the W4A16 dequant changes |
| 867ea8e | 064e0f3 | Add a plan for the W4A16 main loop |
| 8eb4580 | 07c0de6 | Pack INT4 weights in m16n8k16 A operand order |
| 55c3824 | d1521ab | Add vLLM Humming as a W4A16 baseline |
| 86a0e30 | 6e4ece7 | Add CuTe DSL FC1 and FC2 kernels for W4A16, tuned per shape and M |
| 3c23bf2 | 749fe8b | Add synthetic-weight W4A16 results from jobs 3452486, 3452606 and 3453171 |
| ea6dec2 | e406742 | Benchmark the W4A16 layer on real DeepSeek-V2-Lite inputs, with tuned baselines |
| 519dcf9 | 3ac32f2 | Generate every results table from raw JSON with one script |
| 5480988 | a06b62b | Fix a non-bool load mask that Triton 3.9.0's interpreter rejects |
| 42b97eb | 3f3ae5c | Limit Marlin tiles to the 4 blocks per SM vLLM allocates locks for |
| 9026abb | 1d9df11 | Add a one-step nsys capture of HF decode with CuTe experts, and its per-layer analysis |
| d6d3b72 | 11bb207 | Record the CPU timeline of each nsys range, and add hold-out and nsys tables |
| 5549362 | 5fd1afd | Add real-model results from jobs 3464575 and 3472024, and regenerate the tables |
| 2e7954b | b735cb5 | Generate the README tables from TABLES.md, and update design.md sections 6 and 9 |
| 8ffca48 | 2225663 | Add FlashInfer-main four-bit MoE baselines for SM80 to the real-model benchmark |
| 09a4ae5 | 11d0ec3 | Add verification-shaped inputs, per-format bandwidth and an NVFP4 quality variant |
| 66ab988 | edc3988 | bench: verification-shape tables; nsys per-kernel breakdown on real layers |
| 091f699 | 023deeb | Experimental CuTe variants: cp.async weight loads and a record layout |
| c9ec368 | 2b7ee42 | gemm_cute: the cp.async ring allocation is a trace-time choice (const_expr) |
| 5a4492d | b244ec7 | pack_record: flatten before the int32 view, so one scale group (K = 128) works; test K = 128 |
| bfaa6fb | d9bf0af | test: CuTe variants on real weights, vs the reference and bitwise vs the default kernel |
| 4996ea9 | f548ceb | Results: CuTe kernel variants (cp.async, record layout), job 3484192 |
| eef8f38 | 5a53c2d | bench: occupancy_cute.py, registers/shared memory/blocks per SM of CuTe tiles without ncu |
| 6a26508 | 46e06d5 | Merge cute-cpasync: cp.async CuTe variant, selectable; current kernel stays the default |
| 32011ac | b620d96 | occupancy_cute: cuFuncLoad enumerated functions (lazy loading) |
| ccb57dd | 187fb5f | Merge cute-cpasync: occupancy tool fix |
| ba28850 | b00db72 | CuTe default at M=1: cp.async weight loads (E64 shape) |
