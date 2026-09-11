# A100 80GB session

Run every command from the repository root on the cluster. All output goes under `$MOE_DECODE_OUT`, which defaults to `/scratch4/$USER/moe-decode-kernels`. Results are JSON files in `$MOE_DECODE_OUT/results/`, written by the scripts; no number is entered by hand.

## 0. One-time setup (login node)

```bash
bash scripts/cluster/setup_env.sh                       # venv in $MOE_DECODE_OUT/venv: torch, triton, vllm, flashinfer, cutlass-dsl, matplotlib
mkdir -p /scratch4/$USER/moe-decode-kernels/logs        # Slurm writes the job log here
```

## Whole session as one job

```bash
sbatch -p <partition> -A <account> --gres=gpu:<a100-80gb-gres-type>:1 scripts/cluster/gpu_day1.sbatch
```

- The job requests one GPU.
- Step 1 exits with code 4 unless that GPU is an A100 80GB.
- Each step's exit code is appended to `$MOE_DECODE_OUT/logs/day1_<jobid>.status`.

## Step by step (interactive)

```bash
srun -p <partition> -A <account> --gres=gpu:<a100-80gb-gres-type>:1 --cpus-per-task=16 --mem=96G --time=08:00:00 --pty bash
source scripts/cluster/env.sh
J=${SLURM_JOB_ID}; R=$MOE_DECODE_OUT/results; B=$R/bench_moe; mkdir -p $B $R/ncu
```

1. **Environment capture.** Records GPU model, SXM or PCIe, driver, CUDA, and the torch, triton, vllm and flashinfer versions to `results/env.json`.
   ```bash
   python bench/env_capture.py --require-a100-80gb && cp $R/env.json $R/env_$J.json
   ```
2. **Full tests, including Triton.** CPU interpreter, then GPU (BF16, full shapes, CUDA graphs, Marlin parity), then real DeepSeek-V2-Lite layer-1 weights.
   ```bash
   MOE_DECODE_LOG_DIR=$MOE_DECODE_OUT/logs/cpu_tests_$J scripts/run_cpu_tests.sh
   python -m pytest tests/experimental -q -m "not real_weights" --junitxml=$R/pytest_gpu_$J.xml
   python scripts/fetch_expert_weights.py
   W=$MOE_DECODE_OUT/weights/deepseek-ai__DeepSeek-V2-Lite_L1.pt
   MOE_DECODE_REAL_WEIGHTS=$W python -m pytest tests/experimental -q -m real_weights -s --junitxml=$R/pytest_real_$J.xml
   ```
3. **Measured copy bandwidth.**
   ```bash
   python bench/copy_bw.py --sizes-mib 256 1024 2048 --out $R/copy_bw_$J.json
   ```
4. **`bench_moe`, untuned.** Synthetic and real weights.
   ```bash
   python bench/bench_moe.py --fmt w4a16 --M 1 2 3 4 8 16 32 --copy-bw $R/copy_bw_$J.json --out $B/w4a16_untuned_$J.json
   python bench/bench_moe.py --fmt w4a16 --M 1 2 4 8 16 --shapes E64_N1408_H2048_k6 --weights $W --copy-bw $R/copy_bw_$J.json --out $B/w4a16_real_$J.json
   ```
5. **Autotune.** Writes `$MOE_DECODE_OUT/configs/sm80/w4a16_*.json` and a search log under `results/`.
   ```bash
   python bench/autotune.py --fmt w4a16
   ```
6. **Tuned rerun, plus BF16 baselines and the benchmark-only Frost shape patch.**
   ```bash
   MOE_DECODE_CONFIG_DIR=$MOE_DECODE_OUT/configs python bench/bench_moe.py --fmt w4a16 --M 1 2 3 4 8 16 32 --copy-bw $R/copy_bw_$J.json --out $B/w4a16_tuned_$J.json
   python bench/bench_moe.py --fmt bf16 --M 1 2 3 4 8 16 32 --copy-bw $R/copy_bw_$J.json --out $B/bf16_$J.json
   OVL=$(bash scripts/cluster/frost_patched_overlay.sh | tail -1) && env $OVL python bench/bench_moe.py --fmt bf16 --backends flashinfer_frost_bf16 --M 4 8 --copy-bw $R/copy_bw_$J.json --out $B/frost_patched_$J.json
   ```
7. **G0 verdict, plus G1–G3.** Exit code 3 means G0 failed: stop and report.
   ```bash
   python bench/gates.py $B/bf16_$J.json $B/w4a16_tuned_$J.json --out $R/gates_$J.json
   ```
8. **Nsight Compute on one case:** W4A16, E64 shape, M=1. This skips 2 warm-up forwards (8 launches) and profiles the 4 launches of the next forward. Export the report to CSV next to the JSON results.
   ```bash
   ncu --set full --target-processes all -k "regex:_route_kernel|_gemm_kernel|_combine_kernel" --launch-skip 8 --launch-count 4 -o $R/ncu/w4a16_E64_M1_$J -f \
     env MOE_DECODE_CONFIG_DIR=$MOE_DECODE_OUT/configs python bench/profile_case.py --shape E64_N1408_H2048_k6 --fmt w4a16 --M 1 --iters 5
   ncu --import $R/ncu/w4a16_E64_M1_$J.ncu-rep --csv --page details > $R/ncu/w4a16_E64_M1_$J.csv
   ```
9. **Roofline plot and summary table.** Writes `roofline.png`, `summary.md` and `summary.json`.
   ```bash
   python bench/report.py $B/w4a16_untuned_$J.json $B/w4a16_tuned_$J.json $B/bf16_$J.json --out-dir $R/report_$J
   ```

## Checking the plan without a GPU

Every script accepts `--dry-run` and needs neither CUDA nor Triton for it:

```bash
for s in env_capture copy_bw bench_moe autotune gates profile_case report; do python bench/$s.py --dry-run; done
python analytic/roofline.py --dry-run
```
