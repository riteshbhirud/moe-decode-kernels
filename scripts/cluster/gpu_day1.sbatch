#!/usr/bin/env bash
#SBATCH --job-name=moe-decode-day1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch4/%u/moe-decode-kernels/logs/%x_%j.out
set -uo pipefail
source "$(dirname "$0")/env.sh" 2>/dev/null || source scripts/cluster/env.sh
# FlashInfer's cuDNN backend compiles with nvcc at run time; the same module provides ncu
command -v nvcc >/dev/null || module load "${CUDA_MODULE:-cuda/13.1}"
J="${SLURM_JOB_ID:-local}"
R="$MOE_DECODE_OUT/results"
B="$R/bench_moe"
mkdir -p "$R" "$B" "$R/ncu" "$MOE_DECODE_OUT/logs"
STATUS="$MOE_DECODE_OUT/logs/day1_${J}.status"
step() { local name="$1"; shift; echo "=== $name: $*"; "$@"; local rc=$?; echo "$name $rc" >> "$STATUS"
  if [ $rc -ne 0 ]; then echo "=== $name failed with exit $rc; stopping"; cat "$STATUS"; exit $rc; fi; }

nvidia-smi -q > "$MOE_DECODE_OUT/logs/nvidia_smi_${J}.txt"
(step env python bench/env_capture.py --require-a100-80gb) || { echo "not an A100 80GB; stopping"; exit 4; }
cp "$R/env.json" "$R/env_${J}.json"

W="$MOE_DECODE_OUT/weights/deepseek-ai__DeepSeek-V2-Lite_L1.pt"
if [ "${SKIP_TESTS:-0}" = 1 ]; then
  echo "tests skipped: SKIP_TESTS=1" | tee -a "$STATUS"
  [ -f "$W" ] || step fetch python scripts/fetch_expert_weights.py
else
  step test_cpu env MOE_DECODE_LOG_DIR="$MOE_DECODE_OUT/logs/cpu_tests_${J}" scripts/run_cpu_tests.sh
  step test_gpu python -m pytest tests/experimental -q -m "not real_weights" \
    --junitxml="$R/pytest_gpu_${J}.xml"
  step fetch python scripts/fetch_expert_weights.py
  step test_real env MOE_DECODE_REAL_WEIGHTS="$W" python -m pytest tests/experimental -q \
    -m real_weights -s --junitxml="$R/pytest_real_${J}.xml"
fi

step copy_bw python bench/copy_bw.py --sizes-mib 256 1024 2048 --out "$R/copy_bw_${J}.json"
CBW="$R/copy_bw_${J}.json"

step bench_w4_untuned python bench/bench_moe.py --fmt w4a16 --M 1 2 3 4 8 16 32 \
  --copy-bw "$CBW" --out "$B/w4a16_untuned_${J}.json"
step bench_w4_real python bench/bench_moe.py --fmt w4a16 --M 1 2 4 8 16 \
  --shapes E64_N1408_H2048_k6 --weights "$W" --copy-bw "$CBW" --out "$B/w4a16_real_${J}.json"
step autotune_w4 python bench/autotune.py --fmt w4a16 --search two_stage --buckets 1 2 4 8 16
step bench_w4_tuned env MOE_DECODE_CONFIG_DIR="$MOE_DECODE_OUT/configs" \
  python bench/bench_moe.py --fmt w4a16 --M 1 2 3 4 8 16 32 \
  --copy-bw "$CBW" --out "$B/w4a16_tuned_${J}.json"
step bench_bf16 python bench/bench_moe.py --fmt bf16 --M 1 2 3 4 8 16 32 \
  --copy-bw "$CBW" --out "$B/bf16_${J}.json"
if OVL=$(bash scripts/cluster/frost_patched_overlay.sh | tail -1); then
  step bench_frost_patched env $OVL python bench/bench_moe.py --fmt bf16 \
    --backends flashinfer_frost_bf16 --M 4 8 --copy-bw "$CBW" --out "$B/frost_patched_${J}.json"
fi

step report python bench/report.py "$B/w4a16_untuned_${J}.json" "$B/w4a16_tuned_${J}.json" \
  "$B/bf16_${J}.json" --out-dir "$R/report_${J}"

step gates python bench/gates.py "$B/bf16_${J}.json" "$B/w4a16_tuned_${J}.json" \
  --out "$R/gates_${J}.json"

if command -v ncu >/dev/null; then
  step ncu ncu --set full --target-processes all \
    -k "regex:_route_kernel|_gemm_kernel|_combine_kernel" --launch-skip 8 --launch-count 4 \
    -o "$R/ncu/w4a16_E64_M1_${J}" -f \
    env MOE_DECODE_CONFIG_DIR="$MOE_DECODE_OUT/configs" \
    python bench/profile_case.py --shape E64_N1408_H2048_k6 --fmt w4a16 --M 1 --iters 5
else
  echo "ncu 0 skipped: ncu not on PATH" >> "$STATUS"
fi

cat "$STATUS"
