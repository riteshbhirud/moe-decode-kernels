#!/usr/bin/env bash
#SBATCH --job-name=moe-decode-cpu-tests
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch4/%u/moe-decode-kernels/logs/%x_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
export MOE_DECODE_OUT="${MOE_DECODE_OUT:-/scratch4/$USER/moe-decode-kernels}"
VENV="$MOE_DECODE_OUT/venv-cpu"
if [ ! -x "$VENV/bin/python" ]; then
  "${PYTHON:-python3}" -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q --index-url https://download.pytorch.org/whl/cpu torch
  "$VENV/bin/pip" install -q triton numpy pytest matplotlib
fi
source "$VENV/bin/activate"
export TRITON_CACHE_DIR="$MOE_DECODE_OUT/triton_cache_cpu"
export MOE_DECODE_LOG_DIR="$MOE_DECODE_OUT/logs/cpu_tests_${SLURM_JOB_ID:-local}"
scripts/run_cpu_tests.sh "$@"
