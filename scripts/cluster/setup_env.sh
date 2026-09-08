#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
PY="${PYTHON:-python3}"
if command -v uv >/dev/null; then
  uv venv --python "$PY" "$MOE_DECODE_VENV"; source "$MOE_DECODE_VENV/bin/activate"
  PIP="uv pip"
else
  "$PY" -m venv "$MOE_DECODE_VENV"; source "$MOE_DECODE_VENV/bin/activate"; PIP="pip"
  pip install -U pip
fi
$PIP install ${VLLM_SPEC:-vllm} ${FLASHINFER_SPEC:-flashinfer-python} \
  "nvidia-cutlass-dsl>=4.8" huggingface_hub safetensors pytest matplotlib
$PIP install -e "$MOE_DECODE_ROOT"
python - <<'PY'
import importlib.metadata as md
for p in ("torch", "triton", "vllm", "flashinfer-python", "nvidia-cutlass-dsl"):
    try: print(p, md.version(p))
    except md.PackageNotFoundError: print(p, "MISSING")
PY
$PIP freeze > "$MOE_DECODE_OUT/logs/pip_freeze_$(date +%Y%m%dT%H%M%S).txt"
