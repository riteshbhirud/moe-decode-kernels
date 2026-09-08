#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="${MOE_DECODE_LOG_DIR:-$ROOT/logs/cpu_$(date +%Y%m%dT%H%M%S)}"
mkdir -p "$LOG"
cd "$ROOT"
export TRITON_INTERPRET=1
if ! python -c "import torch, triton" 2>/dev/null; then
  echo "torch and triton must be importable (pip install torch triton pytest)" >&2
  exit 2
fi
ARGS=("$@")
[ ${#ARGS[@]} -eq 0 ] && ARGS=(-m "not slow and not real_weights")

{ uname -a; python --version
  python - <<'PY'
import importlib.metadata as md
for p in ("torch", "triton", "numpy", "pytest"):
    try: print(p, md.version(p))
    except md.PackageNotFoundError: print(p, "MISSING")
PY
  git rev-parse HEAD 2>/dev/null; git status --porcelain 2>/dev/null | head -20
} > "$LOG/env.txt" 2>&1

python -m pytest tests/experimental -rfEs --durations=25 --junitxml="$LOG/junit.xml" \
  "${ARGS[@]}" 2>&1 | tee "$LOG/pytest.log"
rc=${PIPESTATUS[0]}
echo "logs: $LOG  (pytest exit $rc)"
exit "$rc"
