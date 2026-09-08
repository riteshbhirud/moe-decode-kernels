#!/usr/bin/env bash
# Builds a patched copy of FlashInfer (https://github.com/flashinfer-ai/flashinfer)
# for benchmarking only. FlashInfer: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES,
# SPDX-License-Identifier: Apache-2.0. The copy is modified by
# scripts/patches/frost_sm80_extra_shapes.patch and is never installed or redistributed.
set -euo pipefail
source "$(dirname "$0")/env.sh"
SRC="$(python -c 'import flashinfer, os; print(os.path.dirname(os.path.dirname(flashinfer.__file__)))')"
OVL="$MOE_DECODE_OUT/fi_patched_overlay"
rm -rf "$OVL"; mkdir -p "$OVL"
cp -r "$SRC/flashinfer" "$OVL/flashinfer"
if ! patch -d "$OVL" -p1 --dry-run < "$MOE_DECODE_ROOT/scripts/patches/frost_sm80_extra_shapes.patch" >/dev/null; then
  echo "patch does not apply to installed flashinfer $(python -c 'import flashinfer;print(flashinfer.__version__)');" \
       "it was generated against f779e60b. Report this, do not hand-edit." >&2
  exit 2
fi
patch -d "$OVL" -p1 < "$MOE_DECODE_ROOT/scripts/patches/frost_sm80_extra_shapes.patch"
echo "PYTHONPATH=$OVL"
