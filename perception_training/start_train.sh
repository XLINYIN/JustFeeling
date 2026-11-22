#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/opt/miniconda3/envs/isaaclab3/bin/python}"
OUT="${MODEL_OUT:-$ROOT/model}"
mkdir -p "$OUT"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export PYTHONUNBUFFERED=1
"$PYTHON" -u "$ROOT/train.py" --output-dir "$OUT" --device "${DEVICE:-cuda:0}" "$@" 2>&1 | tee -a "$ROOT/training.log"
