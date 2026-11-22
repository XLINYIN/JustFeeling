#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${ISAACLAB_PYTHON:-/opt/miniconda3/envs/isaaclab3/bin/python}"
GPU_CSV="$("$PYTHON" tools/select_5090.py)"
export CUDA_VISIBLE_DEVICES="${GPU_CSV%%,*}"
export PYTHON DEVICE=cuda:0
exec bash perception_training/start_train.sh "$@"
