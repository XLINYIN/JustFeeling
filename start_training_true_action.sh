#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-/opt/miniconda3/envs/isaaclab3/bin/python}"
export CONFIG_PATH="$ROOT_DIR/configs/latent_observation.json"
exec bash "$ROOT_DIR/train_max_gpu.sh" "$@"
