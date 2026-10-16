#!/usr/bin/env bash
set -Eeuo pipefail

# Headful viewer.  All experiment values, including powder selection and the
# policy checkpoint, must be edited in one JSON file.
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
if [[ -n "${ISAACLAB_PYTHON:-}" ]]; then
  PYTHON_BIN="$ISAACLAB_PYTHON"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
  PYTHON_BIN="$CONDA_PREFIX/bin/python"
elif [[ -x /opt/miniconda3/envs/isaaclab3/bin/python ]]; then
  PYTHON_BIN=/opt/miniconda3/envs/isaaclab3/bin/python
else
  PYTHON_BIN=python
fi
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/latent_observation.json}"
DEVICE="${DEVICE:-cuda:0}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Experiment config not found: $CONFIG_PATH" >&2
  exit 2
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export PYTHONUNBUFFERED=1
echo "[latent viewer] config=$CONFIG_PATH device=$DEVICE"
exec "$PYTHON_BIN" weighing/run_isaac_ratio_sac.py \
  --config "$CONFIG_PATH" --viz kit --device "$DEVICE"
