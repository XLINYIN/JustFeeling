#!/usr/bin/env bash
set -Eeuo pipefail

# Launch one sampler per currently visible GPU.  Trial configuration is read
# exclusively from the JSON file; launcher-only values are CONFIG_PATH, the
# Python executable, and the distributed rendezvous address.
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
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29541}"
LAUNCH_LOG_DIR="${LAUNCH_LOG_DIR:-$ROOT_DIR/.launcher_logs}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Experiment config not found: $CONFIG_PATH" >&2
  exit 2
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required to discover visible GPUs." >&2
  exit 2
fi

WORLD_SIZE="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
if [[ "$WORLD_SIZE" -lt 1 ]]; then
  echo "No visible NVIDIA GPU was found." >&2
  exit 3
fi

mkdir -p "$LAUNCH_LOG_DIR"
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  wait || true
}
trap cleanup INT TERM

echo "[latent training] config=$CONFIG_PATH visible_gpus=$WORLD_SIZE"
for rank in $(seq 0 $((WORLD_SIZE - 1))); do
  (
    export CUDA_VISIBLE_DEVICES="$rank"
    export MASTER_ADDR MASTER_PORT WORLD_SIZE RANK="$rank"
    export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
    exec "$PYTHON_BIN" weighing/multi_gpu_parallel_worker.py \
      --headless --device cuda:0 --rank "$rank" --world-size "$WORLD_SIZE" \
      --config "$CONFIG_PATH"
  ) > "$LAUNCH_LOG_DIR/worker_rank${rank}.log" 2>&1 &
  PIDS+=("$!")
done

status=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || status=$?
done
exit "$status"
