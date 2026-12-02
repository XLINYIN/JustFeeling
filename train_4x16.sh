#!/usr/bin/env bash
set -Eeuo pipefail

# One-command resumable launcher for the 0.6 mm large-spoon weighing run.
# It reads the complete experiment from configs/continuous_4x16.json. Set
# GPU_IDS=0,1,... to select devices; by default all visible GPUs are used.
# This launcher intentionally stays in the foreground. Do not wrap it with
# nohup or '&'; Ctrl+C is handled and lets workers save their final checkpoint.

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/continuous_4x16.json}"
PYTHON_BIN="${ISAACLAB_PYTHON:-/opt/miniconda3/envs/isaaclab3/bin/python}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29685}"

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Experiment config not found: $CONFIG_PATH" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Isaac Lab Python not found: $PYTHON_BIN" >&2
  exit 2
fi
if [[ -z "${RUN_ROOT:-}" ]]; then
  RUN_ROOT="$("$PYTHON_BIN" - "$CONFIG_PATH" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1]).resolve()
config = json.loads(path.read_text(encoding="utf-8"))
data_root = (path.parent / config.get("data_root", ".")).resolve()
print((data_root / config["training"]["log_dir"]).resolve().parent)
PY
  )"
fi
LAUNCH_LOG_DIR="${LAUNCH_LOG_DIR:-$RUN_ROOT/launcher_logs}"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required to discover GPUs." >&2
  exit 2
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "flock is required to prevent duplicate training jobs." >&2
  exit 2
fi

GPU_CSV="$("$PYTHON_BIN" tools/select_5090.py)"
IFS=',' read -r -a GPU_LIST <<< "$GPU_CSV"
WORKERS_PER_GPU="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["distributed"]["workers_per_gpu"])' "$CONFIG_PATH")"
ENVS_PER_WORKER="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["distributed"]["num_envs_per_worker"])' "$CONFIG_PATH")"
WORLD_SIZE=$((${#GPU_LIST[@]} * WORKERS_PER_GPU))

mkdir -p "$RUN_ROOT" "$LAUNCH_LOG_DIR"
exec 9>"$RUN_ROOT/training.lock"
if ! flock -n 9; then
  echo "A training job already holds $RUN_ROOT/training.lock" >&2
  exit 4
fi

# Production launchers hold both locks, so the old and new run cannot overlap.
if [[ "${VALIDATION_RUN:-0}" == "1" ]]; then
  resolved_run="$(realpath "$RUN_ROOT")"
  case "$resolved_run" in
    "$ROOT_DIR"/runs/verify_4x16_*|"$ROOT_DIR"/runs/verify_6x16_*) ;;
    *) echo "VALIDATION_RUN is restricted to dedicated 4x16 or 6x16 validation directories" >&2; exit 5 ;;
  esac
else
  mkdir -p "$ROOT_DIR/runs/train"
  exec 8>"$ROOT_DIR/runs/train/training.lock"
  if ! flock -n 8; then
    echo "Old training still holds training.lock. Stop its foreground launcher and wait for its checkpoint save before starting a new run." >&2
    exit 5
  fi
fi

RUN_LOG="$LAUNCH_LOG_DIR/launcher_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$RUN_LOG") 2>&1
echo "[continuous8mm ${WORKERS_PER_GPU}x${ENVS_PER_WORKER}] config=$CONFIG_PATH world_size=$WORLD_SIZE gpu_ids=${GPU_LIST[*]} workers_per_gpu=$WORKERS_PER_GPU envs_per_worker=$ENVS_PER_WORKER total_envs=$((WORLD_SIZE*ENVS_PER_WORKER))"
echo "[continuous8mm ${WORKERS_PER_GPU}x${ENVS_PER_WORKER}] checkpoint and .prev are loaded automatically when present"

CUDA_VISIBLE_DEVICES="" "$PYTHON_BIN" weighing/prepare_sampler_run.py --config "$CONFIG_PATH" --world-size "$WORLD_SIZE"

PIDS=()
cleanup() {
  local pid attempt alive
  for pid in "${PIDS[@]:-}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  # A peer may be stuck in a collective and unable to handle SIGTERM promptly.
  # Give checkpoint handlers a bounded grace period, then stop our own workers.
  for ((attempt=0; attempt<600; attempt++)); do
    alive=0
    for pid in "${PIDS[@]:-}"; do
      if kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    if [[ "$alive" -eq 0 ]]; then break; fi
    sleep 1
  done
  for pid in "${PIDS[@]:-}"; do
    kill -KILL "$pid" 2>/dev/null || true
  done
  wait || true
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

for ((rank=0; rank<WORLD_SIZE; rank++)); do
  gpu_slot=$((rank / WORKERS_PER_GPU))
  (
    export CUDA_VISIBLE_DEVICES="${GPU_LIST[$gpu_slot]}"
    export MASTER_ADDR MASTER_PORT WORLD_SIZE RANK="$rank"
    export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export SAMPLERS_PER_GPU="$WORKERS_PER_GPU"
    exec "$PYTHON_BIN" weighing/multi_sampler_worker.py \
      --headless --device cuda:0 --rank "$rank" --world-size "$WORLD_SIZE" \
      --config "$CONFIG_PATH"
  ) > "$LAUNCH_LOG_DIR/worker_rank${rank}.log" 2>&1 &
  PIDS+=("$!")
done

status=0
while [[ "${#PIDS[@]}" -gt 0 ]]; do
  finished_pid=""
  if wait -n -p finished_pid "${PIDS[@]}"; then
    worker_status=0
  else
    worker_status=$?
  fi
  remaining=()
  for pid in "${PIDS[@]}"; do
    if [[ "$pid" != "$finished_pid" ]]; then remaining+=("$pid"); fi
  done
  PIDS=("${remaining[@]}")
  if [[ "$worker_status" -ne 0 ]]; then
    status="$worker_status"
    echo "[continuous8mm ${WORKERS_PER_GPU}x${ENVS_PER_WORKER}] worker pid=$finished_pid exited status=$status; stopping peers"
    cleanup
    break
  fi
done
echo "[continuous8mm ${WORKERS_PER_GPU}x${ENVS_PER_WORKER}] finished status=$status"
exit "$status"
