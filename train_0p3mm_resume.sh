#!/usr/bin/env bash
set -Eeuo pipefail

# One-command resumable launcher for the 0.3 mm LittleSpoon weighing run.
# It reads the complete experiment from configs/latent_observation.json. Set
# GPU_IDS=0,1,... to select devices; by default all visible GPUs are used.
# This launcher intentionally stays in the foreground. Do not wrap it with
# nohup or '&'; Ctrl+C is handled and lets workers save their final checkpoint.

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/latent_observation.json}"
PYTHON_BIN="${ISAACLAB_PYTHON:-/opt/miniconda3/envs/isaaclab3/bin/python}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29547}"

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

if [[ -n "${GPU_IDS:-}" ]]; then
  IFS=',' read -r -a GPU_LIST <<< "$GPU_IDS"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  # Respect a scheduler/container mask when one was supplied by the caller.
  IFS=',' read -r -a GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
else
  mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ')
fi
if [[ "${#GPU_LIST[@]}" -lt 1 || -z "${GPU_LIST[0]}" ]]; then
  echo "No visible NVIDIA GPU was found." >&2
  exit 3
fi
WORLD_SIZE="${#GPU_LIST[@]}"

mkdir -p "$RUN_ROOT" "$LAUNCH_LOG_DIR"
exec 9>"$RUN_ROOT/training.lock"
if ! flock -n 9; then
  echo "A training job already holds $RUN_ROOT/training.lock" >&2
  exit 4
fi

RUN_LOG="$LAUNCH_LOG_DIR/launcher_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$RUN_LOG") 2>&1
echo "[latent16 resume] config=$CONFIG_PATH world_size=$WORLD_SIZE gpu_ids=${GPU_LIST[*]}"
echo "[latent16 resume] checkpoint and .prev are loaded automatically when present"

PIDS=()
cleanup() {
  local pid attempt alive
  for pid in "${PIDS[@]:-}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  # A peer may be stuck in a collective and unable to handle SIGTERM promptly.
  # Give checkpoint handlers a bounded grace period, then stop our own workers.
  for ((attempt=0; attempt<15; attempt++)); do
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

for rank in "${!GPU_LIST[@]}"; do
  (
    export CUDA_VISIBLE_DEVICES="${GPU_LIST[$rank]}"
    export MASTER_ADDR MASTER_PORT WORLD_SIZE RANK="$rank"
    export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
    exec "$PYTHON_BIN" weighing/multi_gpu_parallel_worker.py \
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
    echo "[latent16 resume] worker pid=$finished_pid exited status=$status; stopping peers"
    cleanup
    break
  fi
done
echo "[latent16 resume] finished status=$status"
exit "$status"
