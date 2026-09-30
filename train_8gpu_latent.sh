#!/usr/bin/env bash
set -euo pipefail

# Eight Isaac samplers feed one rank-0 SAC learner. The learner owns the single
# global replay buffer and broadcasts updated weights back to all samplers.
# The policy receives the frozen deterministic 16-D perception latent and all
# 3,500 endpoint-backed powders in the 15--50 degree catalog.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${ISAACLAB_PYTHON:-/opt/miniconda3/envs/isaaclab3/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/260010243}"
DURATION_HOURS="${DURATION_HOURS:-48}"
EPISODE_LENGTH_S="${EPISODE_LENGTH_S:-50}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/data/260010243/weighing_central_latent_8gpu_all3500_15_50_50s}"
WORLD_SIZE=8
NUM_ENVS="${NUM_ENVS:-4}"
POWDER_COUNT=3500
LEARNING_STARTS="${LEARNING_STARTS:-400}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29542}"
UPDATES_PER_TRANSITION="${UPDATES_PER_TRANSITION:-1}"

if command -v nvidia-smi >/dev/null 2>&1; then
  VISIBLE_GPU_COUNT="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  if [[ "$VISIBLE_GPU_COUNT" -lt "$WORLD_SIZE" ]]; then
    echo "Need $WORLD_SIZE visible GPUs, but nvidia-smi reports $VISIBLE_GPU_COUNT" >&2
    exit 3
  fi
fi

CATALOG="${CATALOG:-$DATA_ROOT/endpoint_probes_15_50_500x7_30_deduplicated/endpoint_powder_manifest_15_50_500_each.jsonl}"
PROBE_RECORDS="${PROBE_RECORDS:-$DATA_ROOT/endpoint_probes_15_50_500x7_30_deduplicated/endpoint_probes_15_50_500x7_30_deduplicated.jsonl}"
PERCEPTION_CHECKPOINT="${PERCEPTION_CHECKPOINT:-$ROOT_DIR/data/260010243/perception_aor_latent_15_50_5views_v2_h100_20260930/aor_latent_best.pt}"
HISTORY_COUNT="${HISTORY_COUNT:-9}"
CHECKPOINT="$RUN_ROOT/checkpoints/sac_shared.pt"

mkdir -p "$RUN_ROOT/checkpoints" "$RUN_ROOT/logs"
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup INT TERM

for rank in $(seq 0 $((WORLD_SIZE - 1))); do
  (
    cd "$ROOT_DIR"
    export CUDA_VISIBLE_DEVICES="$rank" MASTER_ADDR MASTER_PORT WORLD_SIZE RANK="$rank"
    export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
    exec "$PYTHON_BIN" weighing/multi_gpu_parallel_worker.py \
      --headless --device cuda:0 --rank "$rank" --world-size "$WORLD_SIZE" \
      --num-envs "$NUM_ENVS" --powder-batch-size "$NUM_ENVS" \
      --catalog "$CATALOG" --probe-records "$PROBE_RECORDS" \
      --perception-checkpoint "$PERCEPTION_CHECKPOINT" \
      --history-count "$HISTORY_COUNT" --latent-dim 16 \
      --min-aor 15 --max-aor 50 --powder-count "$POWDER_COUNT" \
      --duration-hours "$DURATION_HOURS" --learning-starts "$LEARNING_STARTS" \
      --episode-length-s "$EPISODE_LENGTH_S" \
      --batch-size "$BATCH_SIZE" --updates-per-transition "$UPDATES_PER_TRANSITION" --checkpoint-minutes 10 \
      --curriculum-threshold 0.05 --curriculum-window 200 \
      --curriculum-min-episodes 200 \
      --checkpoint "$CHECKPOINT" --log-dir "$RUN_ROOT/logs"
  ) > "$RUN_ROOT/logs/worker_rank${rank}.log" 2>&1 &
  PIDS+=("$!")
done

status=0
for pid in "${PIDS[@]}"; do wait "$pid" || status=$?; done
exit "$status"
