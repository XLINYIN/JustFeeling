#!/usr/bin/env bash
set -euo pipefail

# Four synchronized SAC workers, frozen perception latent, all 2,000
# endpoint-backed powders in the 15--35 degree catalog. Training uses AoR
# curriculum stages: 30--35, then 25--30, then 20--25, then 15--20.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${ISAACLAB_PYTHON:-/opt/miniconda3/envs/isaaclab3/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/260010243/New_True_Powder_Weighting}"
DURATION_HOURS="${DURATION_HOURS:-48}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/data/260010243/weighing_latent_curriculum_4gpu_all2000_30s}"
WORLD_SIZE=4
NUM_ENVS="${NUM_ENVS:-4}"
POWDER_COUNT=2000
LEARNING_STARTS="${LEARNING_STARTS:-400}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29541}"

CATALOG="$ROOT_DIR/aor_training_d0p6mm_15_35deg.xlsx"
PROBE_RECORDS="${PROBE_RECORDS:-$DATA_ROOT/data/260010243/endpoint_probes.jsonl}"
PERCEPTION_CHECKPOINT="$ROOT_DIR/perception/checkpoints/behavioral_latent_seed41_best.pt"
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
      --min-aor 15 --max-aor 35 --powder-count "$POWDER_COUNT" \
      --duration-hours "$DURATION_HOURS" --learning-starts "$LEARNING_STARTS" \
      --batch-size "$BATCH_SIZE" --checkpoint-minutes 10 \
      --curriculum-threshold 0.05 --curriculum-window 200 \
      --curriculum-min-episodes 200 \
      --checkpoint "$CHECKPOINT" --log-dir "$RUN_ROOT/logs"
  ) > "$RUN_ROOT/logs/worker_rank${rank}.log" 2>&1 &
  PIDS+=("$!")
done

status=0
for pid in "${PIDS[@]}"; do wait "$pid" || status=$?; done
exit "$status"
