#!/usr/bin/env bash
set -euo pipefail

# Four-GPU deterministic AoR-latent training.  The endpoint files are read
# only; checkpoints and metrics go to a new directory.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${ISAACLAB_PYTHON:-/opt/miniconda3/envs/isaaclab3/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/260010243/endpoint_probes_15_50_500x7_30_deduplicated}"
PROBE_RECORDS="${PROBE_RECORDS:-$DATA_ROOT/endpoint_probes_15_50_500x7_30_deduplicated.jsonl}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/data/260010243/perception_aor_latent_15_50_5views_v2}"
EPOCHS="${EPOCHS:-500}"
BATCH_SIZE="${BATCH_SIZE:-256}"
CONSISTENCY_WEIGHT="${CONSISTENCY_WEIGHT:-0.1}"
ARCHITECTURE="${ARCHITECTURE:-deep_set_attention_v2}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"

if [[ ! -f "$PROBE_RECORDS" ]]; then
  echo "Endpoint records not found: $PROBE_RECORDS" >&2
  exit 2
fi

cd "$ROOT_DIR"
exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node=4 \
  perception/train_aor_latent.py \
  --input "$PROBE_RECORDS" \
  --output-dir "$RUN_ROOT" \
  --architecture "$ARCHITECTURE" --hidden-dim "$HIDDEN_DIM" \
  --latent-dim 16 --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" \
  --consistency-weight "$CONSISTENCY_WEIGHT" --device cuda
