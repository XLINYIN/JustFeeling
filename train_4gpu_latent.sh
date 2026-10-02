#!/usr/bin/env bash
set -Eeuo pipefail

# Compatibility entry point. The canonical launcher discovers all visible GPUs
# and reads the complete experiment from configs/latent_observation.json.
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT_DIR/train_max_gpu.sh" "$@"
