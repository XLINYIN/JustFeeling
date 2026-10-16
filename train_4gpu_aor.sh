#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
echo "This compatibility name now launches all visible GPUs." >&2
exec "$ROOT_DIR/train_max_gpu.sh" "$@"
