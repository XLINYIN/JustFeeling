#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DIRECTION="${1:-forward}"
if [[ $# -gt 0 ]]; then shift; fi
[[ "$DIRECTION" == forward || "$DIRECTION" == reverse ]] || { echo 'Use forward or reverse' >&2; exit 2; }
PYTHON_BIN="${PYTHON_BIN:-/opt/miniconda3/envs/isaaclab3/bin/python}"
[[ -x "$PYTHON_BIN" ]] || { echo 'Set PYTHON_BIN to the Isaac Lab Python executable.' >&2; exit 2; }
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PYTHONUNBUFFERED=1
cd "$HERE"
OUT_ARGS=()
[[ -z "${OUT_ROOT:-}" ]] || OUT_ARGS=(--output "$OUT_ROOT")
exec "$PYTHON_BIN" -u "$HERE/collect.py" --direction "$DIRECTION" \
  --workers-per-gpu "${WORKERS_PER_GPU:-8}" \
  --envs-per-worker "${ENVS_PER_WORKER:-${ENVS_PER_GPU:-12}}" "${OUT_ARGS[@]}" "$@"
