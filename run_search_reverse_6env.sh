#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Separate topology/output; keep the existing forward run's hashed files intact.
export PROCESSES_PER_GPU="${PROCESSES_PER_GPU:-6}"
exec bash "$SCRIPT_DIR/run_search.sh" \
  --side reverse \
  --output-root "$SCRIPT_DIR/outputs/paired_d0p3mm_n2000_plate4_reverse6_v1" \
  "$@"
