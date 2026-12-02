#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PLATE4_REQUIRE_GPUS=4 PROCESSES_PER_GPU=4
exec bash run_search.sh "$@"
