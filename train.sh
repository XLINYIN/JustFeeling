#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "${PYTHON_BIN:-/opt/miniconda3/envs/isaaclab3/bin/python}" -u train.py "$@"
