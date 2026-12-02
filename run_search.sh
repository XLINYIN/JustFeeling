#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONDA_SH="${CONDA_SH:-${CONDA_HOME:-/opt/miniconda3}/etc/profile.d/conda.sh}"
if [[ ! -r "$CONDA_SH" ]]; then
  echo "Conda initialization not found: $CONDA_SH; set CONDA_HOME or CONDA_SH." >&2
  exit 2
fi
source "$CONDA_SH"
conda activate "${CONDA_ENV:-isaaclab3}"
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
cd "$SCRIPT_DIR"
exec python launch_search.py "$@"
