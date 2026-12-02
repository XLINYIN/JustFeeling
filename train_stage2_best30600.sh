#!/usr/bin/env bash
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CONFIG_PATH="$root/configs/stage2_best30600_4pct.json"
checkpoint="$root/runs/stage2_best30600_4pct/checkpoints/sac_shared.pt"
if [[ ! -s "$checkpoint" && ! -s "$checkpoint.prev" ]]; then
  echo "Missing resumable checkpoint: $checkpoint" >&2
  exit 2
fi
exec bash "$root/train_6x16.sh"
