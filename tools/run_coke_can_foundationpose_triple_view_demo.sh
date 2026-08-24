#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export OMNIGIBSON_DATA_PATH="${OMNIGIBSON_DATA_PATH:-/home/dream/omnigibson_data}"

exec /home/dream/miniforge3/envs/dream/bin/python \
  "$repo_root/tools/run_foundationpose_identical_triple_view_demo.py" \
  --asset-profile coke_can_v1 \
  --asset-registry "$repo_root/configs/twin/assets.coke_can_demo.json" \
  "$@"
