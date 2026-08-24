#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_TAG="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${1:-${PROJECT_ROOT}/debug/full_room_g1_headcam_nvblox_${RUN_TAG}}"
BASE_PORT="${DREAM_TWIN_BASE_PORT:-62000}"
RERUN_PORT="${DREAM_TWIN_RERUN_PORT:-9906}"

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export OMNIGIBSON_DATA_PATH="${OMNIGIBSON_DATA_PATH:-/home/dream/omnigibson_data}"

cd "${PROJECT_ROOT}"
exec /home/dream/miniforge3/envs/dream/bin/python \
  tools/run_full_scene_object_twin_demo.py \
  --scene-profile room_scan \
  --environment-mode online_nvblox \
  --output-dir "${OUTPUT_DIR}" \
  --base-port "${BASE_PORT}" \
  --rerun-port "${RERUN_PORT}" \
  --rate-hz 8 \
  --pre-sequence-hold-sec 48 \
  --post-hold-sec 4 \
  --mapping-start-delay-sec 8 \
  --viewer-render-hz 15 \
  --record-framerate 20
