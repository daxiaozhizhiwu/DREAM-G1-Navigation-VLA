#!/usr/bin/env bash
set -eo pipefail

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
source /home/fq/miniforge3/etc/profile.d/conda.sh
conda activate dream_det
source "${G1_SESSION_ENV:-/tmp/g1_dream_last_run.env}"
set -u

: "${OUT:?OUT is not set}"
: "${G1_ROBOT_IP:?G1_ROBOT_IP is not set}"

cd "$ROOT"
exec python tools/sync_g1_lidar_map.py \
  --base-url "http://${G1_ROBOT_IP}:${G1_LIDAR_HTTP_PORT:-8766}" \
  --output-dir "$OUT" \
  --interval-sec "${G1_LIDAR_SYNC_INTERVAL_SEC:-1}"
