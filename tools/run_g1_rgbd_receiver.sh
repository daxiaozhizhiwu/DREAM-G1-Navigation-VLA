#!/usr/bin/env bash
set -eo pipefail

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
source /home/fq/miniforge3/etc/profile.d/conda.sh
conda activate dream_det
source /opt/ros/humble/setup.bash
source "${G1_SESSION_ENV:-/tmp/g1_dream_last_run.env}"
set -u

export ROS_DOMAIN_ID=50
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DISABLE_DAEMON=1
unset ROS_LOCALHOST_ONLY

: "${OUT:?OUT is not set}"
: "${G1_HOST_IP:?G1_HOST_IP is not set}"

cd "$ROOT"
exec python tools/g1_rgbd_compressed_receiver.py \
  --bind "$G1_HOST_IP" \
  --port 56020 \
  --publish-prefix /g1_relay \
  --save-latest-dir "$OUT" \
  --save-recent-count "${G1_RELAY_RECENT_COUNT:-60}" \
  --qos-reliability best_effort \
  --qos-depth 10 \
  --socket-timeout 30 \
  --max-payload-bytes 67108864
