#!/usr/bin/env bash
set -eo pipefail

# Keep the read-only G1 operation RGB-D and timestamp-matched camera TF live
# for an external Isaac ROS nvblox process. No robot motion command is sent.

# Cross-container FastDDS discovery succeeded on this workstation but image / TF
# delivery was not stable enough for nvblox. Keep an explicit override available,
# while defaulting the verified live path to CycloneDDS.
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

source /opt/ros/humble/setup.bash
set -u

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
G1_SSH="${G1_SSH:-g1-dream}"
G1_IP="${G1_IP:-192.168.0.240}"
: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to the address reachable from G1}"
CAMERA_CONFIG="${ROBOT_CAMERA_CONFIG:-$ROOT/configs/robots/g1_d435i_remount_20260731_head_pitch_20260801_floor_candidate.yaml}"
MAP_ALIGNMENT="${MAP_REFERENCE_ALIGNMENT:-$ROOT/configs/twin/map_reference_alignment.diagnostic_identity.json}"
RELAY_PORT="${RGBD_RELAY_PORT:-56130}"
CONTROL_PORT="${RGBD_CONTROL_PORT:-56131}"
FANOUT_ENDPOINT="${RGBD_FANOUT_ENDPOINT:-tcp://127.0.0.1:56132}"
OPERATION_TIMEOUT_SEC="${OPERATION_TIMEOUT_SEC:-3600}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_nvblox_rgbd_live_source_$STAMP}"

if [[ -e "$OUT" ]]; then
  echo "refusing existing output: $OUT" >&2
  exit 2
fi
if [[ "${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-0}" != 1 ]]; then
  echo "current G1 camera extrinsic is incomplete 6-DoF; set ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1 only for a labelled diagnostic run" >&2
  exit 3
fi
if [[ "${ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT:-0}" != 1 ]]; then
  echo "current map_T_odom is diagnostic; set ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT=1 only for a labelled diagnostic run" >&2
  exit 3
fi
mkdir -p "$OUT/frames" "$OUT/pose_tf"

receiver_pid=""
pose_pid=""
remote_pid=""
control_ready=0
cleanup() {
  trap - EXIT INT TERM HUP
  if [[ "$control_ready" == 1 ]]; then
    "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" stop \
      --host "$G1_IP" --port "$CONTROL_PORT" >/dev/null 2>&1 || true
    "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" shutdown \
      --host "$G1_IP" --port "$CONTROL_PORT" >/dev/null 2>&1 || true
  fi
  for pid in "$pose_pid" "$receiver_pid" "$remote_pid"; do
    if [[ -n "$pid" ]]; then kill -INT "$pid" 2>/dev/null || true; fi
  done
  for pid in "$pose_pid" "$receiver_pid" "$remote_pid"; do
    if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
  done
}
trap cleanup EXIT INT TERM HUP

"$DREAM_PYTHON" "$ROOT/tools/g1_rgbd_compressed_receiver.py" \
  --bind "$DREAM_HOST_IP" --port "$RELAY_PORT" \
  --publish-prefix /g1_relay_operation \
  --operation-publish-prefix /g1_operation \
  --compressed-zmq-bind-endpoint "$FANOUT_ENDPOINT" \
  --save-latest-dir "$OUT/frames" --save-recent-count 3 \
  --qos-reliability best_effort --qos-depth 10 \
  >"$OUT/receiver.log" 2>&1 &
receiver_pid=$!

pose_tf_args=(
  --frame-subscribe-endpoint "$FANOUT_ENDPOINT"
  --robot-camera-config "$CAMERA_CONFIG"
  --allow-unvalidated-camera-extrinsic
  --map-reference-alignment "$MAP_ALIGNMENT"
  --allow-diagnostic-map-reference-alignment
  --source g1_d435i_tcp_read_only --require-live
  --output-dir "$OUT/pose_tf"
)
if [[ "${ENABLE_GROUND_CONSISTENCY_GATE:-1}" == 1 ]]; then
  pose_tf_args+=(
    --ground-consistency-gate
    --ground-gate-required-passes "${GROUND_GATE_REQUIRED_PASSES:-5}"
    --ground-gate-maximum-frames "${GROUND_GATE_MAXIMUM_FRAMES:-20}"
    --ground-gate-maximum-tilt-deg "${GROUND_GATE_MAXIMUM_TILT_DEG:-3.0}"
    --ground-gate-maximum-rms-m "${GROUND_GATE_MAXIMUM_RMS_M:-0.03}"
    --ground-gate-expected-z-m "${GROUND_GATE_EXPECTED_Z_M:-0.0}"
    --ground-gate-maximum-height-error-m "${GROUND_GATE_MAXIMUM_HEIGHT_ERROR_M:-0.15}"
  )
elif [[ "${ENABLE_GROUND_CONSISTENCY_GATE:-1}" != 0 ]]; then
  echo "ENABLE_GROUND_CONSISTENCY_GATE must be 0 or 1" >&2
  exit 2
fi
"$DREAM_PYTHON" "$ROOT/tools/run_g1_rgbd_pose_tf_bridge.py" \
  "${pose_tf_args[@]}" >"$OUT/pose_tf.log" 2>&1 &
pose_pid=$!

ssh "$G1_SSH" \
  "DREAM_HOST_IP=$DREAM_HOST_IP STREAM_PROFILE_MODE=operation_10hz RGBD_RELAY_PORT=$RELAY_PORT RGBD_CAPTURE_CONTROL_PORT=$CONTROL_PORT SENDER_SCRIPT=/home/dev/g1_rgbd_compressed_sender_operation_20260805.py OPERATION_TIMEOUT_SEC=$OPERATION_TIMEOUT_SEC bash /home/dev/run_g1_highres_rgbd_operation_20260805.sh" \
  >"$OUT/g1_camera_sender.log" 2>&1 &
remote_pid=$!

for _attempt in $(seq 1 80); do
  if "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" status \
      --host "$G1_IP" --port "$CONTROL_PORT" >"$OUT/control_status.json" 2>/dev/null; then
    control_ready=1
    break
  fi
  if ! kill -0 "$remote_pid" 2>/dev/null; then break; fi
  sleep 0.5
done
if [[ "$control_ready" != 1 ]]; then
  echo "G1 RGB-D endpoint did not become ready; see $OUT/g1_camera_sender.log" >&2
  exit 4
fi
sleep 1
"$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" start \
  --host "$G1_IP" --port "$CONTROL_PORT" \
  --fps 10 --width 640 --height 360 --jpeg-quality 80 \
  --timeout-sec "$OPERATION_TIMEOUT_SEC" >"$OUT/control_start.json"

echo "G1 nvblox RGB-D source is live: /g1_operation/* and /g1_nvblox/camera_pose"
echo "Output: $OUT"
echo "DIAGNOSTIC: camera extrinsic and map_T_odom are not formal surveyed calibrations."
while kill -0 "$receiver_pid" 2>/dev/null \
    && kill -0 "$pose_pid" 2>/dev/null \
    && kill -0 "$remote_pid" 2>/dev/null; do
  sleep 1
done
echo "a live-source component exited unexpectedly" >&2
exit 4
