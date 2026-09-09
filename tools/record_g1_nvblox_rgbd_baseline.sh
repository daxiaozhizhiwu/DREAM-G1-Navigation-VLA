#!/usr/bin/env bash
set -eo pipefail

# Read-only capture of the exact RGB-D + timestamp-matched pose inputs used by
# the G1 nvblox profile.  This script never publishes robot motion commands.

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
CAPTURE_SEC="${CAPTURE_SEC:-12}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_nvblox_p0_rgbd_$STAMP}"

if [[ -e "$OUT" ]]; then
  echo "refusing existing output path: $OUT" >&2
  exit 2
fi
if [[ ! -f "$CAMERA_CONFIG" || ! -f "$MAP_ALIGNMENT" ]]; then
  echo "camera config or map alignment is missing" >&2
  exit 2
fi
mkdir -p "$OUT/frames" "$OUT/pose_tf"

receiver_pid=""
pose_pid=""
bag_pid=""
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
  for pid in "$bag_pid" "$pose_pid" "$receiver_pid" "$remote_pid"; do
    if [[ -n "$pid" ]]; then
      kill -INT "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$bag_pid" "$pose_pid" "$receiver_pid" "$remote_pid"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM HUP

"$DREAM_PYTHON" "$ROOT/tools/g1_rgbd_compressed_receiver.py" \
  --bind "$DREAM_HOST_IP" \
  --port "$RELAY_PORT" \
  --publish-prefix /g1_relay_operation \
  --operation-publish-prefix /g1_operation \
  --compressed-zmq-bind-endpoint "$FANOUT_ENDPOINT" \
  --save-latest-dir "$OUT/frames" \
  --save-recent-count 3 \
  --qos-reliability best_effort \
  --qos-depth 10 >"$OUT/receiver.log" 2>&1 &
receiver_pid=$!

pose_args=(
  --frame-subscribe-endpoint "$FANOUT_ENDPOINT"
  --robot-camera-config "$CAMERA_CONFIG"
  --map-reference-alignment "$MAP_ALIGNMENT"
  --source g1_d435i_tcp_read_only
  --require-live
  --output-dir "$OUT/pose_tf"
)
if [[ "${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-1}" == 1 ]]; then
  pose_args+=(--allow-unvalidated-camera-extrinsic)
fi
if [[ "${ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT:-1}" == 1 ]]; then
  pose_args+=(--allow-diagnostic-map-reference-alignment)
fi
"$DREAM_PYTHON" "$ROOT/tools/run_g1_rgbd_pose_tf_bridge.py" \
  "${pose_args[@]}" >"$OUT/pose_tf.log" 2>&1 &
pose_pid=$!

ssh "$G1_SSH" \
  "DREAM_HOST_IP=$DREAM_HOST_IP STREAM_PROFILE_MODE=operation_10hz RGBD_RELAY_PORT=$RELAY_PORT RGBD_CAPTURE_CONTROL_PORT=$CONTROL_PORT SENDER_SCRIPT=/home/dev/g1_rgbd_compressed_sender_operation_20260805.py OPERATION_TIMEOUT_SEC=$((CAPTURE_SEC + 20)) bash /home/dev/run_g1_highres_rgbd_operation_20260805.sh" \
  >"$OUT/g1_camera_sender.log" 2>&1 &
remote_pid=$!

for _attempt in $(seq 1 80); do
  if "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" status \
      --host "$G1_IP" --port "$CONTROL_PORT" >"$OUT/control_status.json" 2>/dev/null; then
    control_ready=1
    break
  fi
  if ! kill -0 "$remote_pid" 2>/dev/null; then
    break
  fi
  sleep 0.5
done
if [[ "$control_ready" != 1 ]]; then
  echo "G1 RGB-D endpoint did not become ready; see $OUT/g1_camera_sender.log" >&2
  exit 4
fi

sleep 1
ros2 bag record -s mcap --max-cache-size 1073741824 -o "$OUT/rosbag" \
  /g1_operation/color/image_raw \
  /g1_operation/depth/image_rect_raw \
  /g1_operation/color/camera_info \
  /g1_operation/depth/camera_info \
  /g1_nvblox/camera_pose \
  /tf >"$OUT/rosbag.log" 2>&1 &
bag_pid=$!
sleep 1

"$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" start \
  --host "$G1_IP" --port "$CONTROL_PORT" \
  --fps 10 --width 640 --height 360 --jpeg-quality 80 \
  --timeout-sec "$((CAPTURE_SEC + 5))" >"$OUT/control_start.json"
sleep "$CAPTURE_SEC"
"$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" stop \
  --host "$G1_IP" --port "$CONTROL_PORT" >"$OUT/control_stop.json" || true

kill -INT "$bag_pid" 2>/dev/null || true
wait "$bag_pid" || true
bag_pid=""
kill -INT "$pose_pid" 2>/dev/null || true
wait "$pose_pid" || true
pose_pid=""

"$DREAM_PYTHON" "$ROOT/tools/audit_nvblox_rosbag.py" "$OUT/rosbag" \
  --mode rgbd \
  --source-label g1_d435i_tcp_read_only_with_timestamp_matched_dog_odom \
  --output "$OUT/input_audit.json" | tee "$OUT/input_audit.log"

echo "LIMITATION: map alignment is diagnostic identity, not surveyed."
echo "LIMITATION: camera extrinsic is not physically validated complete 6-DoF."
echo "LIMITATION: this capture does not contain LiDAR and does not run nvblox."
echo "P0 RGB-D baseline: $OUT"
