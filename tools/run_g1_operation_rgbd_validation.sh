#!/usr/bin/env bash
set -eo pipefail

# Read-only G1 D435i -> compressed WiFi -> ROS operation topics ->
# FoundationPose/decode-profile acceptance runner.  It uses alternate ports by
# default so the established 56020 mapping receiver can remain untouched.

source /opt/ros/humble/setup.bash
set -u

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
G1_SSH="${G1_SSH:-g1-dream}"
G1_IP="${G1_IP:-192.168.0.240}"
: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to the host address reachable from G1}"

RELAY_PORT="${RGBD_RELAY_PORT:-56120}"
CONTROL_PORT="${RGBD_CONTROL_PORT:-56121}"
FANOUT_ENDPOINT="${RGBD_FANOUT_ENDPOINT:-tcp://127.0.0.1:56122}"
ESTIMATE_ENDPOINT="${FOUNDATIONPOSE_ESTIMATE_ENDPOINT:-tcp://127.0.0.1:56123}"
MAX_FRAMES="${MAX_FRAMES:-100}"
OPERATION_TIMEOUT_SEC="${OPERATION_TIMEOUT_SEC:-30}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_operation_rgbd_validation_$STAMP}"

if [[ -e "$OUT" ]]; then
  echo "refusing existing output directory: $OUT" >&2
  exit 2
fi
mkdir -p "$OUT/profile" "$OUT/frames"

receiver_pid=""
profile_pid=""
remote_pid=""
relay_ready=0
cleanup() {
  trap - EXIT INT TERM
  if [[ "$relay_ready" == 1 ]]; then
    conda run -n dream python "$ROOT/tools/control_g1_rgbd_stream.py" shutdown \
      --host "$G1_IP" --port "$CONTROL_PORT" >/dev/null 2>&1 || true
  fi
  for pid in "$profile_pid" "$receiver_pid" "$remote_pid"; do
    if [[ -n "$pid" ]]; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$profile_pid" "$receiver_pid" "$remote_pid"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

conda run -n dream python "$ROOT/tools/g1_rgbd_compressed_receiver.py" \
  --bind "$DREAM_HOST_IP" \
  --port "$RELAY_PORT" \
  --publish-prefix /g1_relay_operation \
  --operation-publish-prefix /g1_operation \
  --compressed-zmq-bind-endpoint "$FANOUT_ENDPOINT" \
  --save-latest-dir "$OUT/frames" \
  --save-recent-count 3 \
  --qos-reliability best_effort \
  --qos-depth 1 \
  >"$OUT/receiver.log" 2>&1 &
receiver_pid=$!

profile_args=(
  --frame-subscribe-endpoint "$FANOUT_ENDPOINT"
  --estimate-bind-endpoint "$ESTIMATE_ENDPOINT"
  --output-dir "$OUT/profile"
  --max-frames "$MAX_FRAMES"
  --idle-timeout-sec "$OPERATION_TIMEOUT_SEC"
)
if [[ -n "${TARGET_CONFIG:-}" ]]; then
  profile_args+=(--target-config "$TARGET_CONFIG")
fi
if [[ -n "${FOUNDATIONPOSE_STATE_ENDPOINT:-}" ]]; then
  profile_args+=(--state-bind-endpoint "$FOUNDATIONPOSE_STATE_ENDPOINT")
fi
if [[ -n "${ROBOT_CAMERA_CONFIG:-}" ]]; then
  profile_args+=(--robot-camera-config "$ROBOT_CAMERA_CONFIG")
fi
if [[ -n "${MAP_REFERENCE_ALIGNMENT:-}" ]]; then
  profile_args+=(--map-reference-alignment "$MAP_REFERENCE_ALIGNMENT")
fi
if [[ "${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-0}" == 1 ]]; then
  profile_args+=(--allow-unvalidated-camera-extrinsic)
fi
if [[ "${ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT:-0}" == 1 ]]; then
  profile_args+=(--allow-diagnostic-map-reference-alignment)
fi

conda run -n foundationpose python "$ROOT/tools/run_g1_foundationpose_operation_service.py" \
  "${profile_args[@]}" >"$OUT/profile.log" 2>&1 &
profile_pid=$!

ssh "$G1_SSH" \
  "DREAM_HOST_IP=$DREAM_HOST_IP STREAM_PROFILE_MODE=operation_10hz RGBD_RELAY_PORT=$RELAY_PORT RGBD_CAPTURE_CONTROL_PORT=$CONTROL_PORT SENDER_SCRIPT=/home/dev/g1_rgbd_compressed_sender_operation_20260805.py OPERATION_TIMEOUT_SEC=$OPERATION_TIMEOUT_SEC bash /home/dev/run_g1_highres_rgbd_operation_20260805.sh" \
  >"$OUT/g1_camera_sender.log" 2>&1 &
remote_pid=$!

ready=0
for _attempt in $(seq 1 60); do
  if conda run -n dream python "$ROOT/tools/control_g1_rgbd_stream.py" status \
      --host "$G1_IP" --port "$CONTROL_PORT" >"$OUT/control_status.json" 2>/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "$remote_pid" 2>/dev/null; then
    break
  fi
  sleep 0.5
done
if [[ "$ready" != 1 ]]; then
  echo "G1 RGB-D control endpoint did not become ready; see $OUT/g1_camera_sender.log" >&2
  exit 4
fi
relay_ready=1

# Allow the PUB/SUB subscription to settle before the bounded stream starts.
sleep 1
conda run -n dream python "$ROOT/tools/control_g1_rgbd_stream.py" start \
  --host "$G1_IP" --port "$CONTROL_PORT" \
  --fps 10 --width 640 --height 360 --jpeg-quality 80 \
  --timeout-sec "$OPERATION_TIMEOUT_SEC" >"$OUT/control_start.json"

set +e
wait "$profile_pid"
profile_status=$?
set -e
profile_pid=""
conda run -n dream python "$ROOT/tools/control_g1_rgbd_stream.py" stop \
  --host "$G1_IP" --port "$CONTROL_PORT" >"$OUT/control_stop.json" || true
conda run -n dream python "$ROOT/tools/control_g1_rgbd_stream.py" shutdown \
  --host "$G1_IP" --port "$CONTROL_PORT" >"$OUT/control_shutdown.json" || true
relay_ready=0
for _attempt in $(seq 1 20); do
  if ! kill -0 "$remote_pid" 2>/dev/null; then
    break
  fi
  sleep 0.25
done
if kill -0 "$remote_pid" 2>/dev/null; then
  kill "$remote_pid" 2>/dev/null || true
fi
wait "$remote_pid" 2>/dev/null || true
remote_pid=""

if [[ -f "$OUT/profile/report.json" ]]; then
  sed -n '1,240p' "$OUT/profile/report.json"
fi
echo "acceptance output: $OUT"
exit "$profile_status"
