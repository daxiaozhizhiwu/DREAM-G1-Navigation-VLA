#!/usr/bin/env bash
set -eo pipefail

# Read-only G1 fixed-wall ChArUco + synchronized Faster-LIO pose capture.
# Robot movement remains under the operator's independent teleoperation device.

source /opt/ros/humble/setup.bash
set -u

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
G1_SSH="${G1_SSH:-g1-dream}"
G1_IP="${G1_IP:-192.168.0.240}"
: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to the address reachable from G1}"

RELAY_PORT="${RGBD_RELAY_PORT:-56150}"
CONTROL_PORT="${RGBD_CONTROL_PORT:-56151}"
FANOUT_ENDPOINT="${RGBD_FANOUT_ENDPOINT:-tcp://127.0.0.1:56152}"
POSE_UDP_PORT="${POSE_UDP_PORT:-56034}"
REQUIRED_SAMPLES="${REQUIRED_SAMPLES:-8}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_charuco_extrinsic_calibration_$STAMP}"

if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
  echo "No graphical display is available; run from the G1 perception desktop terminal." >&2
  exit 2
fi
if [[ -e "$OUT" ]]; then
  echo "Refusing existing output directory: $OUT" >&2
  exit 2
fi
if ss -H -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "(:|\.)${RELAY_PORT}$"; then
  echo "Local RGB-D relay port $RELAY_PORT is occupied." >&2
  exit 3
fi
existing="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$G1_SSH" \
  "pgrep -af '/home/dev/run_g1_highres_[r]gbd|g1_rgbd_compressed_[s]ender|realsense2_camera_[n]ode.*g1_d435i'" 2>/dev/null || true)"
if [[ -n "$existing" ]]; then
  echo "A G1 D435i relay is already active; close it before calibration:" >&2
  echo "$existing" >&2
  exit 3
fi

mkdir -p "$OUT/frames"
receiver_pid=""
remote_pid=""
control_ready=0
remote_pose_pid=""
pose_run_id="g1_charuco_${STAMP}_$$"
cleanup() {
  trap - EXIT INT TERM HUP
  if [[ "$control_ready" == 1 ]]; then
    "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" stop \
      --host "$G1_IP" --port "$CONTROL_PORT" >/dev/null 2>&1 || true
    "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" shutdown \
      --host "$G1_IP" --port "$CONTROL_PORT" >/dev/null 2>&1 || true
  fi
  [[ -n "$remote_pid" ]] && kill -INT "$remote_pid" 2>/dev/null || true
  [[ -n "$receiver_pid" ]] && kill -INT "$receiver_pid" 2>/dev/null || true
  [[ -n "$remote_pid" ]] && wait "$remote_pid" 2>/dev/null || true
  [[ -n "$receiver_pid" ]] && wait "$receiver_pid" 2>/dev/null || true
  if [[ -n "$remote_pose_pid" ]]; then
    ssh -o BatchMode=yes "$G1_SSH" \
      "kill -INT -- -$remote_pose_pid 2>/dev/null || true; sleep 1; kill -TERM -- -$remote_pose_pid 2>/dev/null || true; rm -f /tmp/g1_charuco_calibration/$pose_run_id/pose.pid /tmp/g1_charuco_calibration/$pose_run_id/pose.log; rmdir /tmp/g1_charuco_calibration/$pose_run_id 2>/dev/null || true" \
      >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM HUP

pose_start="$(ssh -o BatchMode=yes "$G1_SSH" bash -s -- \
  "$pose_run_id" "$DREAM_HOST_IP" "$POSE_UDP_PORT" <<'REMOTE_POSE'
set -Eeuo pipefail
run_id="$1"
host_ip="$2"
port="$3"
remote_dir="/tmp/g1_charuco_calibration/$run_id"
mkdir -p "$remote_dir"
setsid bash -lc '
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=50
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export ROS_DISABLE_DAEMON=1
  unset ROS_LOCALHOST_ONLY
  export CYCLONEDDS_URI="<CycloneDDS><Domain><General><AllowMulticast>spdp</AllowMulticast><Interfaces><NetworkInterface name=\"eth10\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
  exec /usr/bin/python3 /home/dev/g1_odom_udp_sender.py \
    --odom-topic /localization/odom --host "$1" --port "$2" \
    --qos-reliability best_effort --max-send-hz 20 --timestamp-mode wall
' g1-charuco-pose "$host_ip" "$port" >"$remote_dir/pose.log" 2>&1 < /dev/null &
pid="$!"
printf '%s\n' "$pid" >"$remote_dir/pose.pid"
sleep 1
kill -0 "$pid"
printf '%s\n' "$pid"
REMOTE_POSE
)"
remote_pose_pid="$(printf '%s\n' "$pose_start" | tail -n 1)"
if [[ ! "$remote_pose_pid" =~ ^[0-9]+$ ]]; then
  echo "Failed to start the read-only map pose relay: $pose_start" >&2
  exit 4
fi

"$DREAM_PYTHON" "$ROOT/tools/g1_rgbd_compressed_receiver.py" \
  --bind "$DREAM_HOST_IP" --port "$RELAY_PORT" \
  --publish-prefix /g1_charuco_calibration \
  --compressed-zmq-bind-endpoint "$FANOUT_ENDPOINT" \
  --save-latest-dir "$OUT/frames" --save-recent-count 3 \
  --qos-reliability best_effort --qos-depth 1 \
  >"$OUT/receiver.log" 2>&1 &
receiver_pid=$!

ssh "$G1_SSH" \
  "DREAM_HOST_IP=$DREAM_HOST_IP STREAM_PROFILE_MODE=operation_10hz ODOM_TOPIC=/localization/odom ODOM_QOS_RELIABILITY=best_effort RGBD_RELAY_PORT=$RELAY_PORT RGBD_CAPTURE_CONTROL_PORT=$CONTROL_PORT SENDER_SCRIPT=/home/dev/g1_rgbd_compressed_sender_operation_20260805.py OPERATION_TIMEOUT_SEC=3600 bash /home/dev/run_g1_highres_rgbd_operation_20260805.sh" \
  >"$OUT/g1_camera_sender.log" 2>&1 &
remote_pid=$!

echo "[charuco] Read-only camera/pose relay starting; no motion command will be sent."
for _attempt in $(seq 1 80); do
  if "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" status \
      --host "$G1_IP" --port "$CONTROL_PORT" >"$OUT/control_status.json" 2>/dev/null; then
    control_ready=1
    break
  fi
  kill -0 "$remote_pid" 2>/dev/null || break
  sleep 0.5
done
if [[ "$control_ready" != 1 ]]; then
  echo "D435i endpoint did not become ready: $OUT/g1_camera_sender.log" >&2
  tail -n 60 "$OUT/g1_camera_sender.log" >&2 || true
  exit 4
fi
sleep 1
"$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" start \
  --host "$G1_IP" --port "$CONTROL_PORT" \
  --fps 10 --width 640 --height 360 --jpeg-quality 90 --timeout-sec 3600 \
  >"$OUT/control_start.json"

echo "[charuco] Keep the wall board and camera mount fixed."
echo "[charuco] At each stable robot pose, wait for green READY and press Space once."
echo "[charuco] Output: $OUT"
"$DREAM_PYTHON" "$ROOT/tools/capture_g1_charuco_extrinsic.py" \
  --subscribe-endpoint "$FANOUT_ENDPOINT" \
  --pose-udp-port "$POSE_UDP_PORT" \
  --output-dir "$OUT/capture" \
  --required-samples "$REQUIRED_SAMPLES"

echo "[charuco] Capture complete: $OUT/capture/capture_report.json"
