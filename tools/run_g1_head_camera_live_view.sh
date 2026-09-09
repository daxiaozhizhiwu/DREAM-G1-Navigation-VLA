#!/usr/bin/env bash
set -eo pipefail

# Read-only G1 D435i RGB-D preview. This script never starts navigation or
# publishes robot motion commands. Ctrl+C closes the viewer and camera relay.

source /opt/ros/humble/setup.bash
set -u

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
G1_SSH="${G1_SSH:-g1-dream}"
G1_IP="${G1_IP:-192.168.0.240}"
: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to the address reachable from G1}"

RELAY_PORT="${RGBD_RELAY_PORT:-56140}"
CONTROL_PORT="${RGBD_CONTROL_PORT:-56141}"
FANOUT_ENDPOINT="${RGBD_FANOUT_ENDPOINT:-tcp://127.0.0.1:56142}"
FPS="${CAMERA_PREVIEW_FPS:-10}"
DURATION_SEC="${DURATION_SEC:-0}"
REMOTE_TIMEOUT_SEC="${OPERATION_TIMEOUT_SEC:-86400}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_head_camera_live_view_$STAMP}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage:
  DREAM_HOST_IP=192.168.0.185 bash tools/run_g1_head_camera_live_view.sh

Environment:
  CAMERA_PREVIEW_FPS=10   Preview frame rate
  DURATION_SEC=0          0 runs until Ctrl+C
  RGBD_RELAY_PORT=56140   Local TCP relay port
  RGBD_CONTROL_PORT=56141 G1 camera-control port

The window displays RGB above metric depth. No navigation or motion process is started.
EOF
  exit 0
fi

if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
  echo "No graphical display is available; run this command from the desktop terminal." >&2
  exit 2
fi
if ss -H -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "(:|\.)${RELAY_PORT}$"; then
  echo "Local RGB-D relay port $RELAY_PORT is already occupied." >&2
  exit 3
fi
if ssh -o BatchMode=yes -o ConnectTimeout=5 "$G1_SSH" \
    "pgrep -af '/home/dev/run_g1_highres_[r]gbd|g1_rgbd_compressed_[s]ender|realsense2_camera_[n]ode.*g1_d435i'" \
    >"/tmp/g1_head_camera_existing_$$.txt" 2>/dev/null; then
  echo "A G1 D435i relay is already active; refusing to interrupt it:" >&2
  sed -n '1,20p' "/tmp/g1_head_camera_existing_$$.txt" >&2
  rm -f "/tmp/g1_head_camera_existing_$$.txt"
  exit 3
fi
rm -f "/tmp/g1_head_camera_existing_$$.txt"

mkdir -p "$OUT/frames"
receiver_pid=""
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
  [[ -n "$remote_pid" ]] && kill -INT "$remote_pid" 2>/dev/null || true
  [[ -n "$receiver_pid" ]] && kill -INT "$receiver_pid" 2>/dev/null || true
  [[ -n "$remote_pid" ]] && wait "$remote_pid" 2>/dev/null || true
  [[ -n "$receiver_pid" ]] && wait "$receiver_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM HUP

"$DREAM_PYTHON" "$ROOT/tools/g1_rgbd_compressed_receiver.py" \
  --bind "$DREAM_HOST_IP" --port "$RELAY_PORT" \
  --publish-prefix /g1_head_camera_preview \
  --compressed-zmq-bind-endpoint "$FANOUT_ENDPOINT" \
  --save-latest-dir "$OUT/frames" --save-recent-count 1 \
  --qos-reliability best_effort --qos-depth 1 \
  >"$OUT/receiver.log" 2>&1 &
receiver_pid=$!

ssh "$G1_SSH" \
  "DREAM_HOST_IP=$DREAM_HOST_IP STREAM_PROFILE_MODE=operation_10hz RGBD_RELAY_PORT=$RELAY_PORT RGBD_CAPTURE_CONTROL_PORT=$CONTROL_PORT SENDER_SCRIPT=/home/dev/g1_rgbd_compressed_sender_operation_20260805.py OPERATION_TIMEOUT_SEC=$REMOTE_TIMEOUT_SEC bash /home/dev/run_g1_highres_rgbd_operation_20260805.sh" \
  >"$OUT/g1_camera_sender.log" 2>&1 &
remote_pid=$!

echo "[camera-view] Starting read-only D435i relay; waiting for the first frame..."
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
  echo "D435i control endpoint did not become ready. Log: $OUT/g1_camera_sender.log" >&2
  tail -n 40 "$OUT/g1_camera_sender.log" >&2 || true
  exit 4
fi

sleep 1
"$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" start \
  --host "$G1_IP" --port "$CONTROL_PORT" \
  --fps "$FPS" --width 640 --height 360 --jpeg-quality 85 \
  --timeout-sec "$REMOTE_TIMEOUT_SEC" >"$OUT/control_start.json"

echo "[camera-view] Live RGB-D window ready. Press Ctrl+C or close the window to stop."
echo "[camera-view] Latest RGB: $OUT/frames/rgb_latest.png"
viewer_args=(
  --subscribe-endpoint "$FANOUT_ENDPOINT"
  --window-title "G1 Head D435i Live - RGB / Depth"
  --report "$OUT/viewer_report.json"
)
if [[ "$DURATION_SEC" != 0 ]]; then
  viewer_args+=(--duration-sec "$DURATION_SEC")
fi
"$DREAM_PYTHON" "$ROOT/tools/run_g1_rgbd_fanout_viewer.py" "${viewer_args[@]}"
