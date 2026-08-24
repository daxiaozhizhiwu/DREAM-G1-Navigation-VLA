#!/usr/bin/env bash
set -eo pipefail

# Run on the computer physically connected to the D435i.  The conservative
# default is 1280x720 because the G1 USB hub disconnected repeatedly at
# 1920x1080 during the migration check.  Stable installations may override
# RGB_PROFILE/BURST_WIDTH/BURST_HEIGHT to 1920x1080.

source /opt/ros/humble/setup.bash
set -u

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_DISABLE_DAEMON=1
unset ROS_LOCALHOST_ONLY

: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to the mapping host IP, for example 10.11.32.63}"

SENDER_SCRIPT="${SENDER_SCRIPT:-/home/dev/g1_rgbd_compressed_sender.py}"
STREAM_PROFILE_MODE="${STREAM_PROFILE_MODE:-mapping_highres}"
CAMERA_FPS="${CAMERA_FPS:-15}"
CAMERA_SERIAL="${G1_D435I_SERIAL:-401622070679}"
if [[ "$STREAM_PROFILE_MODE" == "operation_10hz" ]]; then
  # G1's current USB2 camera path was measured below 10 Hz with a 1280x720
  # color source. Capture both streams at a supported 640x480x15 profile and
  # crop/resize the aligned pair to the requested 640x360 operation stream.
  RGB_PROFILE="${RGB_PROFILE:-640x480x${CAMERA_FPS}}"
  DEPTH_PROFILE="${DEPTH_PROFILE:-640x480x${CAMERA_FPS}}"
  BURST_WIDTH="${BURST_WIDTH:-640}"
  BURST_HEIGHT="${BURST_HEIGHT:-480}"
elif [[ "$STREAM_PROFILE_MODE" == "mapping_highres" ]]; then
  RGB_PROFILE="${RGB_PROFILE:-1280x720x${CAMERA_FPS}}"
  DEPTH_PROFILE="${DEPTH_PROFILE:-848x480x${CAMERA_FPS}}"
  BURST_WIDTH="${BURST_WIDTH:-1280}"
  BURST_HEIGHT="${BURST_HEIGHT:-720}"
else
  echo "unsupported STREAM_PROFILE_MODE: $STREAM_PROFILE_MODE" >&2
  exit 2
fi
REGULAR_WIDTH="${REGULAR_WIDTH:-640}"
REGULAR_HEIGHT="${REGULAR_HEIGHT:-360}"
SESSION_PIDFILE="${SESSION_PIDFILE:-}"

if [[ -n "$SESSION_PIDFILE" ]]; then
  mkdir -p "$(dirname -- "$SESSION_PIDFILE")"
  if [[ -s "$SESSION_PIDFILE" ]]; then
    previous_pid="$(cat "$SESSION_PIDFILE" 2>/dev/null || true)"
    if [[ "$previous_pid" =~ ^[0-9]+$ ]] && kill -0 "$previous_pid" 2>/dev/null; then
      echo "RGB-D session pidfile is already active: $SESSION_PIDFILE pid=$previous_pid" >&2
      exit 3
    fi
  fi
  printf '%s\n' "$$" > "$SESSION_PIDFILE"
fi

if [[ ! -f "$SENDER_SCRIPT" ]]; then
  echo "sender script not found: $SENDER_SCRIPT" >&2
  exit 2
fi

camera_pid=""
sender_pid=""
cleanup() {
  trap - EXIT INT TERM HUP
  if [[ -n "$sender_pid" ]]; then
    kill -TERM "$sender_pid" 2>/dev/null || true
    wait "$sender_pid" 2>/dev/null || true
  fi
  if [[ -n "$camera_pid" ]]; then
    # ros2 launch starts the camera node as a child. It runs in a dedicated
    # session so termination cannot leave the UVC node orphaned.
    kill -TERM -- "-$camera_pid" 2>/dev/null || true
    wait "$camera_pid" 2>/dev/null || true
  fi
  if [[ -n "$SESSION_PIDFILE" && -f "$SESSION_PIDFILE" ]] \
      && [[ "$(cat "$SESSION_PIDFILE" 2>/dev/null || true)" == "$$" ]]; then
    rm -f -- "$SESSION_PIDFILE"
  fi
}
trap cleanup EXIT INT TERM HUP

# The D435i is attached through the G1 USB2 hub.  After a ROS process is
# interrupted, its composite UVC interfaces can occasionally re-enumerate only
# partially, which makes librealsense report "No known base_stream".  usbreset
# is permitted for this device on the G1 and gives every run a clean composite
# enumeration without unplugging the camera.
if command -v usbreset >/dev/null 2>&1; then
  echo "[g1-highres] resetting RealSense USB composite device..."
  usbreset 8086:0b3a >/dev/null
  sleep 4
fi

ready=0
for camera_attempt in 1 2 3; do
  echo "[g1-highres] starting RealSense attempt ${camera_attempt}/3 (${RGB_PROFILE})..."
  setsid ros2 launch realsense2_camera rs_launch.py \
    camera_name:=g1_d435i \
    camera_namespace:=g1_camera \
    serial_no:="'$CAMERA_SERIAL'" \
    depth_module.depth_profile:="$DEPTH_PROFILE" \
    rgb_camera.color_profile:="$RGB_PROFILE" \
    enable_sync:=true \
    align_depth.enable:=true \
    pointcloud.enable:=false \
    enable_infra1:=false \
    enable_infra2:=false &
  camera_pid=$!

  for _topic_attempt in $(seq 1 40); do
    # The stock G1 ROS 2 daemon can remain alive with a dead rclpy context after
    # a camera restart. Query discovery directly so a stale daemon cannot turn
    # a healthy camera into a false readiness timeout.
    if ros2 topic list --no-daemon --spin-time 1 2>/dev/null \
        | grep -qx '/g1_camera/g1_d435i/aligned_depth_to_color/image_raw'; then
      ready=1
      break
    fi
    if ! kill -0 "$camera_pid" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done

  if [[ "$ready" == 1 ]]; then
    break
  fi

  echo "[g1-highres] RealSense attempt ${camera_attempt}/3 failed; releasing USB streams before retry" >&2
  kill -TERM -- "-$camera_pid" 2>/dev/null || true
  wait "$camera_pid" 2>/dev/null || true
  camera_pid=""
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "timed out waiting for aligned RGB-D topics after 3 attempts" >&2
  exit 4
fi

python3 "$SENDER_SCRIPT" \
  --host "$DREAM_HOST_IP" \
  --port "${RGBD_RELAY_PORT:-56020}" \
  --rgb-topic /g1_camera/g1_d435i/color/image_raw \
  --depth-topic /g1_camera/g1_d435i/aligned_depth_to_color/image_raw \
  --camera-info-topic /g1_camera/g1_d435i/color/camera_info \
  --keyframe-mode motion \
  --odom-topic "${ODOM_TOPIC:-/dog_odom}" \
  --odom-qos-reliability "${ODOM_QOS_RELIABILITY:-reliable}" \
  --keyframe-min-period-sec 0.30 \
  --keyframe-min-translation-m 0.06 \
  --keyframe-min-yaw-deg 8 \
  --keyframe-force-every-sec 2.0 \
  --regular-width "$REGULAR_WIDTH" \
  --regular-height "$REGULAR_HEIGHT" \
  --jpeg-quality 80 \
  --burst-width "$BURST_WIDTH" \
  --burst-height "$BURST_HEIGHT" \
  --burst-count 5 \
  --burst-interval-sec 0.35 \
  --burst-jpeg-quality 95 \
  --operation-fps "${OPERATION_FPS:-10}" \
  --operation-width "${OPERATION_WIDTH:-640}" \
  --operation-height "${OPERATION_HEIGHT:-360}" \
  --operation-jpeg-quality "${OPERATION_JPEG_QUALITY:-80}" \
  --operation-timeout-sec "${OPERATION_TIMEOUT_SEC:-120}" \
  --control-bind 0.0.0.0 \
  --control-port "${RGBD_CAPTURE_CONTROL_PORT:-56021}" \
  --max-depth-m 4.0 \
  --qos-reliability best_effort \
  --qos-depth 1 \
  --queue-size 12 &
sender_pid=$!
wait "$sender_pid"
sender_status=$?
sender_pid=""
exit "$sender_status"
