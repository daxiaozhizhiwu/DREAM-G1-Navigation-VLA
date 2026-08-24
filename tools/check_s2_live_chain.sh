#!/usr/bin/env bash
# Bounded read-only acceptance check for the running S2 GPU relay/Rerun chain.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="${1:-}"
if [[ -z "${RUN_DIR}" && -r /tmp/s2_gpu_live_current_run ]]; then
  RUN_DIR="$(tr -d '\r\n' </tmp/s2_gpu_live_current_run)"
fi
if [[ -z "${RUN_DIR}" || ! -d "${RUN_DIR}" ]]; then
  echo "[s2-live-check] 请传入 run 目录，或先启动 run_s2_gpu_readonly_rerun.sh" >&2
  exit 2
fi

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=44
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DISABLE_DAEMON=1
export CYCLONEDDS_URI="file://${ROOT}/configs/robots/s2_gpu_wifi_cyclonedds.xml"

for process_pattern in \
  '[s]2_nav_state_relay_receiver.py' \
  '[s]2_camera_tcp_receiver.py' \
  '[s]2_shadow_live_rerun.py'; do
  if ! pgrep -f "${process_pattern}" >/dev/null; then
    echo "[s2-live-check] 缺少进程: ${process_pattern}" >&2
    exit 1
  fi
done

echo "[s2-live-check] 等待 session/map/pose/camera 四类真实数据"
timeout 30 ros2 topic echo /s2_relay/session_state --once >/dev/null
timeout 30 ros2 topic echo /s2_relay/map --once >/dev/null
timeout 30 ros2 topic echo /s2_relay/global_odom --once >/dev/null
timeout 60 ros2 topic echo /s2_relay/camera_audit --once >/dev/null

if [[ ! -s "${RUN_DIR}/camera_receiver.jsonl" ]]; then
  echo "[s2-live-check] receiver 尚未落盘任何通过地图绑定的相机帧" >&2
  exit 1
fi
if [[ ! -s "${RUN_DIR}/rerun_frames.jsonl" ]]; then
  echo "[s2-live-check] Rerun 尚未消费任何同步 RGB-D 帧" >&2
  exit 1
fi

camera_frames="$(wc -l <"${RUN_DIR}/camera_receiver.jsonl")"
rerun_frames="$(wc -l <"${RUN_DIR}/rerun_frames.jsonl")"
echo "[s2-live-check] PASS"
echo "[s2-live-check] camera receiver accepted frames: ${camera_frames}"
echo "[s2-live-check] Rerun synchronized frames: ${rerun_frames}"
echo "[s2-live-check] run directory: ${RUN_DIR}"
