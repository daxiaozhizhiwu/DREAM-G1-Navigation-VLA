#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
DEFAULT_ROBOT_CAMERA_CONFIG="${ROOT}/configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml"

: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to this perception host Wi-Fi address}"

# The 2026-08-12 fixed-wall ChArUco + held-out ground candidate is the current
# field configuration for the manual-teleoperation mainline.  It is not marked
# as a formal metrology survey, so diagnostic permission is enabled only when
# this wrapper selected the default and FORMAL_ACCEPTANCE remains disabled.
camera_config_was_defaulted=0
if [[ -z "${ROBOT_CAMERA_CONFIG:-}" ]]; then
  ROBOT_CAMERA_CONFIG="$DEFAULT_ROBOT_CAMERA_CONFIG"
  camera_config_was_defaulted=1
fi
export ROBOT_CAMERA_CONFIG
export FORMAL_ACCEPTANCE="${FORMAL_ACCEPTANCE:-0}"
if [[ -z "${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-}" ]]; then
  if [[ "$camera_config_was_defaulted" == 1 && "$FORMAL_ACCEPTANCE" == 0 ]]; then
    ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1
  else
    ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=0
  fi
fi
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC
if [[ ! -f "$ROBOT_CAMERA_CONFIG" ]]; then
  echo "[complete-teleop] FAIL-CLOSED: camera config not found: $ROBOT_CAMERA_CONFIG" >&2
  exit 2
fi
if [[ "$FORMAL_ACCEPTANCE" == 1 && "$ALLOW_UNVALIDATED_CAMERA_EXTRINSIC" != 0 ]]; then
  echo "[complete-teleop] FAIL-CLOSED: formal acceptance forbids unvalidated camera extrinsics." >&2
  exit 2
fi

# Fail before requesting an API key or creating a run directory when the G1
# NX cannot be reached.  This performs authentication plus `true` only.
if ! G1_REACHABILITY_OUTPUT="$(
  ssh -o BatchMode=yes -o ConnectTimeout=6 \
    -o ServerAliveInterval=3 -o ServerAliveCountMax=1 \
    "${G1_SSH:-g1-dream}" true 2>&1
)"; then
  echo "[complete-teleop] FAIL-CLOSED: G1 NX (${G1_IP:-192.168.0.240}) 当前不可达；请先确认上电和 unitree-wifi_5G。" >&2
  echo "$G1_REACHABILITY_OUTPUT" >&2
  echo "[complete-teleop] 未请求 API Key、未创建运行目录、未发送运动指令。" >&2
  exit 4
fi

if [[ "${ENABLE_FINE_INSPECTION:-1}" == 1 && -z "${DASHSCOPE_API_KEY:-}" ]]; then
  if [[ ! -t 0 ]]; then
    echo "DASHSCOPE_API_KEY is required for fine inspection, but stdin is not interactive." >&2
    exit 2
  fi
  read -rsp "DashScope API Key（隐藏输入，仅保存在本次进程环境）: " DASHSCOPE_API_KEY
  printf '\n'
  if [[ -z "$DASHSCOPE_API_KEY" ]]; then
    echo "DashScope API Key must not be empty." >&2
    exit 2
  fi
  export DASHSCOPE_API_KEY
fi

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
# Isaac ROS nvblox in the host-network container can discover FastDDS
# endpoints on this workstation but does not receive their image payloads
# reliably.  CycloneDDS is the verified cross-container RGB-D/TF data path.
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DISABLE_DAEMON=1

if [[ "${G1_REUSE_NAVIGATION_TERMINAL1:-0}" == 1 ]]; then
  if [[ "${G1_REVIEWED_SESSION_NAVIGATION_MODE:-}" == live ]]; then
    echo "[complete-teleop] 模式：主动导航增量细检；复用已就绪的导航终端 1 感知源。"
    echo "[complete-teleop] 感知子进程不重复启动终端 2/3/4、Token/SONIC；它们由外层一键编排在重定位通过后启动。"
  else
    echo "[complete-teleop] 模式：人工遥操；复用已就绪的导航终端 1 感知源。"
    echo "[complete-teleop] 本程序不启动终端 2/3/4、Token/SONIC，也不取得 LiDAR 容器所有权。"
  fi
else
  echo "[complete-teleop] 模式：人工遥操；不连接导航主机，不启动 Token/SONIC。"
fi
if [[ "${G1_REVIEWED_SESSION_NAVIGATION_MODE:-}" == live ]]; then
  echo "[complete-teleop] 重定位和全栈门禁通过前保持派发锁定；通过后由外层导航编排器取得运动权限。"
else
  echo "[complete-teleop] 本程序没有运动发布器；请用已验收的独立遥操设备控制 G1。"
fi
echo "[complete-teleop] 相机外参：${ROBOT_CAMERA_CONFIG}"
if [[ "$ALLOW_UNVALIDATED_CAMERA_EXTRINSIC" == 1 ]]; then
  echo "[complete-teleop] 外参级别：现场 ChArUco+地面候选；FORMAL_ACCEPTANCE=0。"
fi

exec /usr/bin/python3 "${ROOT}/tools/g1_complete_teleop_twin.py" \
  --duration-sec "${DURATION_SEC:-1800}" \
  --output-dir "${OUTPUT_DIR:-${ROOT}/debug/g1_complete_teleop_twin_${STAMP}}" \
  --source-ready-timeout-sec "${SOURCE_READY_TIMEOUT_SEC:-240}" \
  --full-stack-ready-timeout-sec "${FULL_STACK_READY_TIMEOUT_SEC:-420}" \
  --source-shutdown-budget-sec "${SOURCE_SHUTDOWN_BUDGET_SEC:-600}"
