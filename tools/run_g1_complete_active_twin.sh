#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"

: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to this perception host Wi-Fi address}"
: "${ROBOT_CAMERA_CONFIG:?Set ROBOT_CAMERA_CONFIG to the validated base_T_camera YAML}"
: "${SONIC_REAL_CONTROL_ACK:?Set only after physical E-stop/fall protection/route safety checks}"

# Fail before requesting an API key when another navigation/Token/SONIC
# session is already using either host.  This audit is read-only and never
# stops the other session.
/usr/bin/python3 "${ROOT}/tools/check_g1_teleop_isolation.py" \
  --nav-host "${NAV_HOST:-192.168.0.194}" \
  --nav-user "${NAV_USER:-lgj_4090}" \
  --nav-ssh-key "${NAV_SSH_KEY:-/home/dream/.ssh/id_ed25519}" \
  --g1-ssh "${G1_SSH:-g1-dream}"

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

exec /usr/bin/python3 "${ROOT}/tools/g1_complete_active_twin.py" \
  --duration-sec "${DURATION_SEC:-1800}" \
  --output-dir "${OUTPUT_DIR:-${ROOT}/debug/g1_complete_active_twin_${STAMP}}" \
  --navigation-ready-timeout-sec "${NAVIGATION_READY_TIMEOUT_SEC:-1200}" \
  --full-stack-ready-timeout-sec "${FULL_STACK_READY_TIMEOUT_SEC:-420}" \
  --operator-enable-timeout-sec "${OPERATOR_ENABLE_TIMEOUT_SEC:-600}" \
  --navigation-shutdown-budget-sec "${NAVIGATION_SHUTDOWN_BUDGET_SEC:-900}"
