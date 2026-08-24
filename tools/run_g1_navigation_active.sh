#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

: "${OUTPUT_DIR:?Set OUTPUT_DIR for the active navigation audit artifacts}"
: "${MAP_SESSION_ID:?Set MAP_SESSION_ID to the live DREAM map session}"
: "${DISPATCH_ENABLE_FILE:?Set DISPATCH_ENABLE_FILE to the full-stack gate path}"
: "${CONTROLLER_READY_FILE:?Set CONTROLLER_READY_FILE to the Token readiness gate path}"

COMMAND=(
  /usr/bin/python3
  "${PROJECT_ROOT}/tools/g1_navigation_active_bridge.py"
  --output-dir "${OUTPUT_DIR}"
  --duration-sec "${DURATION_SEC:-0}"
  --map-session-id "${MAP_SESSION_ID}"
  --dispatch-enable-file "${DISPATCH_ENABLE_FILE}"
  --controller-ready-file "${CONTROLLER_READY_FILE}"
  --path-accept-timeout-sec "${PATH_ACCEPT_TIMEOUT_SEC:-8}"
  --goal-result-guard-sec "${GOAL_RESULT_GUARD_SEC:-0.25}"
  --goal-timeout-sec "${GOAL_TIMEOUT_SEC:-240}"
)

if [[ -n "${HANDOFF_MANIFEST:-}" ]]; then
  COMMAND+=(--handoff-manifest "${HANDOFF_MANIFEST}")
fi
if [[ -n "${INSPECTION_HOLD_FILE:-}" ]]; then
  COMMAND+=(--inspection-hold-file "${INSPECTION_HOLD_FILE}")
fi
if [[ "${REQUIRE_INSPECTION_HOLD_HANDSHAKE:-1}" == 0 ]]; then
  COMMAND+=(--no-require-inspection-hold-handshake)
elif [[ "${REQUIRE_INSPECTION_HOLD_HANDSHAKE:-1}" != 1 ]]; then
  echo "REQUIRE_INSPECTION_HOLD_HANDSHAKE must be 0 or 1" >&2
  exit 2
fi
if [[ "${GENERATE_FRONTIER:-1}" == 0 ]]; then
  COMMAND+=(--no-generate-frontier)
elif [[ "${GENERATE_FRONTIER:-1}" != 1 ]]; then
  echo "GENERATE_FRONTIER must be 0 or 1" >&2
  exit 2
fi

cd "${PROJECT_ROOT}"
exec "${COMMAND[@]}"
