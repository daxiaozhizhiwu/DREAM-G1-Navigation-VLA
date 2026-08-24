#!/usr/bin/env bash
set -Eeo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# Some interactive shells export SHELLOPTS with nounset enabled. ROS Humble's
# generated setup accesses optional variables before defining them, so make
# the source boundary deterministic and restore strict mode immediately after.
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

RUN_TAG="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/debug/g1_navigation_shadow_${RUN_TAG}}"
DURATION_SEC="${DURATION_SEC:-0}"
MAP_SESSION_ID="${MAP_SESSION_ID:-}"
HANDOFF_MANIFEST="${HANDOFF_MANIFEST:-}"

COMMAND=(
  /usr/bin/python3
  "${PROJECT_ROOT}/tools/g1_navigation_shadow_bridge.py"
  --output-dir "${OUTPUT_DIR}"
  --duration-sec "${DURATION_SEC}"
)

if [[ -n "${MAP_SESSION_ID}" ]]; then
  COMMAND+=(--map-session-id "${MAP_SESSION_ID}")
fi
if [[ -n "${HANDOFF_MANIFEST}" ]]; then
  COMMAND+=(--handoff-manifest "${HANDOFF_MANIFEST}")
fi

echo "[g1-navigation-shadow] ROS_DOMAIN_ID=${ROS_DOMAIN_ID}"
echo "[g1-navigation-shadow] RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION}"
echo "[g1-navigation-shadow] output=${OUTPUT_DIR}"
echo "[g1-navigation-shadow] zero-motion mode: subscriptions + would-send JSON only"

cd "${PROJECT_ROOT}"
exec "${COMMAND[@]}"
