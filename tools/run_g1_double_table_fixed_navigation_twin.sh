#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
VIEWPOINTS="${G1_REVIEWED_INSPECTION_VIEWPOINTS:-$ROOT/configs/navigation/g1_reviewed_inspection_viewpoints.yaml}"

: "${DREAM_HOST_IP:?请设置感知主机地址 DREAM_HOST_IP}"
: "${SONIC_REAL_CONTROL_ACK:?确认实体急停和保护人员就绪后设置 PHYSICAL_ESTOP_READY}"
: "${G1_DOUBLE_TABLE_AUTONOMY_ACK:?设置 DOUBLE_TABLE_1_PLUS_1_AUTONOMY_WITH_PHYSICAL_ESTOP_READY}"

if [[ "$SONIC_REAL_CONTROL_ACK" != PHYSICAL_ESTOP_READY ]]; then
  echo "[double-table-navigation] FAIL-CLOSED: SONIC_REAL_CONTROL_ACK 不正确。" >&2
  exit 2
fi
if [[ "$G1_DOUBLE_TABLE_AUTONOMY_ACK" != DOUBLE_TABLE_1_PLUS_1_AUTONOMY_WITH_PHYSICAL_ESTOP_READY ]]; then
  echo "[double-table-navigation] FAIL-CLOSED: G1_DOUBLE_TABLE_AUTONOMY_ACK 不正确。" >&2
  exit 2
fi

"$PYTHON" "$ROOT/tools/validate_g1_reviewed_inspection_viewpoints.py" \
  --bundle "$BUNDLE" --viewpoints "$VIEWPOINTS"

export ROBOT_CAMERA_CONFIG="${ROBOT_CAMERA_CONFIG:-$ROOT/configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml}"
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC="${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-1}"
export FORMAL_ACCEPTANCE="${FORMAL_ACCEPTANCE:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export G1_NAVIGATION_TEST_MODE="${G1_NAVIGATION_TEST_MODE:-UNREVIEWED_2D_MAP_WITH_PHYSICAL_ESTOP}"
export G1_FIXED_COARSE_BUNDLE="$BUNDLE"
export G1_REVIEWED_INSPECTION_VIEWPOINTS="$VIEWPOINTS"
export G1_INSPECTION_OBJECT_ORDER=table_1,table_2
export G1_TABLE_1_REQUIRED_VIEWS=1
export G1_TABLE_2_REQUIRED_VIEWS=1
export G1_POST_INSPECTION_HOLD_SEC=10
export G1_SESSION_NAVIGATION_ROBOT_RADIUS_M="${G1_SESSION_NAVIGATION_ROBOT_RADIUS_M:-0.30}"
export G1_SESSION_NAVIGATION_CONTRACT_READY_TIMEOUT_SEC="${G1_SESSION_NAVIGATION_CONTRACT_READY_TIMEOUT_SEC:-900}"
export G1_SESSION_NAVIGATION_STARTUP_TIMEOUT_SEC="${G1_SESSION_NAVIGATION_STARTUP_TIMEOUT_SEC:-930}"
export DURATION_SEC="${DURATION_SEC:-1800}"

echo "[double-table-navigation] 固定任务：table_1 V1→table_2 V1。"
echo "[double-table-navigation] 每点到位细检/可乐罐 6D 同步并停留 10 秒；不会自动改换人工位姿。"
echo "[double-table-navigation] 固定位姿仍须通过本次会话图的已知自由区、膨胀和全路径门禁。"

exec bash "$ROOT/tools/run_g1_reviewed_navigation_all_from_perception_host.sh"
