#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
RUN_DIR="${G1_INCREMENTAL_RUN_DIR:?请设置当前审核增量语义会话目录 G1_INCREMENTAL_RUN_DIR}"
BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
KEEP_OUTS="${G1_SESSION_KEEPOUTS:-$ROOT/configs/navigation/g1_reviewed_session_keepouts.yaml}"
REVIEWED_VIEWPOINTS="${G1_REVIEWED_INSPECTION_VIEWPOINTS:-}"
OUTPUT_DIR="${G1_SESSION_NAVIGATION_OUTPUT_DIR:-$RUN_DIR/session_navigation_live}"
SESSION_ID="${G1_SESSION_NAVIGATION_ID:-$(basename "$RUN_DIR")}"
: "${DISPATCH_ENABLE_FILE:?请设置本次会话专用 DISPATCH_ENABLE_FILE（启动时必须不存在）}"
: "${DREAM_NAVIGATION_LIVE_API_ACK:?仅在实体急停、保护人员和导航操作台就绪后设置正式确认}"

if [[ "$DREAM_NAVIGATION_LIVE_API_ACK" != OFFICIAL_HIGH_LEVEL_API_AND_PHYSICAL_ESTOP_READY ]]; then
  echo "[session-navigation-live] FAIL-CLOSED: 实发确认字符串不正确。" >&2
  exit 2
fi
if [[ -e "$DISPATCH_ENABLE_FILE" ]]; then
  echo "[session-navigation-live] FAIL-CLOSED: 启动前发现旧派发门：$DISPATCH_ENABLE_FILE" >&2
  exit 2
fi

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

echo "[session-navigation-live] 正式高层 API 支线；感知侧不发布 cmd_vel、Token、SONIC 或 Unitree 指令。"
echo "[session-navigation-live] 启动时派发锁定：$DISPATCH_ENABLE_FILE 不存在。"
echo "[session-navigation-live] 只有导航操作台解锁、网关 ready、全栈门禁和显式派发文件同时成立才发送目标。"

keepout_args=(--require-reviewed-keepouts)
if [[ "${REQUIRE_REVIEWED_KEEPOUTS:-1}" == 0 ]]; then
  keepout_args=(--no-require-reviewed-keepouts)
  echo "[session-navigation-live] TEST-ONLY：keepout 审核门已旁路；未知区仍阻塞，起点/膨胀/全路径门禁保持。"
fi

exec "$PYTHON" "$ROOT/tools/g1_reviewed_session_navigation_bridge.py" \
  --bundle "$BUNDLE" \
  --lidar-map-yaml "$RUN_DIR/lidar_nav_map_latest.yaml" \
  --lidar-map-pgm "$RUN_DIR/lidar_nav_map_latest.pgm" \
  --lidar-map-json "$RUN_DIR/lidar_nav_map_latest.json" \
  --relocalization-result "$RUN_DIR/relocalization_result.json" \
  --keepouts "$KEEP_OUTS" \
  --reviewed-viewpoints "$REVIEWED_VIEWPOINTS" \
  "${keepout_args[@]}" \
  --output-dir "$OUTPUT_DIR" \
  --consumer-output-dir "$RUN_DIR" \
  --session-id "$SESSION_ID" \
  --object-order "${G1_INSPECTION_OBJECT_ORDER:-table_1,table_2}" \
  --table-1-views "${G1_TABLE_1_REQUIRED_VIEWS:-1}" \
  --table-2-views "${G1_TABLE_2_REQUIRED_VIEWS:-1}" \
  --robot-radius-m "${G1_SESSION_NAVIGATION_ROBOT_RADIUS_M:-0.50}" \
  --min-standoff-m "${G1_SESSION_NAVIGATION_MIN_STANDOFF_M:-0.75}" \
  --max-standoff-m "${G1_SESSION_NAVIGATION_MAX_STANDOFF_M:-1.40}" \
  --minimum-view-separation-deg "${G1_SESSION_NAVIGATION_MIN_VIEW_SEPARATION_DEG:-55}" \
  --maximum-map-snapshot-age-sec "${G1_SESSION_NAVIGATION_MAX_MAP_AGE_SEC:-3.0}" \
  --transport-mode live-api \
  --dispatch-enable-file "$DISPATCH_ENABLE_FILE" \
  --contract-ready-timeout-sec "${G1_SESSION_NAVIGATION_CONTRACT_READY_TIMEOUT_SEC:-0}" \
  --watch \
  --watch-interval-sec "${G1_SESSION_NAVIGATION_WATCH_SEC:-1.0}" \
  --duration-sec "${DURATION_SEC:-1800}"
