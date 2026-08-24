#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
RUN_DIR="${G1_INCREMENTAL_RUN_DIR:?请设置正在运行的审核语义图增量目录 G1_INCREMENTAL_RUN_DIR}"
BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
KEEP_OUTS="${G1_SESSION_KEEPOUTS:-$ROOT/configs/navigation/g1_reviewed_session_keepouts.yaml}"
REVIEWED_VIEWPOINTS="${G1_REVIEWED_INSPECTION_VIEWPOINTS:-}"
OUTPUT_DIR="${G1_SESSION_NAVIGATION_OUTPUT_DIR:-$RUN_DIR/session_navigation_branch}"
SESSION_ID="${G1_SESSION_NAVIGATION_ID:-$(basename "$RUN_DIR")}" 

echo "[session-navigation] SHADOW 支线：不连接 G1，不发布 ROS，不修改导航主机。"
echo "[session-navigation] 当前 FAST-LIO 会话图保持导航坐标系；审核对象/细检点投影进该坐标系。"

args=(
  "$ROOT/tools/g1_reviewed_session_navigation_bridge.py"
  --bundle "$BUNDLE"
  --lidar-map-yaml "$RUN_DIR/lidar_nav_map_latest.yaml"
  --lidar-map-pgm "$RUN_DIR/lidar_nav_map_latest.pgm"
  --lidar-map-json "$RUN_DIR/lidar_nav_map_latest.json"
  --relocalization-result "$RUN_DIR/relocalization_result.json"
  --keepouts "$KEEP_OUTS"
  --reviewed-viewpoints "$REVIEWED_VIEWPOINTS"
  --output-dir "$OUTPUT_DIR"
  --consumer-output-dir "$RUN_DIR"
  --session-id "$SESSION_ID"
  --object-order "${G1_INSPECTION_OBJECT_ORDER:-table_1,table_2}"
  --table-1-views "${G1_TABLE_1_REQUIRED_VIEWS:-1}"
  --table-2-views "${G1_TABLE_2_REQUIRED_VIEWS:-1}"
  --robot-radius-m "${G1_SESSION_NAVIGATION_ROBOT_RADIUS_M:-0.50}"
  --min-standoff-m "${G1_SESSION_NAVIGATION_MIN_STANDOFF_M:-0.75}"
  --max-standoff-m "${G1_SESSION_NAVIGATION_MAX_STANDOFF_M:-1.40}"
  --minimum-view-separation-deg "${G1_SESSION_NAVIGATION_MIN_VIEW_SEPARATION_DEG:-55}"
  --transport-mode contract-only
  --duration-sec "${DURATION_SEC:-1800}"
)
if [[ "${WATCH:-1}" == "1" ]]; then
  args+=(--watch --watch-interval-sec "${G1_SESSION_NAVIGATION_WATCH_SEC:-1.0}")
fi
if [[ "${REQUIRE_REVIEWED_KEEPOUTS:-1}" != "1" ]]; then
  args+=(--no-require-reviewed-keepouts)
fi

exec "$PYTHON" "${args[@]}"
