#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${G1_MANUAL_NAVIGATION_RUN_DIR:-$ROOT/debug/g1_manual_navigation_${STAMP}}"
MAP_DIR="$RUN_DIR/current_fastlio_map"
CONSOLE_OUTPUT="$RUN_DIR/console"
PORT="${G1_MANUAL_NAVIGATION_PORT:-8890}"
DURATION="${DURATION_SEC:-1800}"

: "${DREAM_HOST_IP:?请设置感知主机 Wi-Fi 地址 DREAM_HOST_IP（当前通常为 192.168.0.185）}"
: "${G1_MANUAL_NAVIGATION_ACK:?仅在实体急停可用、现场路径有人监护时设置实发确认}"
if [[ "$G1_MANUAL_NAVIGATION_ACK" != SHORT_RANGE_PHYSICAL_ESTOP_READY ]]; then
  echo "[manual-navigation] FAIL-CLOSED: G1_MANUAL_NAVIGATION_ACK 不正确。" >&2
  exit 2
fi
if [[ -e "$RUN_DIR" ]]; then
  echo "[manual-navigation] FAIL-CLOSED: run directory already exists: $RUN_DIR" >&2
  exit 2
fi
if ss -ltnH "sport = :$PORT" 2>/dev/null | grep -q .; then
  echo "[manual-navigation] FAIL-CLOSED: Web port $PORT is occupied." >&2
  exit 2
fi

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DISABLE_DAEMON=1

mkdir -p "$RUN_DIR" "$MAP_DIR"
map_sync_pid=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$map_sync_pid" ]] && kill -0 "$map_sync_pid" 2>/dev/null; then
    kill -INT -- "-$map_sync_pid" 2>/dev/null || true
    wait "$map_sync_pid" 2>/dev/null || true
  fi
  echo "[manual-navigation] session: $RUN_DIR"
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "[manual-navigation] 复用已启动的导航终端 1，只读取当前 FAST-LIO 地图与 map_T_base。"
echo "[manual-navigation] 本机只发布正式 /perception_navigation/* 高层接口；不会发布 cmd_vel、Token、SONIC 或 Unitree 指令。"
echo "[manual-navigation] 浏览器动态显示 FAST-LIO 图；选点后仅冻结该次执行快照，实时 map_T_base 与 LaserScan 始终持续更新。"

setsid "$PYTHON" "$ROOT/tools/sync_g1_lidar_map.py" \
  --base-url "http://${G1_IP:-192.168.0.240}:8766" \
  --output-dir "$MAP_DIR" \
  --interval-sec 1 \
  >"$RUN_DIR/map_sync.log" 2>&1 &
map_sync_pid=$!

deadline=$((SECONDS + 150))
while (( SECONDS < deadline )); do
  if ! kill -0 "$map_sync_pid" 2>/dev/null; then
    echo "[manual-navigation] FAIL-CLOSED: 地图同步提前退出。" >&2
    tail -n 120 "$RUN_DIR/map_sync.log" >&2 || true
    exit 1
  fi
  if [[ -s "$MAP_DIR/lidar_nav_map_latest.json" ]] \
      && [[ -s "$MAP_DIR/lidar_nav_map_latest.yaml" ]] \
      && [[ -s "$MAP_DIR/lidar_nav_map_latest.pgm" ]]; then
    break
  fi
  sleep 0.5
done
if (( SECONDS >= deadline )); then
  echo "[manual-navigation] FAIL-CLOSED: 实时地图/位姿在 150 秒内未就绪。" >&2
  tail -n 120 "$RUN_DIR/map_sync.log" >&2 || true
  exit 1
fi

echo "[manual-navigation] 数据门禁通过，打开 http://127.0.0.1:$PORT/"
echo "[manual-navigation] 保持导航控制台软件急停锁定/运动未使能，先点击目标生成地图快照；快照接收后再解除急停并解锁，勾选现场确认后执行。"
"$PYTHON" "$ROOT/tools/g1_manual_navigation_console.py" \
  --source-dir "$MAP_DIR" \
  --output-dir "$CONSOLE_OUTPUT" \
  --source-pose-topic /localization/odom_nav \
  --body-yaw-offset-rad "${G1_FASTLIO_BODY_YAW_OFFSET_RAD:-3.141592653589793}" \
  --freeze-map-after-first-publish \
  --bind 127.0.0.1 \
  --port "$PORT" \
  --duration-sec "$DURATION" \
  --inflation-radius-m "${G1_MANUAL_NAVIGATION_INFLATION_M:-0.50}" \
  --minimum-goal-distance-m "${G1_MANUAL_NAVIGATION_MIN_GOAL_M:-0.50}" \
  --maximum-goal-distance-m "${G1_MANUAL_NAVIGATION_MAX_GOAL_M:-1.00}" \
  --maximum-path-length-m "${G1_MANUAL_NAVIGATION_MAX_PATH_M:-1.40}" \
  --preview-timeout-sec "${G1_MANUAL_NAVIGATION_PREVIEW_TIMEOUT_SEC:-45}" \
  --transport-mode live-api \
  --open-browser
