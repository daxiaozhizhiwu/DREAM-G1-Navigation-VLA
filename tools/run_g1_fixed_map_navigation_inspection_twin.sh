#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Dedicated local services outside Linux's default ephemeral port range.
export RGBD_RELAY_PORT="${RGBD_RELAY_PORT:-26120}"
export RGBD_CONTROL_PORT="${RGBD_CONTROL_PORT:-26121}"
export RGBD_FANOUT_ENDPOINT="${RGBD_FANOUT_ENDPOINT:-tcp://127.0.0.1:26122}"
export FOUNDATIONPOSE_STATE_ENDPOINT="${FOUNDATIONPOSE_STATE_ENDPOINT:-tcp://127.0.0.1:26123}"
export FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT="${FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT:-tcp://127.0.0.1:26124}"
export TRACKED_STATE_ENDPOINT="${TRACKED_STATE_ENDPOINT:-tcp://127.0.0.1:26125}"
export MANIPULATION_BIND_ENDPOINT="${MANIPULATION_BIND_ENDPOINT:-tcp://0.0.0.0:26126}"
export ATTACHMENT_EVENT_ENDPOINT="${ATTACHMENT_EVENT_ENDPOINT:-tcp://0.0.0.0:26127}"
export FOUNDATIONPOSE_HEALTH_ENDPOINT="${FOUNDATIONPOSE_HEALTH_ENDPOINT:-tcp://127.0.0.1:26128}"
export FAULT_BIND_ENDPOINT="${FAULT_BIND_ENDPOINT:-tcp://0.0.0.0:26129}"
export FAULT_OUTPUT_ENDPOINT="${FAULT_OUTPUT_ENDPOINT:-tcp://127.0.0.1:26129}"
export G1_FK_PORT="${G1_FK_PORT:-26031}"
export NVBLOX_MESH_BIND_ENDPOINT="${NVBLOX_MESH_BIND_ENDPOINT:-tcp://0.0.0.0:26050}"
export NVBLOX_MESH_ENDPOINT="${NVBLOX_MESH_ENDPOINT:-tcp://127.0.0.1:26050}"

: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to this workstation IP (normally 192.168.0.185)}"
: "${G1_FIXED_NAVIGATION_MAP_YAML:?Set the frozen clean_map YAML path}"
: "${G1_FIXED_VIEWPOINTS:?Set the operator-reviewed v2 viewpoint YAML path}"
: "${G1_REVIEWED_NAVIGATION_ALIGNMENT:?Set the reviewed_map_T_navigation_map alignment JSON path}"
: "${G1_FIXED_MAP_DISPATCH_FILE:?Set a new session-specific dispatch gate path}"

if [[ "${G1_REUSE_NAVIGATION_TERMINAL1:-1}" != 1 ]]; then
  echo "[fixed-flow] G1_REUSE_NAVIGATION_TERMINAL1 must remain 1." >&2
  exit 2
fi
if [[ -e "$G1_FIXED_MAP_DISPATCH_FILE" ]]; then
  echo "[fixed-flow] dispatch gate must be absent at startup: $G1_FIXED_MAP_DISPATCH_FILE" >&2
  exit 2
fi
if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
  if [[ ! -t 0 ]]; then
    echo "DASHSCOPE_API_KEY is required and stdin is not interactive." >&2
    exit 2
  fi
  read -rsp "DashScope API Key（隐藏输入，仅用于本次进程）: " DASHSCOPE_API_KEY
  printf '\n'
  [[ -n "$DASHSCOPE_API_KEY" ]] || exit 2
  export DASHSCOPE_API_KEY
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/debug/g1_fixed_map_navigation_inspection_twin_$STAMP}"
SEMANTIC_DIR="$OUTPUT_DIR/semantic/$(basename "$OUTPUT_DIR")"
GOAL_NAME="fixed_map_navigation_goal.json"
GOAL_PATH="$SEMANTIC_DIR/$GOAL_NAME"
HISTORY_PATH="$SEMANTIC_DIR/fine_grained_inspection_history.jsonl"
STATUS_PATH="$OUTPUT_DIR/fixed_map_navigation_bridge_status.json"
SESSION_ID="fixed-map-localization-$STAMP"
FIXED_MAP_PGM="$(
  /home/dream/miniforge3/envs/dream/bin/python - "$G1_FIXED_NAVIGATION_MAP_YAML" <<'PY'
from pathlib import Path
import sys, yaml
p=Path(sys.argv[1]).expanduser().resolve()
d=yaml.safe_load(p.read_text()) or {}
print((p.parent/str(d['image'])).resolve())
PY
)"

export OUTPUT_DIR
export G1_FIXED_COARSE_BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
export G1_REVIEWED_INCREMENTAL=1
export G1_REVIEWED_SESSION_NAVIGATION_MODE=off
export ENABLE_REVIEWED_SESSION_NAVIGATION_SHADOW=0
export G1_REUSE_NAVIGATION_TERMINAL1=1
export ENABLE_FINE_INSPECTION=1
export G1_NAVIGATION_GOAL_FILE="$GOAL_NAME"
export G1_FINE_TRIGGER_MODE=arrival
export G1_INSPECTION_OBJECT_ORDER="${G1_INSPECTION_OBJECT_ORDER:-table_1,table_2}"
export G1_RESUME_POSE_MODE=auto_relocalize
unset G1_RESUME_CURRENT_MAP_XYT
unset G1_SURVEYED_REVIEWED_POSE_ACK
unset RELOCALIZATION_PRIOR_FILE
export RELOCALIZATION_PLANAR_ONLY=1
export RELOCALIZATION_USE_OCCUPANCY_SEARCH=1
export RELOCALIZATION_MIN_FRAMES="${RELOCALIZATION_MIN_FRAMES:-10}"
export RELOCALIZATION_MAX_FRAMES="${RELOCALIZATION_MAX_FRAMES:-24}"
export RELOCALIZATION_VERIFY_FRAMES="${RELOCALIZATION_VERIFY_FRAMES:-5}"
export RELOCALIZATION_MIN_INLIER_POINTS="${RELOCALIZATION_MIN_INLIER_POINTS:-300}"
export RELOCALIZATION_MIN_INLIER_XY_SPAN_M="${RELOCALIZATION_MIN_INLIER_XY_SPAN_M:-0.65}"
export RELOCALIZATION_MIN_INLIER_XY_SECTORS="${RELOCALIZATION_MIN_INLIER_XY_SECTORS:-3}"
export RELOCALIZATION_MIN_DISTINCT_CANDIDATE_FITNESS_MARGIN="${RELOCALIZATION_MIN_DISTINCT_CANDIDATE_FITNESS_MARGIN:-0.04}"
export RELOCALIZATION_MIN_DISTINCT_CANDIDATE_SCORE_MARGIN="${RELOCALIZATION_MIN_DISTINCT_CANDIDATE_SCORE_MARGIN:-0.03}"
export RELOCALIZATION_VERIFY_MAX_TRANSLATION_DRIFT="${RELOCALIZATION_VERIFY_MAX_TRANSLATION_DRIFT:-0.10}"
export RELOCALIZATION_VERIFY_MAX_YAW_DRIFT_DEG="${RELOCALIZATION_VERIFY_MAX_YAW_DRIFT_DEG:-3.0}"
export REQUIRE_LIDAR_RELOCALIZATION_VERIFY=0
export RELOCALIZATION_LIDAR_MAP_PGM="$SEMANTIC_DIR/lidar_nav_map_latest.pgm"
export RELOCALIZATION_LIDAR_MAP_YAML="$SEMANTIC_DIR/lidar_nav_map_latest.yaml"
export RELOCALIZATION_REVIEWED_MAP_PGM="$FIXED_MAP_PGM"
export RELOCALIZATION_REVIEWED_MAP_YAML="$G1_FIXED_NAVIGATION_MAP_YAML"
export RELOCALIZATION_TARGET_FROM_REVIEWED_ALIGNMENT="$G1_REVIEWED_NAVIGATION_ALIGNMENT"
export RELOCALIZATION_LIDAR_MINIMUM_OVERLAP="${RELOCALIZATION_LIDAR_MINIMUM_OVERLAP:-0.28}"
export REQUIRE_TWIN_ACCEPTANCE=1
export ALLOW_EMPTY_OBJECT_STREAM=0
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC="${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-1}"
export FORMAL_ACCEPTANCE="${FORMAL_ACCEPTANCE:-0}"
export OMNI_KIT_ACCEPT_EULA=YES
export G1_BASE_TO_ARTICULATION_ROOT_MATRIX="-1 0 0 0 0 -1 0 0 0 0 1 0.8 0 0 0 1"
export DURATION_SEC="${DURATION_SEC:-2400}"

SESSION_ENV="${G1_FIXED_FULL_CHAIN_SESSION_ENV:-/tmp/g1_fixed_full_chain_last.env}"
SESSION_ENV_TMP="${SESSION_ENV}.$$"
umask 077
{
  printf 'export G1_FIXED_FULL_CHAIN_RUN_DIR=%q\n' "$OUTPUT_DIR"
  printf 'export G1_FIXED_FULL_CHAIN_STATUS=%q\n' "$STATUS_PATH"
  printf 'export G1_FIXED_MAP_DISPATCH_FILE=%q\n' "$G1_FIXED_MAP_DISPATCH_FILE"
} > "$SESSION_ENV_TMP"
mv -f -- "$SESSION_ENV_TMP" "$SESSION_ENV"

COMPLETE_PID=""
BRIDGE_PID=""
cleanup() {
  if [[ -n "$BRIDGE_PID" ]]; then
    kill -INT "$BRIDGE_PID" 2>/dev/null || true
    wait "$BRIDGE_PID" 2>/dev/null || true
  fi
  if [[ -n "$COMPLETE_PID" ]]; then
    kill -INT "$COMPLETE_PID" 2>/dev/null || true
    wait "$COMPLETE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[fixed-flow] 启动审核图全局重定位、细检与双孪生；没有已知机器人起点输入。"
echo "[fixed-flow] 固定图派发门保持关闭：$G1_FIXED_MAP_DISPATCH_FILE"
echo "[fixed-flow] 监控/解锁终端先执行：source $SESSION_ENV"
bash tools/run_g1_complete_teleop_twin.sh &
COMPLETE_PID=$!

READY_DEADLINE=$((SECONDS + ${RELOCALIZATION_READY_TIMEOUT_SEC:-900}))
while (( SECONDS < READY_DEADLINE )); do
  if ! kill -0 "$COMPLETE_PID" 2>/dev/null; then
    wait "$COMPLETE_PID"
    exit $?
  fi
  if /home/dream/miniforge3/envs/dream/bin/python - "$SEMANTIC_DIR" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
try:
    rel=json.loads((p/'relocalization_result.json').read_text())
    ali=json.loads((p/'aligned_pose_status.json').read_text())
    ok=(rel.get('state')=='committed' and int(rel.get('verify_successes') or 0)>=5
        and (rel.get('lidar_occupancy_crosscheck') or {}).get('required') is True
        and (rel.get('lidar_occupancy_crosscheck') or {}).get('ok') is True
        and (rel.get('lidar_occupancy_crosscheck') or {}).get('target_frame')=='navigation_map'
        and ali.get('ready') is True and int(ali.get('samples') or 0)>=3)
except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError):
    ok=False
raise SystemExit(0 if ok else 1)
PY
  then
    break
  fi
  sleep 1
done
if (( SECONDS >= READY_DEADLINE )); then
  echo "[fixed-flow] FAIL-CLOSED: relocalization did not pass before timeout." >&2
  exit 3
fi

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
# The semantic subprocess keeps its verified CycloneDDS RGB-D path. This
# separate high-level bridge matches the local navigation gateway's FastDDS
# runtime; only the low-rate aligned pose crosses DDS implementations.
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DISABLE_DAEMON=1

/usr/bin/python3 tools/g1_fixed_map_navigation_bridge.py \
  --map-yaml "$G1_FIXED_NAVIGATION_MAP_YAML" \
  --reviewed-viewpoints "$G1_FIXED_VIEWPOINTS" \
  --reference-alignment "$G1_REVIEWED_NAVIGATION_ALIGNMENT" \
  --relocalization-result "$SEMANTIC_DIR/relocalization_result.json" \
  --reviewed-pose-topic /g1_reviewed/localization/pose_fixed \
  --localization-session-id "$SESSION_ID" \
  --dispatch-enable-file "$G1_FIXED_MAP_DISPATCH_FILE" \
  --status-output "$STATUS_PATH" \
  --inspection-goal-output "$GOAL_PATH" \
  --inspection-history "$HISTORY_PATH" \
  --inspection-hold-status "$SEMANTIC_DIR/inspection_hold_latest.json" &
BRIDGE_PID=$!

echo "[fixed-flow] 重定位与桥接已就绪，但仍未派发。先在急停下核对 status：$STATUS_PATH"
echo "[fixed-flow] 现场确认后另开终端创建精确令牌："
echo "printf '%s\\n' ENABLE_FIXED_MAP_INSPECTION_DISPATCH > '$G1_FIXED_MAP_DISPATCH_FILE'"

STATUS_DEADLINE=$((SECONDS + 30))
while [[ ! -s "$STATUS_PATH" ]] && (( SECONDS < STATUS_DEADLINE )); do
  if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
    set +e
    wait "$BRIDGE_PID"
    BRIDGE_RC=$?
    set -e
    echo "[fixed-flow] FAIL-CLOSED: fixed-map bridge exited before status (rc=$BRIDGE_RC)." >&2
    exit "$BRIDGE_RC"
  fi
  sleep 0.5
done
if [[ ! -s "$STATUS_PATH" ]]; then
  echo "[fixed-flow] FAIL-CLOSED: fixed-map bridge did not produce status." >&2
  exit 4
fi

while kill -0 "$COMPLETE_PID" 2>/dev/null; do
  if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
    set +e
    wait "$BRIDGE_PID"
    BRIDGE_RC=$?
    set -e
    echo "[fixed-flow] FAIL-CLOSED: fixed-map bridge exited during the run (rc=$BRIDGE_RC)." >&2
    kill -INT "$COMPLETE_PID" 2>/dev/null || true
    wait "$COMPLETE_PID" 2>/dev/null || true
    COMPLETE_PID=""
    BRIDGE_PID=""
    exit "$BRIDGE_RC"
  fi
  sleep 1
done
set +e
wait "$COMPLETE_PID"
COMPLETE_RC=$?
set -e
kill -INT "$BRIDGE_PID" 2>/dev/null || true
wait "$BRIDGE_PID" 2>/dev/null || true
BRIDGE_PID=""
COMPLETE_PID=""
trap - EXIT INT TERM
exit "$COMPLETE_RC"
