#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${G1_FIXED_RELOCALIZATION_RUN_DIR:?Set the still-running part-1 output directory}"
: "${G1_FIXED_NAVIGATION_MAP_YAML:?Set the frozen clean-map YAML path}"
: "${G1_FIXED_VIEWPOINTS:?Set the operator-reviewed v2 viewpoint YAML path}"
: "${G1_REVIEWED_NAVIGATION_ALIGNMENT:?Set reviewed_map_T_navigation_map JSON}"
: "${G1_FIXED_MAP_DISPATCH_FILE:?Set a new session-specific dispatch gate path}"

RUN_DIR="$(realpath "$G1_FIXED_RELOCALIZATION_RUN_DIR")"
SEMANTIC_DIR="$RUN_DIR/semantic/$(basename "$RUN_DIR")"
RESULT="$SEMANTIC_DIR/relocalization_result.json"
ALIGNED="$SEMANTIC_DIR/aligned_pose_status.json"
RUNTIME="$RUN_DIR/complete_runtime_status.json"
STATUS="${G1_FIXED_NAVIGATION_STATUS:-$RUN_DIR/fixed_map_navigation_only_status.json}"
if [[ -e "$G1_FIXED_MAP_DISPATCH_FILE" ]]; then
  echo "[navigation-only] dispatch gate must be absent at startup." >&2
  exit 2
fi

/home/dream/miniforge3/envs/dream/bin/python - "$RESULT" "$ALIGNED" "$RUNTIME" <<'PY'
import json,os,sys,time
from pathlib import Path
rel=json.loads(Path(sys.argv[1]).read_text())
ali=json.loads(Path(sys.argv[2]).read_text())
runtime=json.loads(Path(sys.argv[3]).read_text())
cross=rel.get('lidar_occupancy_crosscheck') or {}
assert rel.get('state')=='committed', rel
assert int(rel.get('verify_successes') or 0)>=5, rel
assert cross.get('required') is True and cross.get('ok') is True, cross
assert cross.get('target_frame')=='navigation_map', cross
assert ali.get('ready') is True and int(ali.get('samples') or 0)>=3, ali
assert runtime.get('phase')=='relocalization_holding', runtime
assert time.time()-float(runtime.get('wall_time') or 0)<3.0, runtime
pid=int(runtime.get('orchestrator_pid') or 0)
assert pid>1, runtime
os.kill(pid,0)
PY

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export ROS_DISABLE_DAEMON=1

SESSION_ENV="${G1_FIXED_NAVIGATION_SESSION_ENV:-/tmp/g1_fixed_navigation_only_last.env}"
SESSION_ENV_TMP="${SESSION_ENV}.$$"
umask 077
{
  printf 'export G1_FIXED_RELOCALIZATION_RUN_DIR=%q\n' "$RUN_DIR"
  printf 'export G1_FIXED_NAVIGATION_STATUS=%q\n' "$STATUS"
  printf 'export G1_FIXED_MAP_DISPATCH_FILE=%q\n' "$G1_FIXED_MAP_DISPATCH_FILE"
} > "$SESSION_ENV_TMP"
mv -f -- "$SESSION_ENV_TMP" "$SESSION_ENV"

echo "[navigation-only] High-level fixed-map bridge only; no cmd_vel/Token publisher is created here."
echo "[navigation-only] Default commissioning limit: ${G1_MAXIMUM_GOALS:-1} reviewed goal."
echo "[navigation-only] Keep dispatch absent until the local gateway, map, pose, path, e-stop and operator gates are checked."
echo "[navigation-only] Monitor/unlock hand-off: source $SESSION_ENV"

exec /usr/bin/python3 tools/g1_fixed_map_navigation_bridge.py \
  --map-yaml "$G1_FIXED_NAVIGATION_MAP_YAML" \
  --reviewed-viewpoints "$G1_FIXED_VIEWPOINTS" \
  --reference-alignment "$G1_REVIEWED_NAVIGATION_ALIGNMENT" \
  --relocalization-result "$RESULT" \
  --reviewed-pose-topic /g1_reviewed/localization/pose_fixed \
  --localization-session-id "fixed-map-nav-only-$(date +%Y%m%d_%H%M%S)" \
  --dispatch-enable-file "$G1_FIXED_MAP_DISPATCH_FILE" \
  --status-output "$STATUS" \
  --maximum-goals "${G1_MAXIMUM_GOALS:-1}"
