#!/usr/bin/env bash
set -eo pipefail

ROOT=/home/fq/BJHYZJ_FQ/DREAM
source /home/fq/miniforge3/etc/profile.d/conda.sh
conda activate dream_det
source /opt/ros/humble/setup.bash
source /tmp/g1_dream_last_run.env
set -u

export ROS_DOMAIN_ID=50
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DISABLE_DAEMON=1
unset ROS_LOCALHOST_ONLY
unset ALL_PROXY all_proxy

: "${OUT:?OUT is not set}"
: "${REL:?REL is not set}"
: "${CLASS_FILE:?CLASS_FILE is not set}"

# Keep the launcher scene-agnostic while preserving the original tabletop
# demonstration defaults.  A session may expand the frozen taxonomy through
# environment variables without editing this script or silently changing an
# already-recorded run.
G1_COARSE_QUERIES="${G1_COARSE_QUERIES:-floor,table,fridge}"
G1_PERSISTENT_STATIC_CLASSES="${G1_PERSISTENT_STATIC_CLASSES:-table,fridge}"
G1_INSPECTION_SUPPORT_CLASSES="${G1_INSPECTION_SUPPORT_CLASSES:-table,fridge}"
G1_ASSOCIATION_LARGE_OBJECT_CLASSES="${G1_ASSOCIATION_LARGE_OBJECT_CLASSES:-${G1_PERSISTENT_STATIC_CLASSES}}"
G1_SCENE_GRAPH_CLASS_MIN_SIMILARITY="${G1_SCENE_GRAPH_CLASS_MIN_SIMILARITY:-table=0.110,fridge=0.115}"
G1_SCENE_GRAPH_CLASS_DBSCAN_EPS="${G1_SCENE_GRAPH_CLASS_DBSCAN_EPS:-table=0.32,fridge=0.45}"
G1_SCENE_GRAPH_CLASS_DBSCAN_MIN_SAMPLES="${G1_SCENE_GRAPH_CLASS_DBSCAN_MIN_SAMPLES:-table=6,fridge=6}"
G1_SCENE_GRAPH_CLASS_MIN_POINTS="${G1_SCENE_GRAPH_CLASS_MIN_POINTS:-table=30,fridge=30}"
G1_AUTO_SCENE_GRAPH_EVERY="${G1_AUTO_SCENE_GRAPH_EVERY:-20}"
G1_SCENE_GRAPH_MAX_TOTAL_OBJECTS="${G1_SCENE_GRAPH_MAX_TOTAL_OBJECTS:-0}"
G1_DEMO_FIXED_TABLE_ENABLE="${G1_DEMO_FIXED_TABLE_ENABLE:-0}"
G1_DEMO_FIXED_TABLE_PUBLISH_KEYFRAME="${G1_DEMO_FIXED_TABLE_PUBLISH_KEYFRAME:-40}"
G1_DEMO_FIXED_TABLE_CENTER="${G1_DEMO_FIXED_TABLE_CENTER:--1.242888,1.644145,0.013357}"
G1_DEMO_FIXED_TABLE_BBOX_MIN="${G1_DEMO_FIXED_TABLE_BBOX_MIN:--2.100378,0.622473,-0.246910}"
G1_DEMO_FIXED_TABLE_BBOX_MAX="${G1_DEMO_FIXED_TABLE_BBOX_MAX:--0.674612,2.749817,0.682014}"
G1_RERUN_GRPC_PORT="${G1_RERUN_GRPC_PORT:-9877}"
G1_RERUN_WEB_PORT="${G1_RERUN_WEB_PORT:-9876}"
G1_MAPPING_WIDTH="${G1_MAPPING_WIDTH:-640}"
G1_MAPPING_HEIGHT="${G1_MAPPING_HEIGHT:-360}"
G1_ROBOT_CONFIG="${G1_ROBOT_CONFIG:-configs/robots/g1_d435i_remount_20260731_head_pitch_20260801_floor_candidate.yaml}"
# The G1 camera can briefly re-enumerate when its USB link falls back from
# SuperSpeed.  A 20 s timeout prematurely finalized an otherwise healthy
# manual run; keep the failure detector, but allow the relay time to recover.
G1_IMAGE_STALE_TIMEOUT_SEC="${G1_IMAGE_STALE_TIMEOUT_SEC:-120}"
G1_RERUN_SHOW_FRONTIER_GOAL="${G1_RERUN_SHOW_FRONTIER_GOAL:-0}"
G1_INSPECTION_REQUIRE_CAMERA_COVERAGE="${G1_INSPECTION_REQUIRE_CAMERA_COVERAGE:-0}"
G1_INSPECTION_ARRIVAL_DISTANCE_M="${G1_INSPECTION_ARRIVAL_DISTANCE_M:-0.35}"
G1_INSPECTION_ARRIVAL_YAW_DEG="${G1_INSPECTION_ARRIVAL_YAW_DEG:-15}"

rerun_frontier_goal_args=()
if [[ "$G1_RERUN_SHOW_FRONTIER_GOAL" != "1" ]]; then
  rerun_frontier_goal_args+=(--rerun-hide-frontier-goal)
fi

inspection_camera_coverage_args=()
if [[ "$G1_INSPECTION_REQUIRE_CAMERA_COVERAGE" != "1" ]]; then
  inspection_camera_coverage_args+=(--inspection-disable-camera-coverage)
fi

scripted_table_args=()
if [[ "$G1_DEMO_FIXED_TABLE_ENABLE" == "1" ]]; then
  scripted_table_args+=(
    --scripted-demo-table
    --scripted-demo-table-publish-keyframe "$G1_DEMO_FIXED_TABLE_PUBLISH_KEYFRAME"
    "--scripted-demo-table-center=$G1_DEMO_FIXED_TABLE_CENTER"
    "--scripted-demo-table-bbox-min=$G1_DEMO_FIXED_TABLE_BBOX_MIN"
    "--scripted-demo-table-bbox-max=$G1_DEMO_FIXED_TABLE_BBOX_MAX"
  )
fi

cd "$ROOT"
mkdir -p "$OUT" "$REL"

echo "[g1-demo] Rerun viewer: http://127.0.0.1:${G1_RERUN_WEB_PORT}/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A${G1_RERUN_GRPC_PORT}%2Fproxy"

resume_args=()
incremental_session_dir=""
verified_baseline_package=""
if [[ -n "${G1_INCREMENTAL_SESSION:-}" ]]; then
  incremental_session_dir="$(dirname "$(readlink -f "$G1_INCREMENTAL_SESSION")")"
  verified_baseline_package="$(
    python - "$G1_INCREMENTAL_SESSION" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).expanduser().read_text(encoding="utf-8"))
print(manifest.get("baseline_package") or "")
PY
  )"
  if [[ -n "$verified_baseline_package" ]]; then
    python tools/verify_dream_baseline_package.py \
      --baseline-package "$verified_baseline_package" >/dev/null
    echo "[g1-demo] immutable baseline verified before run: $verified_baseline_package"
  fi
  while IFS= read -r argument; do
    resume_args+=("$argument")
  done < <(
    python - "$G1_INCREMENTAL_SESSION" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).expanduser().read_text(encoding="utf-8"))
print("--resume-map")
print(manifest["semantic_map"])
print("--resume-pose-mode")
print(manifest["resume_pose_mode"])
if manifest.get("baseline_scene_graph_dir"):
    print("--resume-scene-graph-dir")
    print(manifest["baseline_scene_graph_dir"])
PY
  )
fi

verify_baseline_after_run() {
  if [[ -n "$verified_baseline_package" && -n "$incremental_session_dir" ]]; then
    python tools/verify_incremental_session.py \
      --session-dir "$incremental_session_dir" >/dev/null \
      && echo "[g1-demo] immutable baseline verified after run" \
      || echo "[g1-demo] WARNING: baseline integrity verification failed" >&2
  fi
}
trap verify_baseline_after_run EXIT

PYTHONUNBUFFERED=1 python tools/live_g1_dream_mapping.py \
  --config "$G1_ROBOT_CONFIG" \
  --output-dir "$OUT" \
  "${resume_args[@]}" \
  --rgb-topic /g1_relay/color/image_raw \
  --depth-topic /g1_relay/depth/image_rect_raw \
  --camera-info-topic /g1_relay/color/camera_info \
  --udp-odom-port 56010 \
  --control-dir /tmp/g1_dream_control \
  --qos-reliability best_effort \
  --qos-depth 30 \
  --height "$G1_MAPPING_HEIGHT" \
  --width "$G1_MAPPING_WIDTH" \
  --max-sync-delta-sec 0.25 \
  --max-odom-delta-sec 0.30 \
  --sync-queue-size 300 \
  --startup-timeout 120 \
  --save-every 5 \
  --open-rerun \
  --rerun-viewer browser \
  --rerun-grpc-port "$G1_RERUN_GRPC_PORT" \
  --rerun-web-port "$G1_RERUN_WEB_PORT" \
  --rerun-hide-nav-grid \
  "${rerun_frontier_goal_args[@]}" \
  --rerun-every 1 \
  --lidar-nav-map "$OUT/lidar_nav_map_latest.pgm" \
  --stop-mode fixed_manual \
  --image-stale-timeout "$G1_IMAGE_STALE_TIMEOUT_SEC" \
  --nav-map-scale 1 \
  --nav-map-padding-cells 80 \
  --nav-map-inflate-obstacles-m 0.0 \
  --fqplanner-export-dir "$OUT/fqplanner_export" \
  --fqplanner-pose-hz 1 \
  --fqplanner-pose-stale-sec 2 \
  --auto-navigation-handoff \
  --auto-navigation-handoff-include-frontier \
  --auto-navigation-handoff-retry-sec 5 \
  --build-scene-graph-on-exit \
  --auto-scene-graph-every "$G1_AUTO_SCENE_GRAPH_EVERY" \
  --scene-graph-output-dir "$REL" \
  --scene-graph-classes "$CLASS_FILE" \
  --scene-graph-competitive-class-assignment \
  --scene-graph-min-score-margin 0.01 \
  --scene-graph-min-similarity 0.115 \
  --scene-graph-class-min-similarity "$G1_SCENE_GRAPH_CLASS_MIN_SIMILARITY" \
  --scene-graph-dbscan-eps 0.28 \
  --scene-graph-dbscan-min-samples 6 \
  --scene-graph-min-points-per-object 25 \
  --scene-graph-class-dbscan-eps "$G1_SCENE_GRAPH_CLASS_DBSCAN_EPS" \
  --scene-graph-class-dbscan-min-samples "$G1_SCENE_GRAPH_CLASS_DBSCAN_MIN_SAMPLES" \
  --scene-graph-class-min-points-per-object "$G1_SCENE_GRAPH_CLASS_MIN_POINTS" \
  --scene-graph-max-total-objects "$G1_SCENE_GRAPH_MAX_TOTAL_OBJECTS" \
  "${scripted_table_args[@]}" \
  --scene-graph-use-object-association \
  --scene-graph-association-large-object-long-range \
  --scene-graph-association-large-object-classes "$G1_ASSOCIATION_LARGE_OBJECT_CLASSES" \
  --persistent-static-classes "$G1_PERSISTENT_STATIC_CLASSES" \
  --persistent-movable-classes "" \
  --persistent-static-remove-after-misses 999 \
  --inspection-support-classes "$G1_INSPECTION_SUPPORT_CLASSES" \
  --inspection-standoff-m 0.90 \
  --inspection-standoff-tolerance-m 0.35 \
  --inspection-min-standoff-m 0.65 \
  --inspection-max-standoff-m 2.00 \
  --inspection-required-surface-coverage 0.85 \
  "${inspection_camera_coverage_args[@]}" \
  --inspection-image-margin-ratio 0.08 \
  --inspection-require-navigation-map \
  --inspection-require-camera-model \
  --inspection-goal-clearance-m 0.20 \
  --inspection-arrival-distance-m "$G1_INSPECTION_ARRIVAL_DISTANCE_M" \
  --inspection-arrival-yaw-deg "$G1_INSPECTION_ARRIVAL_YAW_DEG" \
  --inspection-blocked-retry-every 5 \
  --queries "$G1_COARSE_QUERIES" \
  2>&1 | tee "$OUT/run.log"
