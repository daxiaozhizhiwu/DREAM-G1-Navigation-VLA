#!/usr/bin/env bash
set -Eeo pipefail

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
: "${OUT:?Set OUT to a new semantic-map session directory}"
: "${ROBOT_CAMERA_CONFIG:?Set ROBOT_CAMERA_CONFIG to surveyed G1 base_T_camera YAML}"
: "${LIVE_MAP_SESSION_CONTRACT:?Set LIVE_MAP_SESSION_CONTRACT to the generated session contract}"

set +u
source /home/fq/miniforge3/etc/profile.d/conda.sh
conda activate dream_det
source /opt/ros/humble/setup.bash
set -u

export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DISABLE_DAEMON=1
unset ALL_PROXY all_proxy

CLASS_FILE="${SEMANTIC_CLASS_FILE:-$ROOT/configs/scene_graph/g1_coarse_review_fixtures_20260812.txt}"
REL="${SCENE_GRAPH_OUTPUT_DIR:-$OUT/scene_graph}"
COARSE_QUERIES="${G1_COARSE_QUERIES:-floor,table,chair,fridge,cabinet,fan,television}"
STATIC_CLASSES="${G1_COARSE_STATIC_CLASSES:-table,chair,fridge,cabinet,fan,television}"
LARGE_ASSOCIATION_CLASSES="${G1_COARSE_LARGE_ASSOCIATION_CLASSES:-table,fridge,cabinet,fan,television}"
CLASS_PROMPT_ALIASES="${G1_COARSE_CLASS_PROMPT_ALIASES:-}"
INSPECTION_CLASSES="${G1_INSPECTION_SUPPORT_CLASSES:-table}"
if [[ "${G1_COARSE_REVIEW_ONLY:-0}" == 1 ]]; then
  INSPECTION_CLASSES=""
  echo "[g1-map] coarse-review-only: table fine inspection and P100 planning disabled."
elif [[ "${G1_COARSE_REVIEW_ONLY:-0}" != 0 ]]; then
  echo "G1_COARSE_REVIEW_ONLY must be 0 or 1" >&2
  exit 2
fi
NAVIGATION_POSE_TOPIC="$(python -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["navigation_pose_topic"])' "$LIVE_MAP_SESSION_CONTRACT")"
RAW_MAP_POSE_TOPIC="${RAW_MAP_POSE_TOPIC:-$NAVIGATION_POSE_TOPIC}"
mkdir -p "$OUT" "$REL"

resume_args=()
if [[ -n "${G1_RESUME_MAP:-}" ]]; then
  RESUME_POSE_MODE="${G1_RESUME_POSE_MODE:-auto_relocalize}"
  resume_args+=(
    --resume-map "$G1_RESUME_MAP"
    --resume-pose-mode "$RESUME_POSE_MODE"
    --relocalization-min-frames "${RELOCALIZATION_MIN_FRAMES:-8}"
    --relocalization-max-frames "${RELOCALIZATION_MAX_FRAMES:-18}"
    --relocalization-collect-period-sec "${RELOCALIZATION_COLLECT_PERIOD_SEC:-0.6}"
    --relocalization-min-fitness "${RELOCALIZATION_MIN_FITNESS:-0.12}"
    --relocalization-max-rmse "${RELOCALIZATION_MAX_RMSE:-0.35}"
    --relocalization-min-inlier-points "${RELOCALIZATION_MIN_INLIER_POINTS:-300}"
    --relocalization-min-inlier-xy-span-m "${RELOCALIZATION_MIN_INLIER_XY_SPAN_M:-0.65}"
    --relocalization-min-inlier-xy-sectors "${RELOCALIZATION_MIN_INLIER_XY_SECTORS:-3}"
    --relocalization-min-distinct-candidate-fitness-margin "${RELOCALIZATION_MIN_DISTINCT_CANDIDATE_FITNESS_MARGIN:-0.04}"
    --relocalization-min-distinct-candidate-score-margin "${RELOCALIZATION_MIN_DISTINCT_CANDIDATE_SCORE_MARGIN:-0.03}"
    --relocalization-verify-frames "${RELOCALIZATION_VERIFY_FRAMES:-5}"
    --relocalization-verify-min-fitness "${RELOCALIZATION_VERIFY_MIN_FITNESS:-0.35}"
    --relocalization-verify-max-rmse "${RELOCALIZATION_VERIFY_MAX_RMSE:-0.08}"
    --relocalization-verify-distance-threshold "${RELOCALIZATION_VERIFY_DISTANCE_THRESHOLD:-0.12}"
    --relocalization-verify-max-translation-drift "${RELOCALIZATION_VERIFY_MAX_TRANSLATION_DRIFT:-0.10}"
    --relocalization-verify-max-yaw-drift-deg "${RELOCALIZATION_VERIFY_MAX_YAW_DRIFT_DEG:-3.0}"
    --relocalization-min-structural-points "${RELOCALIZATION_MIN_STRUCTURAL_POINTS:-200}"
    --relocalization-min-structural-ratio "${RELOCALIZATION_MIN_STRUCTURAL_RATIO:-0.015}"
    --relocalization-structure-height-m "${RELOCALIZATION_STRUCTURE_HEIGHT_M:-0.20}"
    --relocalization-fail-action "${RELOCALIZATION_FAIL_ACTION:-wait}"
  )
  if [[ "$RESUME_POSE_MODE" == manual_current_xyt || \
        "$RESUME_POSE_MODE" == surveyed_marker_verify ]]; then
    : "${G1_RESUME_CURRENT_MAP_XYT:?${RESUME_POSE_MODE} requires G1_RESUME_CURRENT_MAP_XYT=x,y,yaw_deg}"
    resume_args+=(--resume-current-map-xyt "$G1_RESUME_CURRENT_MAP_XYT")
  fi
  if [[ "${RELOCALIZATION_PLANAR_ONLY:-0}" == 1 ]]; then
    resume_args+=(--relocalization-planar-only)
  elif [[ "${RELOCALIZATION_PLANAR_ONLY:-0}" != 0 ]]; then
    echo "RELOCALIZATION_PLANAR_ONLY must be 0 or 1" >&2
    exit 2
  fi
  if [[ -n "${RELOCALIZATION_PRIOR_FILE:-}" ]]; then
    resume_args+=(--relocalization-prior "$RELOCALIZATION_PRIOR_FILE")
  fi
  if [[ -n "${RELOCALIZATION_LIDAR_MAP_PGM:-}" ]]; then
    resume_args+=(
      --relocalization-lidar-map-pgm "$RELOCALIZATION_LIDAR_MAP_PGM"
      --relocalization-lidar-map-yaml "$RELOCALIZATION_LIDAR_MAP_YAML"
      --relocalization-reviewed-map-pgm "$RELOCALIZATION_REVIEWED_MAP_PGM"
      --relocalization-reviewed-map-yaml "$RELOCALIZATION_REVIEWED_MAP_YAML"
      --relocalization-lidar-minimum-overlap "${RELOCALIZATION_LIDAR_MINIMUM_OVERLAP:-0.28}"
    )
    if [[ -n "${RELOCALIZATION_TARGET_FROM_REVIEWED_ALIGNMENT:-}" ]]; then
      resume_args+=(
        --relocalization-target-from-reviewed-alignment \
        "$RELOCALIZATION_TARGET_FROM_REVIEWED_ALIGNMENT"
      )
    fi
  fi
  if [[ "${RELOCALIZATION_USE_OCCUPANCY_SEARCH:-0}" == 1 ]]; then
    resume_args+=(--relocalization-use-occupancy-search)
  fi
fi
if [[ -n "${G1_RESUME_REVIEW_CONTEXT_DIR:-}" ]]; then
  resume_args+=(--resume-review-context-dir "$G1_RESUME_REVIEW_CONTEXT_DIR")
fi
if [[ -n "${G1_FIXED_SCENE_GRAPH_DIR:-}" ]]; then
  resume_args+=(--fixed-scene-graph-dir "$G1_FIXED_SCENE_GRAPH_DIR")
fi
if [[ -n "${ALIGNED_MAP_POSE_TOPIC:-}" ]]; then
  resume_args+=(
    --aligned-odom-output-topic "$ALIGNED_MAP_POSE_TOPIC"
    --aligned-map-frame-id map
    --aligned-base-frame-id base_footprint
  )
fi
if [[ -n "${RUNTIME_CAMERA_CONFIG:-}" ]]; then
  resume_args+=(--runtime-camera-config "$RUNTIME_CAMERA_CONFIG")
fi

scene_graph_build_args=()
if [[ -z "${G1_FIXED_SCENE_GRAPH_DIR:-}" ]]; then
  scene_graph_build_args+=(
    --build-scene-graph-on-exit
    --auto-scene-graph-every "${AUTO_SCENE_GRAPH_EVERY:-20}"
  )
else
  echo "[g1-map] reviewed coarse graph is immutable; live RGB-D only extends the semantic map and fine graph."
fi

fqplanner_args=()
if [[ -z "${G1_FIXED_SCENE_GRAPH_DIR:-}" ]]; then
  fqplanner_args+=(
    --fqplanner-export-dir "$OUT/fqplanner_export"
    --fqplanner-pose-hz 1
    --fqplanner-pose-stale-sec 2
  )
else
  echo "[g1-map] reviewed incremental teleop: raw-odom FQPlanner export disabled."
fi

rerun_args=()
if [[ "${HEADLESS:-0}" == 1 ]]; then
  echo "[g1-map] Rerun disabled by HEADLESS=1."
elif [[ "${HEADLESS:-0}" == 0 ]]; then
  SEMANTIC_RERUN_VIEWER="${SEMANTIC_RERUN_VIEWER:-native}"
  if [[ "$SEMANTIC_RERUN_VIEWER" != browser && "$SEMANTIC_RERUN_VIEWER" != native ]]; then
    echo "SEMANTIC_RERUN_VIEWER must be browser or native" >&2
    exit 2
  fi
  rerun_args+=(
    --open-rerun
    --rerun-viewer "$SEMANTIC_RERUN_VIEWER"
    --rerun-every "${SEMANTIC_RERUN_EVERY:-1}"
  )
  if [[ "$SEMANTIC_RERUN_VIEWER" == browser ]]; then
    SEMANTIC_RERUN_GRPC_PORT="${SEMANTIC_RERUN_GRPC_PORT:-9877}"
    SEMANTIC_RERUN_WEB_PORT="${SEMANTIC_RERUN_WEB_PORT:-9876}"
    rerun_args+=(
      --rerun-grpc-port "$SEMANTIC_RERUN_GRPC_PORT"
      --rerun-web-port "$SEMANTIC_RERUN_WEB_PORT"
    )
    encoded_connect_url="rerun%2Bhttp%3A%2F%2F127.0.0.1%3A${SEMANTIC_RERUN_GRPC_PORT}%2Fproxy"
    echo "[g1-map] DREAM semantic Rerun browser enabled."
    echo "[g1-map] Rerun URL: http://127.0.0.1:${SEMANTIC_RERUN_WEB_PORT}/?url=${encoded_connect_url}"
  else
    echo "[g1-map] DREAM semantic Rerun native viewer enabled."
  fi
else
  echo "HEADLESS must be 0 or 1" >&2
  exit 2
fi

cd "$ROOT"
export PYTHONUNBUFFERED=1
exec python tools/live_g1_dream_mapping.py \
  --config "$ROBOT_CAMERA_CONFIG" \
  --output-dir "$OUT" \
  --rgb-topic /g1_operation/color/image_raw \
  --depth-topic /g1_operation/depth/image_rect_raw \
  --camera-info-topic /g1_operation/color/camera_info \
  --odom-topic "$RAW_MAP_POSE_TOPIC" \
  --qos-reliability best_effort \
  --odom-qos-reliability reliable \
  --qos-depth 30 \
  --height 360 --width 640 \
  --max-sync-delta-sec 0.25 \
  --max-odom-delta-sec 0.30 \
  --sync-queue-size 300 \
  --startup-timeout 180 \
  --save-every 5 \
  --stop-mode fixed_manual \
  --image-stale-timeout 120 \
  --nav-map-scale 1 \
  --nav-map-padding-cells 80 \
  --nav-map-inflate-obstacles-m 0.0 \
  "${fqplanner_args[@]}" \
  --auto-navigation-handoff \
  --auto-navigation-handoff-include-frontier \
  --auto-navigation-handoff-retry-sec 5 \
  "${resume_args[@]}" \
  "${scene_graph_build_args[@]}" \
  --scene-graph-output-dir "$REL" \
  --scene-graph-classes "$CLASS_FILE" \
  --scene-graph-competitive-class-assignment \
  --scene-graph-min-score-margin "${G1_COARSE_MIN_SCORE_MARGIN:-0.005}" \
  --scene-graph-min-similarity "${G1_COARSE_MIN_SIMILARITY:-0.11}" \
  --scene-graph-class-min-similarity "${G1_COARSE_CLASS_MIN_SIMILARITY:-table=0.105,chair=0.105,fridge=0.105,cabinet=0.105,fan=0.10,television=0.095}" \
  --scene-graph-class-prompt-aliases "$CLASS_PROMPT_ALIASES" \
  --scene-graph-dbscan-eps "${G1_COARSE_DBSCAN_EPS:-0.28}" \
  --scene-graph-class-dbscan-eps "${G1_COARSE_CLASS_DBSCAN_EPS:-table=0.32,chair=0.24,fridge=0.30,cabinet=0.30,fan=0.35,television=0.40}" \
  --scene-graph-dbscan-min-samples "${G1_COARSE_DBSCAN_MIN_SAMPLES:-5}" \
  --scene-graph-class-dbscan-min-samples "${G1_COARSE_CLASS_DBSCAN_MIN_SAMPLES:-fan=4,television=4}" \
  --scene-graph-min-points-per-object "${G1_COARSE_MIN_POINTS_PER_OBJECT:-18}" \
  --scene-graph-class-min-points-per-object "${G1_COARSE_CLASS_MIN_POINTS_PER_OBJECT:-fan=12,television=12}" \
  --scene-graph-class-min-height-m "${G1_COARSE_CLASS_MIN_HEIGHT_M:-chair=0.35,fridge=0.55,cabinet=0.40,fan=0.35,television=0.30}" \
  --scene-graph-class-min-horizontal-span-m "${G1_COARSE_CLASS_MIN_HORIZONTAL_SPAN_M:-table=0.45,chair=0.35,fridge=0.35,cabinet=0.40,fan=0.25,television=0.50}" \
  --scene-graph-class-min-horizontal-minor-span-m "${G1_COARSE_CLASS_MIN_HORIZONTAL_MINOR_SPAN_M:-table=0.30,chair=0.30,fridge=0.25,cabinet=0.25}" \
  --scene-graph-use-object-association \
  --scene-graph-association-large-object-long-range \
  --scene-graph-association-large-object-classes "$LARGE_ASSOCIATION_CLASSES" \
  --persistent-static-classes "$STATIC_CLASSES" \
  --persistent-movable-classes "" \
  --persistent-static-remove-after-misses 999 \
  --inspection-support-classes "$INSPECTION_CLASSES" \
  --inspection-object-order "${G1_INSPECTION_OBJECT_ORDER:-}" \
  --inspection-standoff-m 0.90 \
  --inspection-standoff-tolerance-m 0.35 \
  --inspection-min-standoff-m 0.65 \
  --inspection-max-standoff-m 2.00 \
  --inspection-required-surface-coverage 0.85 \
  --inspection-image-margin-ratio 0.08 \
  --inspection-require-navigation-map \
  --inspection-require-camera-model \
  --inspection-goal-clearance-m 0.20 \
  --inspection-arrival-distance-m 0.35 \
  --inspection-arrival-yaw-deg 15 \
  --inspection-blocked-retry-every 5 \
  "${rerun_args[@]}" \
  --queries "$COARSE_QUERIES"
