#!/usr/bin/env bash
set -euo pipefail

DREAM_ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
CONFIG="$DREAM_ROOT/configs/simulation/hotel_suite_large_world_model.yaml"
EPISODE_ID=""
SHOW_SIM=0
OPEN_RERUN=0
RERUN_VIEWER="${DREAM_RERUN_VIEWER:-browser}"
RERUN_CONNECT_URL="${DREAM_RERUN_CONNECT_URL:-}"
RERUN_APPLICATION_ID="${DREAM_RERUN_APPLICATION_ID:-Dream_live_simulated_mapping}"
RERUN_RECORDING_ID="${DREAM_RERUN_RECORDING_ID:-}"
SMOOTH_VISUAL_MOTION=0
SKIP_SCENE_GRAPH=0
PREPARE_INSPECTIONS=0
RUN_FINE_INSPECTION=0

usage() {
  cat <<'EOF'
Usage: bash tools/run_simulated_world_model_experiment.sh [options]

Options:
  --config PATH       Experiment YAML.
  --episode-id ID     Unique episode ID; timestamped by default.
  --show-sim          Open the OmniGibson GUI.
  --open-rerun        Open DREAM's Rerun mapping viewer.
  --rerun-viewer MODE Use browser or native viewer when this command owns it.
  --rerun-connect-url URL
                      Publish into an existing shared Rerun gRPC recording.
  --rerun-application-id ID
                      Application ID used by all integrated mission stages.
  --rerun-recording-id ID
                      Recording ID used by all integrated mission stages.
  --visual            Open both OmniGibson and Rerun viewers.
  --smooth-visual-motion
                      Interpolate GUI-only robot motion. Off by default so
                      visual and headless runs receive equivalent RGB-D input.
  --skip-scene-graph  Capture/map/GT only; useful for a fast adapter check.
  --prepare-inspections
                      Validate arrival-triggered high-resolution RGB-D for each
                      predicted fixture; does not call Qwen.
  --run-fine-inspection
                      Prepare and execute Qwen + GroundingDINO + SAM2 for every
                      predicted fixture. Requires DASHSCOPE_API_KEY.
  -h, --help          Show this message.

The algorithm receives RGB-D, intrinsics and the configured pose stream only.
All segmentation, boxes, object states and traversability are written under
04_ground_truth and are consumed only after inference finishes.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --episode-id) EPISODE_ID="$2"; shift 2 ;;
    --show-sim) SHOW_SIM=1; shift ;;
    --open-rerun) OPEN_RERUN=1; shift ;;
    --rerun-viewer) RERUN_VIEWER="$2"; shift 2 ;;
    --rerun-connect-url) RERUN_CONNECT_URL="$2"; OPEN_RERUN=1; shift 2 ;;
    --rerun-application-id) RERUN_APPLICATION_ID="$2"; shift 2 ;;
    --rerun-recording-id) RERUN_RECORDING_ID="$2"; shift 2 ;;
    --visual) SHOW_SIM=1; OPEN_RERUN=1; shift ;;
    --smooth-visual-motion) SMOOTH_VISUAL_MOTION=1; shift ;;
    --skip-scene-graph) SKIP_SCENE_GRAPH=1; shift ;;
    --prepare-inspections) PREPARE_INSPECTIONS=1; shift ;;
    --run-fine-inspection) PREPARE_INSPECTIONS=1; RUN_FINE_INSPECTION=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[sim-experiment] unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "$RERUN_VIEWER" != "browser" && "$RERUN_VIEWER" != "native" ]]; then
  echo "[sim-experiment] --rerun-viewer must be browser or native" >&2
  exit 2
fi

cd "$DREAM_ROOT"

if [[ "$RUN_FINE_INSPECTION" -eq 1 && -z "${DASHSCOPE_API_KEY:-}" ]]; then
  echo "[sim-experiment] --run-fine-inspection requires DASHSCOPE_API_KEY in the process environment" >&2
  exit 2
fi
if [[ "$RUN_FINE_INSPECTION" -eq 1 && "$SKIP_SCENE_GRAPH" -eq 1 ]]; then
  echo "[sim-experiment] --run-fine-inspection cannot be combined with --skip-scene-graph" >&2
  exit 2
fi

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1090
source "$CONDA_BASE/etc/profile.d/conda.sh"

activate_env() {
  set +u
  conda activate "$1"
  set -u
}

require_cuda_env() {
  local env_name="$1"
  activate_env "$env_name"
  if ! python -c 'import sys, torch; available = torch.cuda.is_available(); print(f"[cuda-preflight] torch={torch.__version__} cuda={torch.version.cuda} available={available}" + (f" device={torch.cuda.get_device_name(0)}" if available else "")); sys.exit(0 if available else 3)'; then
    echo "[sim-experiment] CUDA is unavailable in conda environment '$env_name'; refusing CPU fallback" >&2
    exit 3
  fi
}

for CUDA_ENV in dream dream_det isaacsim51; do
  require_cuda_env "$CUDA_ENV"
done

INSPECTION_MODE="none"
if [[ "$RUN_FINE_INSPECTION" -eq 1 ]]; then
  INSPECTION_MODE="execute"
elif [[ "$PREPARE_INSPECTIONS" -eq 1 ]]; then
  INSPECTION_MODE="prepare"
fi
PREPARE_ARGS=(
  python tools/simulated_world_model_experiment.py prepare
  --config "$CONFIG"
  --inspection-mode "$INSPECTION_MODE"
)
if [[ "$SKIP_SCENE_GRAPH" -eq 1 ]]; then
  PREPARE_ARGS+=(--skip-scene-graph)
fi
if [[ -n "$EPISODE_ID" ]]; then
  PREPARE_ARGS+=(--episode-id "$EPISODE_ID")
fi
activate_env dream
"${PREPARE_ARGS[@]}"
# shellcheck disable=SC1091
source /tmp/dream_sim_last_episode.env

# The prepare-only / mapping-only contracts are deliberately offline: their
# help text promises that Qwen is not called.  Some full-pipeline profiles
# inherit online coarse-fixture VLM verification, so using the raw profile flag
# here would still construct QwenClient and fail late when no API key is
# present.  Only the explicit --run-fine-inspection mode is allowed to enable
# either coarse online VLM verification or the fine-inspection API worker.
EFFECTIVE_FIXTURE_ONLINE_VLM_VERIFY="$SIM_FIXTURE_ONLINE_VLM_VERIFY"
if [[ "$RUN_FINE_INSPECTION" -ne 1 && "$EFFECTIVE_FIXTURE_ONLINE_VLM_VERIFY" -eq 1 ]]; then
  echo "[sim-experiment] offline mode: disabling inherited online fixture VLM verification"
  EFFECTIVE_FIXTURE_ONLINE_VLM_VERIFY=0
fi

# The workstation's general remote-access proxy is intentionally preserved,
# but repeated probes show that its DashScope TLS tunnel can terminate with
# unexpected EOF. Bypass only the configured API host(s) for this experiment.
if [[ -n "${SIM_INSPECTION_NO_PROXY_HOSTS:-}" ]]; then
  if [[ -n "${NO_PROXY:-}" ]]; then
    export NO_PROXY="$NO_PROXY,$SIM_INSPECTION_NO_PROXY_HOSTS"
  else
    export NO_PROXY="$SIM_INSPECTION_NO_PROXY_HOSTS"
  fi
  export no_proxy="$NO_PROXY"
fi

FINE_WATCH_STOP_PATH="$SIM_CAPTURE_DIR/inspection_captures/capture_stream_complete.signal"
FINE_WATCH_DONE_PATH="$SIM_INCREMENTAL_RUNS_DIR/fine_inspection/online_worker_done.json"
FINE_COMMON_ARGS=(
  --mapping-dir "$SIM_MAPPING_DIR"
  --scene-graph-dir "$SIM_SCENE_GRAPH_DIR"
  --output-dir "$SIM_INCREMENTAL_RUNS_DIR/fine_inspection"
  --fixture-classes "$SIM_INSPECTION_TARGET_FIXTURE_CLASSES"
  --dovsg-root "$SIM_INSPECTION_DOVSG_ROOT"
  --local-classes "$SIM_INSPECTION_CLASS_FILE"
  --local-taxonomy "$SIM_INSPECTION_TAXONOMY"
  --inventory-model "$SIM_INSPECTION_INVENTORY_MODEL"
  --crop-model "$SIM_INSPECTION_CROP_MODEL"
  --base-url "$SIM_INSPECTION_BASE_URL"
  --inventory-review-passes "$SIM_INSPECTION_REVIEW_PASSES"
  --box-threshold "$SIM_INSPECTION_BOX_THRESHOLD"
  --text-threshold "$SIM_INSPECTION_TEXT_THRESHOLD"
  --local-min-confidence "$SIM_INSPECTION_MIN_CONFIDENCE"
  --camera-sweep-vlm-fallback-max-candidates "$SIM_INSPECTION_CAMERA_SWEEP_VLM_FALLBACK_MAX_CANDIDATES"
  --continue-on-error
  --inspection-capture-root "$SIM_CAPTURE_DIR/inspection_captures"
  --capture-match-max-center-distance-m "$SIM_INSPECTION_CAPTURE_MATCH_DISTANCE"
  --capture-match-min-bbox-overlap-ratio "$SIM_INSPECTION_CAPTURE_MATCH_MIN_BBOX_OVERLAP"
  --min-capture-width "$SIM_INSPECTION_CAPTURE_WIDTH"
  --min-capture-height "$SIM_INSPECTION_CAPTURE_HEIGHT"
  --device cuda
)
if [[ "$SIM_INSPECTION_REQUIRE_ACTIVE_CAPTURE" -eq 1 ]]; then
  FINE_COMMON_ARGS+=(--require-active-capture)
fi
if [[ "$SIM_INSPECTION_REQUIRE_SUPPORT_VIEW_CONTRACT" -eq 1 ]]; then
  FINE_COMMON_ARGS+=(--require-support-view-contract)
fi
if [[ "$SIM_INSPECTION_MAX_TARGETS" -gt 0 ]]; then
  FINE_COMMON_ARGS+=(--max-targets "$SIM_INSPECTION_MAX_TARGETS")
fi

SIM_VISUAL_ROBOT_URDF=""
if [[ "${SIM_VISUAL_ROBOT_ENABLED:-0}" -eq 1 && "$SHOW_SIM" -eq 1 ]]; then
  SIM_VISUAL_ROBOT_URDF="$SIM_CAPTURE_DIR/s2_lansi_combined_visual.urdf"
  python tools/build_s2_lansi_combined_urdf.py \
    --s2-urdf "$SIM_S2_URDF" \
    --lansi-urdf "$SIM_LANSI_URDF" \
    --mount-xyz "$SIM_VISUAL_ROBOT_MOUNT_XYZ" \
    --mount-rpy "$SIM_VISUAL_ROBOT_MOUNT_RPY" \
    --output "$SIM_VISUAL_ROBOT_URDF"
elif [[ "${SIM_VISUAL_ROBOT_ENABLED:-0}" -eq 1 ]]; then
  echo "[sim-experiment] headless run: skipping the display-only S2 + LANSI USD"
fi

MAPPER_ARGS=(
  python tools/live_simulated_dream_mapping.py
  --device cuda
  --capture-dir "$SIM_CAPTURE_DIR"
  --output-dir "$SIM_MAPPING_DIR"
  --expected-frames "$SIM_NUM_FRAMES"
  --height "$SIM_IMAGE_HEIGHT"
  --width "$SIM_IMAGE_WIDTH"
  --max-depth "$SIM_MAX_DEPTH"
  --voxel-resolution "$SIM_SEMANTIC_VOXEL_RESOLUTION"
  --grid-resolution "$SIM_SEMANTIC_GRID_RESOLUTION"
  --ground-max-height "$SIM_SEMANTIC_GROUND_MAX_HEIGHT"
  --obs-min-height "$SIM_SEMANTIC_OBS_MIN_HEIGHT"
  --obs-max-height "$SIM_SEMANTIC_OBS_MAX_HEIGHT"
  --obs-min-density "$SIM_SEMANTIC_OBS_MIN_DENSITY"
  --pad-obstacles "$SIM_SEMANTIC_PAD_OBSTACLES"
  --save-every "$SIM_SEMANTIC_CHECKPOINT_EVERY"
  --queries "$SIM_QUERIES"
  --require-markers
  --pose-protocol "$SIM_POSE_PROTOCOL"
  --pose-seed "$SIM_POSE_SEED"
  --pose-translation-noise-std-m "$SIM_POSE_TRANSLATION_NOISE_STD"
  --pose-yaw-noise-std-deg "$SIM_POSE_YAW_NOISE_STD_DEG"
  --pose-translation-drift-m-per-m "$SIM_POSE_TRANSLATION_DRIFT_PER_M"
  --pose-yaw-drift-deg-per-m "$SIM_POSE_YAW_DRIFT_DEG_PER_M"
)
if [[ "$SIM_TRAJECTORY_MODE" == "dream_frontier" ]]; then
  MAPPER_ARGS+=(
    --exploration-control-dir "$SIM_EXPLORATION_CONTROL_DIR"
    --frontier-every "$SIM_FRONTIER_EVERY"
    --frontier-max-distance-m "$SIM_FRONTIER_MAX_DISTANCE_M"
    --frontier-goal-min-hold-frames "$SIM_FRONTIER_GOAL_MIN_HOLD_FRAMES"
    --frontier-selection-policy "$SIM_FRONTIER_SELECTION_POLICY"
    --fixture-target-selection-policy "$SIM_FIXTURE_TARGET_SELECTION_POLICY"
    --frontier-random-seed "$SIM_FRONTIER_RANDOM_SEED"
    --frontier-graph-guidance-weight "$SIM_FRONTIER_GRAPH_GUIDANCE_WEIGHT"
    --frontier-graph-influence-radius-m "$SIM_FRONTIER_GRAPH_GUIDANCE_RADIUS_M"
    --vlfm-target-text "$SIM_VLFM_TARGET_TEXT"
    --vlfm-blip2-url "$SIM_VLFM_BLIP2_URL"
    --vlfm-timeout-sec "$SIM_VLFM_TIMEOUT_SEC"
    --max-vlfm-calls "$SIM_MAX_VLFM_CALLS"
    --max-path-length-m "$SIM_MAX_PATH_LENGTH_M"
    --navigation-failed-goal-exclusion-radius-m "$SIM_NAVIGATION_FAILED_GOAL_EXCLUSION_RADIUS"
    --navigation-failed-goal-cooldown-frames "$SIM_NAVIGATION_FAILED_GOAL_COOLDOWN_FRAMES"
    --fixture-classes "$SIM_FIXTURE_CLASSES"
    --fixture-check-every "$SIM_FIXTURE_CHECK_EVERY"
    --fixture-min-frames "$SIM_FIXTURE_MIN_FRAMES"
    --fixture-min-similarity "$SIM_FIXTURE_MIN_SIMILARITY"
    --fixture-class-min-similarity "$SIM_FIXTURE_CLASS_MIN_SIMILARITY"
    --fixture-class-prompt-aliases "$SIM_FIXTURE_CLASS_PROMPT_ALIASES"
    --fixture-min-score-margin "$SIM_FIXTURE_MIN_SCORE_MARGIN"
    --fixture-dbscan-eps-m "$SIM_FIXTURE_DBSCAN_EPS"
    --fixture-dbscan-min-samples "$SIM_FIXTURE_DBSCAN_MIN_SAMPLES"
    --fixture-min-cluster-points "$SIM_FIXTURE_MIN_CLUSTER_POINTS"
    --fixture-class-dbscan-eps-m "$SIM_FIXTURE_CLASS_DBSCAN_EPS"
    --fixture-class-dbscan-min-samples "$SIM_FIXTURE_CLASS_DBSCAN_MIN_SAMPLES"
    --fixture-class-min-cluster-points "$SIM_FIXTURE_CLASS_MIN_CLUSTER_POINTS"
    --fixture-class-min-height-m "$SIM_FIXTURE_CLASS_MIN_HEIGHT"
    --fixture-class-min-horizontal-span-m "$SIM_FIXTURE_CLASS_MIN_HORIZONTAL_SPAN"
    --fixture-class-min-horizontal-minor-span-m "$SIM_FIXTURE_CLASS_MIN_HORIZONTAL_MINOR_SPAN"
    --fixture-class-max-horizontal-span-m "$SIM_FIXTURE_CLASS_MAX_HORIZONTAL_SPAN"
    --fixture-class-max-horizontal-minor-span-m "$SIM_FIXTURE_CLASS_MAX_HORIZONTAL_MINOR_SPAN"
    --fixture-class-max-bbox-min-z-m "$SIM_FIXTURE_CLASS_MAX_BBOX_MIN_Z"
    --fixture-class-split-max-horizontal-span-m "$SIM_FIXTURE_CLASS_SPLIT_MAX_HORIZONTAL_SPAN"
    --fixture-class-split-min-gap-m "$SIM_FIXTURE_CLASS_SPLIT_MIN_GAP"
    --fixture-horizontal-slab-classes "$SIM_FIXTURE_HORIZONTAL_SLAB_CLASSES"
    --fixture-association-distance-m "$SIM_FIXTURE_ASSOCIATION_DISTANCE"
    --fixture-revisit-merge-classes "$SIM_FIXTURE_REVISIT_MERGE_CLASSES"
    --fixture-revisit-merge-min-birth-gap-frames "$SIM_FIXTURE_REVISIT_MERGE_MIN_BIRTH_GAP"
    --fixture-revisit-merge-max-center-distance-m "$SIM_FIXTURE_REVISIT_MERGE_MAX_CENTER_DISTANCE"
    --fixture-revisit-merge-min-iou-3d "$SIM_FIXTURE_REVISIT_MERGE_MIN_IOU_3D"
    --fixture-revisit-merge-min-footprint-overlap "$SIM_FIXTURE_REVISIT_MERGE_MIN_FOOTPRINT_OVERLAP"
    --fixture-revisit-merge-min-source-jaccard "$SIM_FIXTURE_REVISIT_MERGE_MIN_SOURCE_JACCARD"
    --fixture-revisit-merge-max-history-distance-m "$SIM_FIXTURE_REVISIT_MERGE_MAX_HISTORY_DISTANCE"
    --fixture-min-confirmations "$SIM_FIXTURE_MIN_CONFIRMATIONS"
    --fixture-max-missed-checks "$SIM_FIXTURE_MAX_MISSED_CHECKS"
    --online-memory-prior-existence "$SIM_ONLINE_MEMORY_PRIOR_EXISTENCE"
    --online-memory-positive-log-odds "$SIM_ONLINE_MEMORY_POSITIVE_LOG_ODDS"
    --online-memory-visible-miss-log-odds "$SIM_ONLINE_MEMORY_VISIBLE_MISS_LOG_ODDS"
    --online-memory-vlm-positive-log-odds "$SIM_ONLINE_MEMORY_VLM_POSITIVE_LOG_ODDS"
    --online-memory-vlm-negative-log-odds "$SIM_ONLINE_MEMORY_VLM_NEGATIVE_LOG_ODDS"
    --online-memory-confirmation-probability "$SIM_ONLINE_MEMORY_CONFIRMATION_PROBABILITY"
    --online-memory-retention-probability "$SIM_ONLINE_MEMORY_RETENTION_PROBABILITY"
    --online-memory-removal-probability "$SIM_ONLINE_MEMORY_REMOVAL_PROBABILITY"
    --online-memory-min-visible-misses-for-removal "$SIM_ONLINE_MEMORY_MIN_VISIBLE_MISSES"
    --online-memory-occlusion-tolerance-m "$SIM_ONLINE_MEMORY_OCCLUSION_TOLERANCE"
    --online-memory-min-visible-samples "$SIM_ONLINE_MEMORY_MIN_VISIBLE_SAMPLES"
    --online-memory-move-threshold-m "$SIM_ONLINE_MEMORY_MOVE_THRESHOLD"
    --fixture-online-vlm-model "$SIM_FIXTURE_ONLINE_VLM_MODEL"
    --fixture-online-vlm-base-url "$SIM_FIXTURE_ONLINE_VLM_BASE_URL"
    --fixture-online-vlm-classification-labels "$SIM_FIXTURE_ONLINE_VLM_CLASSIFICATION_LABELS"
    --fixture-online-vlm-min-confidence "$SIM_FIXTURE_ONLINE_VLM_MIN_CONFIDENCE"
    --fixture-online-vlm-min-positive-views "$SIM_FIXTURE_ONLINE_VLM_MIN_POSITIVE_VIEWS"
    --fixture-online-vlm-max-negative-views "$SIM_FIXTURE_ONLINE_VLM_MAX_NEGATIVE_VIEWS"
    --fixture-online-vlm-max-calls-per-check "$SIM_FIXTURE_ONLINE_VLM_MAX_CALLS_PER_CHECK"
    --fixture-online-vlm-direct-min-confirmations "$SIM_FIXTURE_ONLINE_VLM_DIRECT_MIN_CONFIRMATIONS"
    --fixture-online-vlm-direct-min-confidence "$SIM_FIXTURE_ONLINE_VLM_DIRECT_MIN_CONFIDENCE"
    --fixture-online-vlm-direct-min-score-margin "$SIM_FIXTURE_ONLINE_VLM_DIRECT_MIN_SCORE_MARGIN"
    --fixture-online-vlm-max-total-attempts "$SIM_FIXTURE_ONLINE_VLM_MAX_TOTAL_ATTEMPTS"
    --fixture-online-vlm-max-inflight-calls "$SIM_FIXTURE_ONLINE_VLM_MAX_INFLIGHT_CALLS"
    --fixture-online-vlm-crop-padding-px "$SIM_FIXTURE_ONLINE_VLM_CROP_PADDING_PX"
    --fixture-online-vlm-timeout-sec "$SIM_FIXTURE_ONLINE_VLM_TIMEOUT_SEC"
    --fixture-standoff-m "$SIM_FIXTURE_STANDOFF"
    --fixture-min-standoff-m "$SIM_FIXTURE_MIN_STANDOFF"
    --fixture-max-standoff-m "$SIM_FIXTURE_MAX_STANDOFF"
    --fixture-arrival-distance-m "$SIM_FIXTURE_ARRIVAL_DISTANCE"
    --fixture-required-surface-coverage "$SIM_FIXTURE_REQUIRED_SURFACE_COVERAGE"
    --fixture-min-projected-support-area-ratio "$SIM_FIXTURE_MIN_PROJECTED_SUPPORT_AREA_RATIO"
    --fixture-class-min-projected-support-area-ratio "$SIM_FIXTURE_CLASS_MIN_PROJECTED_SUPPORT_AREA_RATIO"
    --fixture-image-margin-ratio "$SIM_FIXTURE_IMAGE_MARGIN_RATIO"
    --fixture-support-focus-classes "$SIM_INSPECTION_SUPPORT_FOCUS_CLASSES"
    --fixture-support-focus-height-offsets-m "$SIM_INSPECTION_SUPPORT_FOCUS_HEIGHT_OFFSETS_M"
    --fixture-goal-stall-frames "$SIM_FIXTURE_GOAL_STALL_FRAMES"
    --fixture-goal-min-progress-m "$SIM_FIXTURE_GOAL_MIN_PROGRESS"
    --fixture-goal-exclusion-radius-m "$SIM_FIXTURE_GOAL_EXCLUSION_RADIUS"
    --fixture-goal-max-viewpoint-attempts "$SIM_FIXTURE_GOAL_MAX_VIEWPOINT_ATTEMPTS"
    --fixture-goal-max-total-failures "$SIM_FIXTURE_GOAL_MAX_TOTAL_FAILURES"
    --inspection-capture-index "$SIM_CAPTURE_DIR/inspection_captures/index.json"
    --fixture-goal-retry-cooldown-frames "$SIM_FIXTURE_GOAL_RETRY_COOLDOWN"
    --fixture-goal-max-executor-snap-m "$SIM_FIXTURE_GOAL_MAX_EXECUTOR_SNAP"
    --dynamic-memory-classes "$SIM_DYNAMIC_MEMORY_CLASSES"
    --dynamic-memory-check-every "$SIM_DYNAMIC_MEMORY_CHECK_EVERY"
    --dynamic-memory-min-similarity "$SIM_DYNAMIC_MEMORY_MIN_SIMILARITY"
    --dynamic-memory-class-min-similarity "$SIM_DYNAMIC_MEMORY_CLASS_MIN_SIMILARITY"
    --dynamic-memory-dbscan-eps-m "$SIM_DYNAMIC_MEMORY_DBSCAN_EPS"
    --dynamic-memory-min-cluster-points "$SIM_DYNAMIC_MEMORY_MIN_CLUSTER_POINTS"
    --dynamic-memory-association-distance-m "$SIM_DYNAMIC_MEMORY_ASSOCIATION_DISTANCE"
  )
  if [[ "$SIM_ONLINE_MEMORY_ENABLED" -eq 1 ]]; then
    MAPPER_ARGS+=(--online-memory)
  else
    MAPPER_ARGS+=(--no-online-memory)
  fi
  if [[ "$EFFECTIVE_FIXTURE_ONLINE_VLM_VERIFY" -eq 1 ]]; then
    MAPPER_ARGS+=(--fixture-online-vlm-verify)
  else
    MAPPER_ARGS+=(--no-fixture-online-vlm-verify)
  fi
  if [[ "$SIM_FIXTURE_ONLINE_VLM_SELECTIVE" -eq 1 ]]; then
    MAPPER_ARGS+=(--fixture-online-vlm-selective)
  else
    MAPPER_ARGS+=(--no-fixture-online-vlm-selective)
  fi
  if [[ "$SIM_FIXTURE_PRIORITY" -eq 1 ]]; then
    MAPPER_ARGS+=(--fixture-inspection-classes "$SIM_INSPECTION_TARGET_FIXTURE_CLASSES")
  else
    # Keep the full online large-object world model for visualization and
    # evaluation, while explicitly disabling P100 inspection navigation.
    MAPPER_ARGS+=(--fixture-inspection-classes "")
  fi
fi
if [[ "$SIM_AUTO_STOP" -eq 1 ]]; then
  MAPPER_ARGS+=(
    --auto-stop
    --auto-stop-min-frames "$SIM_AUTO_STOP_MIN_FRAMES"
    --auto-stop-window "$SIM_AUTO_STOP_WINDOW"
    --auto-stop-max-frontier-density "$SIM_AUTO_STOP_MAX_FRONTIER_DENSITY"
    --auto-stop-no-valid-frontier-frames "$SIM_AUTO_STOP_NO_VALID_FRONTIER_FRAMES"
    --auto-stop-settled-exploration-frames "$SIM_AUTO_STOP_SETTLED_EXPLORATION_FRAMES"
    --auto-stop-fixture-graph-stable-intervals "$SIM_AUTO_STOP_FIXTURE_GRAPH_STABLE_INTERVALS"
    --auto-stop-fixture-graph-max-step-center-shift-m "$SIM_AUTO_STOP_FIXTURE_GRAPH_MAX_STEP_CENTER_SHIFT"
    --auto-stop-fixture-graph-max-total-center-shift-m "$SIM_AUTO_STOP_FIXTURE_GRAPH_MAX_TOTAL_CENTER_SHIFT"
    --auto-stop-max-explored-growth-ratio "$SIM_AUTO_STOP_MAX_EXPLORED_GROWTH"
    --auto-stop-max-semantic-growth-ratio "$SIM_AUTO_STOP_MAX_SEMANTIC_GROWTH"
    --stalled-navigation-stop-frames "$SIM_STALLED_NAVIGATION_STOP_FRAMES"
  )
fi
if [[ "$OPEN_RERUN" -eq 1 ]]; then
  MAPPER_ARGS+=(
    --open-rerun
    --rerun-viewer "$RERUN_VIEWER"
    --rerun-application-id "$RERUN_APPLICATION_ID"
  )
  if [[ -n "$RERUN_CONNECT_URL" ]]; then
    MAPPER_ARGS+=(--rerun-connect-url "$RERUN_CONNECT_URL")
  fi
  if [[ -n "$RERUN_RECORDING_ID" ]]; then
    MAPPER_ARGS+=(--rerun-recording-id "$RERUN_RECORDING_ID")
  fi
fi
if [[ "$RUN_FINE_INSPECTION" -eq 1 ]]; then
  MAPPER_ARGS+=(
    --online-fine-track-file "$SIM_INCREMENTAL_RUNS_DIR/fine_inspection/online_fine_tracks_latest.json"
    --online-fine-done-file "$FINE_WATCH_DONE_PATH"
    --online-fine-final-wait-sec "${SIM_ONLINE_FINE_FINAL_WAIT_SEC:-1800}"
  )
fi
if [[ "$SIM_ENABLE_LIDAR" -eq 1 ]]; then
  MAPPER_ARGS+=(
    --enable-live-lidar
    --lidar-live-resolution "$SIM_LIDAR_NAV_RESOLUTION"
    --lidar-live-padding-m "$SIM_LIDAR_NAV_PADDING"
    --lidar-live-ray-stride "$SIM_LIDAR_LIVE_RAY_STRIDE"
    --lidar-live-min-hits "$SIM_LIDAR_NAV_MIN_HITS"
    --lidar-navigation-warmup-frames "$SIM_LIDAR_NAVIGATION_WARMUP_FRAMES"
    --lidar-planning-obstacle-inflation-m "$SIM_LIDAR_PLANNING_INFLATION"
  )
  if [[ "$SIM_LIDAR_FUSE_RGBD_VERTICAL_OBSTACLES" -eq 1 ]]; then
    MAPPER_ARGS+=(--lidar-fuse-rgbd-vertical-obstacles)
  fi
fi

cleanup() {
  if [[ -n "${FINE_WATCHER_PID:-}" ]] && kill -0 "$FINE_WATCHER_PID" >/dev/null 2>&1; then
    mkdir -p "$(dirname "$FINE_WATCH_STOP_PATH")"
    touch "$FINE_WATCH_STOP_PATH"
    kill -TERM "$FINE_WATCHER_PID" >/dev/null 2>&1 || true
    wait "$FINE_WATCHER_PID" >/dev/null 2>&1 || true
  fi
  if [[ -n "${MAPPER_PID:-}" ]] && kill -0 "$MAPPER_PID" >/dev/null 2>&1; then
    echo "[sim-experiment] requesting graceful mapper checkpoint"
    kill -TERM "$MAPPER_PID" >/dev/null 2>&1 || true
    if ! timeout 120 tail --pid="$MAPPER_PID" -f /dev/null >/dev/null 2>&1; then
      echo "[sim-experiment] mapper did not stop within 120s; forcing termination" >&2
      kill -KILL "$MAPPER_PID" >/dev/null 2>&1 || true
    fi
    wait "$MAPPER_PID" >/dev/null 2>&1 || true
  fi
}
on_exit() {
  status=$?
  trap - EXIT
  cleanup
  if [[ "$status" -ne 0 && "${SIM_SAFE_FINALIZE_ON_INTERRUPT:-0}" -eq 1 && -n "${SIM_EPISODE_DIR:-}" ]]; then
    if [[ -f "$SIM_MAPPING_DIR/live_status.json" ]]; then
      echo "[sim-experiment] interrupted or failed; recovering a consistent prefix and running safe finalize"
      set +e
      activate_env dream_det
      SAFE_FINALIZE_ARGS=(
        python tools/finalize_interrupted_simulation_episode.py
        --episode-dir "$SIM_EPISODE_DIR"
        --build-baseline
      )
      if [[ "$PREPARE_INSPECTIONS" -eq 1 ]]; then
        SAFE_FINALIZE_ARGS+=(--prepare-inspections)
      fi
      if [[ "$RUN_FINE_INSPECTION" -eq 1 ]]; then
        echo "[sim-experiment] interruption recovery will reconcile any existing online ledger; it will not repeat uncertain API calls"
      fi
      "${SAFE_FINALIZE_ARGS[@]}" 2>&1 | tee "$SIM_LOG_DIR/safe_finalize.log"
      finalize_status=${PIPESTATUS[0]}
      set -e
      if [[ "$finalize_status" -eq 0 ]]; then
        echo "[sim-experiment] safe finalize complete: $SIM_EPISODE_DIR"
        return "$status"
      fi
      echo "[sim-experiment] safe finalize failed with status $finalize_status" >&2
    fi
  fi
  if [[ "$status" -ne 0 && -n "${SIM_EPISODE_DIR:-}" ]]; then
    set +e
    activate_env dream_det
    python tools/simulated_world_model_experiment.py mark-failed \
      --episode-dir "$SIM_EPISODE_DIR" \
      --reason "runner_exit_status_${status}"
    set -e
  fi
  return "$status"
}
trap on_exit EXIT

echo "[sim-experiment] starting DREAM mapping watcher"
activate_env dream
PYTHONUNBUFFERED=1 "${MAPPER_ARGS[@]}" >"$SIM_LOG_DIR/mapping.log" 2>&1 &
MAPPER_PID=$!

if [[ "$RUN_FINE_INSPECTION" -eq 1 ]]; then
  echo "[sim-experiment] starting arrival-triggered fine-inspection watcher"
  activate_env dream_det
  ONLINE_FINE_ARGS=(
    python tools/run_simulated_fine_inspection.py
    "${FINE_COMMON_ARGS[@]}"
    --execute
    --watch-active-captures
    --watch-stop-path "$FINE_WATCH_STOP_PATH"
    --watch-done-file "$FINE_WATCH_DONE_PATH"
  )
  PYTHONUNBUFFERED=1 "${ONLINE_FINE_ARGS[@]}" >"$SIM_LOG_DIR/fine_inspection_online.log" 2>&1 &
  FINE_WATCHER_PID=$!
fi

CAPTURE_ARGS=(
  python tools/export_omnigibson_scene_for_dream.py
  --scene "$SIM_SCENE"
  --output-dir "$SIM_CAPTURE_DIR"
  --num-frames "$SIM_NUM_FRAMES"
  --image-width "$SIM_IMAGE_WIDTH"
  --image-height "$SIM_IMAGE_HEIGHT"
  --anti-aliasing-mode "$SIM_ANTI_ALIASING_MODE"
  --sensor-profile "$SIM_SENSOR_PROFILE"
  --camera-height "$SIM_CAMERA_HEIGHT"
  --trajectory-mode "$SIM_TRAJECTORY_MODE"
  --robot-model "$SIM_ROBOT_MODEL"
  --robot-camera-forward-offset "$SIM_CAMERA_FORWARD_OFFSET"
  --robot-camera-look-ahead "$SIM_CAMERA_LOOK_AHEAD"
  --explore-num-goals "$SIM_EXPLORE_NUM_GOALS"
  --explore-goal-candidates "$SIM_EXPLORE_GOAL_CANDIDATES"
  --explore-min-goal-distance "$SIM_EXPLORE_MIN_GOAL_DISTANCE"
  --initial-pose-policy "$SIM_INITIAL_POSE_POLICY"
  --initial-pose-xy "$SIM_INITIAL_POSE_XY"
  --initial-yaw-deg "$SIM_INITIAL_YAW_DEG"
  --initial-pose-min-clearance-m "$SIM_INITIAL_POSE_MIN_CLEARANCE"
  --pitch-deg "$SIM_PITCH_DEG"
  --seed "$SIM_SEED"
  --max-depth-export "$SIM_MAX_DEPTH"
  --write-live-frame-markers
  --export-ground-truth
  --ground-truth-modalities "$SIM_GT_MODALITIES"
  --stop-signal-path "$SIM_CAPTURE_DIR/stop_capture.json"
  --mapping-status-path "$SIM_MAPPING_DIR/live_status.json"
  --max-unprocessed-frames "$SIM_MAX_UNPROCESSED_FRAMES"
  --backpressure-poll-sec "$SIM_BACKPRESSURE_POLL_SEC"
  --backpressure-timeout-sec "$SIM_BACKPRESSURE_TIMEOUT_SEC"
  --inspection-capture-width "$SIM_INSPECTION_CAPTURE_WIDTH"
  --inspection-capture-height "$SIM_INSPECTION_CAPTURE_HEIGHT"
  --inspection-capture-burst-count "$SIM_INSPECTION_CAPTURE_BURST_COUNT"
  --inspection-capture-render-steps "$SIM_INSPECTION_CAPTURE_RENDER_STEPS"
  "--inspection-camera-sweep-yaw-offsets-deg=$SIM_INSPECTION_CAMERA_SWEEP_YAW_OFFSETS_DEG"
  "--inspection-camera-sweep-pitch-offsets-deg=$SIM_INSPECTION_CAMERA_SWEEP_PITCH_OFFSETS_DEG"
  --inspection-min-projected-support-area-ratio "$SIM_INSPECTION_MIN_PROJECTED_SUPPORT_AREA_RATIO"
  --inspection-class-min-projected-support-area-ratio "$SIM_INSPECTION_CLASS_MIN_PROJECTED_SUPPORT_AREA_RATIO"
  --inspection-min-projected-surface-coverage "$SIM_INSPECTION_MIN_PROJECTED_SURFACE_COVERAGE"
  --inspection-image-margin-ratio "$SIM_INSPECTION_IMAGE_MARGIN_RATIO"
  --inspection-min-depth-consistent-surface-ratio "$SIM_INSPECTION_MIN_DEPTH_CONSISTENT_SURFACE_RATIO"
  --inspection-class-min-depth-consistent-surface-ratio "$SIM_INSPECTION_CLASS_MIN_DEPTH_CONSISTENT_SURFACE_RATIO"
  --inspection-support-focus-classes "$SIM_INSPECTION_SUPPORT_FOCUS_CLASSES"
  --inspection-support-focus-height-offsets-m "$SIM_INSPECTION_SUPPORT_FOCUS_HEIGHT_OFFSETS_M"
)
if [[ "$SIM_INSPECTION_CAMERA_SWEEP_ENABLED" -eq 1 ]]; then
  CAPTURE_ARGS+=(--inspection-camera-sweep)
else
  CAPTURE_ARGS+=(--no-inspection-camera-sweep)
fi
if [[ "$SIM_TRAV_MAP_WITH_OBJECTS" -eq 0 ]]; then
  CAPTURE_ARGS+=(--no-trav-map-with-objects)
fi
if [[ "$SIM_OPEN_DOORS_ON_START" -eq 1 ]]; then
  CAPTURE_ARGS+=(--open-doors-on-start)
fi
if [[ -n "${SIM_DYNAMIC_OBJECT_SCHEDULE:-}" ]]; then
  CAPTURE_ARGS+=(--dynamic-object-schedule "$SIM_DYNAMIC_OBJECT_SCHEDULE")
fi
if [[ -n "${SIM_CONTROLLED_NAVIGATION_SCRIPT:-}" ]]; then
  CAPTURE_ARGS+=(--controlled-navigation-script "$SIM_CONTROLLED_NAVIGATION_SCRIPT")
fi
if [[ "$SIM_TRAJECTORY_MODE" == "dream_frontier" ]]; then
  CAPTURE_ARGS+=(
    --exploration-control-dir "$SIM_EXPLORATION_CONTROL_DIR"
    --frontier-step-m "$SIM_FRONTIER_STEP_M"
    --frontier-arrival-distance-m "$SIM_FRONTIER_ARRIVAL_DISTANCE_M"
    --inspection-navigation-arrival-distance-m "$SIM_INSPECTION_NAVIGATION_ARRIVAL_DISTANCE_M"
    --frontier-command-timeout-sec "$SIM_FRONTIER_COMMAND_TIMEOUT"
    --navigation-stall-window-frames "$SIM_NAVIGATION_STALL_WINDOW_FRAMES"
    --navigation-stall-min-path-progress-m "$SIM_NAVIGATION_STALL_MIN_PATH_PROGRESS"
    --navigation-stall-min-net-displacement-m "$SIM_NAVIGATION_STALL_MIN_NET_DISPLACEMENT"
    --navigation-stall-max-oscillation-ratio "$SIM_NAVIGATION_STALL_MAX_OSCILLATION_RATIO"
    --navigation-max-executor-snap-m "$SIM_NAVIGATION_MAX_EXECUTOR_SNAP"
    --navigation-max-deferred-final-snap-m "$SIM_NAVIGATION_MAX_DEFERRED_FINAL_SNAP"
  )
fi
if [[ "$SIM_HIDE_PROXY_ROBOT" -eq 1 ]]; then
  CAPTURE_ARGS+=(--hide-proxy-robot)
fi
if [[ -n "$SIM_VISUAL_ROBOT_URDF" ]]; then
  CAPTURE_ARGS+=(--visual-robot-urdf "$SIM_VISUAL_ROBOT_URDF")
fi
if [[ "$SIM_ENABLE_LIDAR" -eq 1 ]]; then
  CAPTURE_ARGS+=(
    --enable-lidar
    --lidar-height "$SIM_LIDAR_HEIGHT"
    --lidar-min-range "$SIM_LIDAR_MIN_RANGE"
    --lidar-max-range "$SIM_LIDAR_MAX_RANGE"
    --lidar-horizontal-resolution-deg "$SIM_LIDAR_HORIZONTAL_RESOLUTION"
  )
fi
if [[ "$SHOW_SIM" -eq 0 ]]; then
  CAPTURE_ARGS+=(--headless)
elif [[ "$SMOOTH_VISUAL_MOTION" -eq 1 ]]; then
  # Optional display-only interpolation changes renderer history and can alter
  # RGB embeddings. Keep it opt-in for controlled visual/headless comparisons.
  CAPTURE_ARGS+=(--visualize-robot-motion --motion-steps-per-frame 8)
fi
if [[ "$SIM_QUICK_LOAD" -eq 1 ]]; then
  CAPTURE_ARGS+=(--quick-load)
fi

echo "[sim-experiment] starting OmniGibson capture with evaluation-only GT export"
activate_env isaacsim51
set +e
PYTHONUNBUFFERED=1 "${CAPTURE_ARGS[@]}" 2>&1 | tee "$SIM_LOG_DIR/capture.log"
CAPTURE_STATUS=${PIPESTATUS[0]}
set -e
if [[ "$RUN_FINE_INSPECTION" -eq 1 ]]; then
  mkdir -p "$(dirname "$FINE_WATCH_STOP_PATH")"
  # Signal the producer side before waiting on mapper. The mapper may be in its
  # bounded final-fine wait, while this lets the worker drain and publish done;
  # keeping this ordering avoids a mapper/worker circular wait.
  touch "$FINE_WATCH_STOP_PATH"
fi
if [[ "$CAPTURE_STATUS" -ne 0 ]]; then
  printf '{"stage":"omnigibson_capture","exit_status":%d,"automatic_stop":false}\n' \
    "$CAPTURE_STATUS" > "$SIM_LOG_DIR/pipeline_failure.json"
  echo "[sim-experiment] OmniGibson capture failed with status $CAPTURE_STATUS" >&2
  exit "$CAPTURE_STATUS"
fi

if [[ -n "${FINE_WATCHER_PID:-}" ]]; then
  echo "[sim-experiment] waiting for online fine-inspection queue to drain"
  wait "$FINE_WATCHER_PID"
  unset FINE_WATCHER_PID
fi
echo "[sim-experiment] waiting for DREAM mapping"
wait "$MAPPER_PID"
unset MAPPER_PID

if [[ "$SIM_ENABLE_LIDAR" -eq 1 ]]; then
  echo "[sim-experiment] building sensor-derived lidar occupancy map"
  activate_env dream_det
  python tools/build_simulated_lidar_occupancy.py \
    --capture-dir "$SIM_CAPTURE_DIR" \
    --output-dir "$SIM_MAPPING_DIR/navigation" \
    --resolution "$SIM_LIDAR_NAV_RESOLUTION" \
    --padding-m "$SIM_LIDAR_NAV_PADDING" \
    --ray-stride "$SIM_LIDAR_NAV_RAY_STRIDE" \
    --min-occupied-hits "$SIM_LIDAR_NAV_MIN_HITS" \
    2>&1 | tee "$SIM_LOG_DIR/lidar_occupancy.log"
fi

if [[ "$SKIP_SCENE_GRAPH" -eq 0 ]]; then
  echo "[sim-experiment] extracting predicted service-scene graph"
  activate_env dream_det
  SCENE_GRAPH_EXTRA_ARGS=(
    --class-dbscan-eps "$SIM_CLASS_DBSCAN_EPS"
    --class-dbscan-min-samples "$SIM_CLASS_DBSCAN_MIN_SAMPLES"
    --class-min-points-per-object "$SIM_CLASS_MIN_POINTS_PER_OBJECT"
    --class-min-height-m "$SIM_CLASS_MIN_HEIGHT"
    --class-min-horizontal-span-m "$SIM_CLASS_MIN_HORIZONTAL_SPAN"
    --class-min-horizontal-minor-span-m "$SIM_CLASS_MIN_HORIZONTAL_MINOR_SPAN"
    --class-max-horizontal-span-m "$SIM_CLASS_MAX_HORIZONTAL_SPAN"
    --class-max-horizontal-minor-span-m "$SIM_CLASS_MAX_HORIZONTAL_MINOR_SPAN"
    --class-max-bbox-min-z-m "$SIM_CLASS_MAX_BBOX_MIN_Z"
    --class-split-max-horizontal-span-m "$SIM_CLASS_SPLIT_MAX_HORIZONTAL_SPAN"
    --class-split-min-gap-m "$SIM_CLASS_SPLIT_MIN_GAP"
    --horizontal-slab-classes "$SIM_HORIZONTAL_SLAB_CLASSES"
    --vertical-panel-classes "$SIM_VERTICAL_PANEL_CLASSES"
  )
  if [[ "$SIM_COMPETITIVE_CLASS_ASSIGNMENT" -eq 1 ]]; then
    SCENE_GRAPH_EXTRA_ARGS+=(--competitive-class-assignment)
  fi
  if [[ "$SIM_ASSOCIATION_FRAGMENT_MERGE" -eq 1 ]]; then
    SCENE_GRAPH_EXTRA_ARGS+=(
      --association-fragment-merge
      --association-fragment-classes "$SIM_ASSOCIATION_FRAGMENT_CLASSES"
    )
  fi
  if [[ "$SIM_RETAIN_UNMATCHED_BATCH_FIXTURES" -eq 1 ]]; then
    SCENE_GRAPH_EXTRA_ARGS+=(--retain-unmatched-batch-fixtures)
  fi
  if [[ "$RUN_FINE_INSPECTION" -eq 1 && "$SIM_SCENE_GRAPH_USE_MLLM_VERIFY" -eq 1 ]]; then
    SCENE_GRAPH_EXTRA_ARGS+=(
      --use-mllm-verify
      --mllm-provider "$SIM_SCENE_GRAPH_MLLM_PROVIDER"
      --mllm-model "$SIM_SCENE_GRAPH_MLLM_MODEL"
      --mllm-base-url "$SIM_SCENE_GRAPH_MLLM_BASE_URL"
      --mllm-input-scope all_extracted
      --mllm-include-classes "$SIM_SCENE_GRAPH_MLLM_INCLUDE_CLASSES"
      --mllm-max-frames-per-object 2
    )
  fi
  python tools/finalize_g1_live_mapping_run.py \
    --output-dir "$SIM_MAPPING_DIR" \
    --scene-graph-output-dir "$SIM_SCENE_GRAPH_DIR" \
    --scene-graph-classes "$SIM_CLASS_FILE" \
    --device cuda \
    --min-similarity "$SIM_MIN_SIMILARITY" \
    --class-min-similarity "$SIM_CLASS_MIN_SIMILARITY" \
    --class-prompt-aliases "$SIM_CLASS_PROMPT_ALIASES" \
    --dbscan-eps "$SIM_DBSCAN_EPS" \
    --min-points-per-object "$SIM_MIN_POINTS_PER_OBJECT" \
    --min-score-margin "$SIM_MIN_SCORE_MARGIN" \
    --competition-class-names "$SIM_COMPETITION_CLASS_NAMES" \
    --use-object-association \
    --association-max-center-distance "$SIM_ASSOCIATION_MAX_CENTER_DISTANCE" \
    --association-large-object-long-range \
    --association-large-object-classes "$SIM_FIXTURE_CLASSES" \
    --association-large-object-max-center-distance "$SIM_ASSOCIATION_LARGE_MAX_CENTER_DISTANCE" \
    --reconcile-online-fixtures \
    --merge-duplicate-online-fixtures \
    --online-fixture-graph "$SIM_MAPPING_DIR/fixture_scene_graph_latest.json" \
    --online-fixture-classes "$SIM_FIXTURE_CLASSES" \
    --persistent-static-classes "$SIM_FIXTURE_CLASSES" \
    --persistent-movable-classes "" \
    --no-rerun-overlay \
    "${SCENE_GRAPH_EXTRA_ARGS[@]}" \
    2>&1 | tee "$SIM_LOG_DIR/scene_graph.log"

  if [[ "$SIM_PREFIX_BENCHMARK" -eq 1 ]]; then
    echo "[sim-experiment] building scene graphs for sensor-only map prefixes"
    PREFIX_GRAPH_ARGS=(
      python tools/build_simulated_prefix_scene_graphs.py
      --checkpoint-dir "$SIM_MAPPING_DIR/semantic_map_checkpoints"
      --output-dir "$SIM_SCENE_GRAPH_DIR/checkpoints"
      --classes "$SIM_CLASS_FILE"
      --device cuda
      --min-similarity "$SIM_MIN_SIMILARITY"
      --class-min-similarity "$SIM_CLASS_MIN_SIMILARITY"
      --class-prompt-aliases "$SIM_CLASS_PROMPT_ALIASES"
      --dbscan-eps "$SIM_DBSCAN_EPS"
      --min-points-per-object "$SIM_MIN_POINTS_PER_OBJECT"
      --min-score-margin "$SIM_MIN_SCORE_MARGIN"
      --competition-class-names "$SIM_COMPETITION_CLASS_NAMES"
      --class-dbscan-eps "$SIM_CLASS_DBSCAN_EPS"
      --class-dbscan-min-samples "$SIM_CLASS_DBSCAN_MIN_SAMPLES"
      --class-min-points-per-object "$SIM_CLASS_MIN_POINTS_PER_OBJECT"
      --class-min-height-m "$SIM_CLASS_MIN_HEIGHT"
      --class-min-horizontal-span-m "$SIM_CLASS_MIN_HORIZONTAL_SPAN"
      --class-min-horizontal-minor-span-m "$SIM_CLASS_MIN_HORIZONTAL_MINOR_SPAN"
      --class-max-horizontal-span-m "$SIM_CLASS_MAX_HORIZONTAL_SPAN"
      --class-max-horizontal-minor-span-m "$SIM_CLASS_MAX_HORIZONTAL_MINOR_SPAN"
      --class-max-bbox-min-z-m "$SIM_CLASS_MAX_BBOX_MIN_Z"
      --class-split-max-horizontal-span-m "$SIM_CLASS_SPLIT_MAX_HORIZONTAL_SPAN"
      --class-split-min-gap-m "$SIM_CLASS_SPLIT_MIN_GAP"
      --horizontal-slab-classes "$SIM_HORIZONTAL_SLAB_CLASSES"
      --vertical-panel-classes "$SIM_VERTICAL_PANEL_CLASSES"
      --fixture-classes "$SIM_FIXTURE_CLASSES"
    )
    if [[ "$SIM_COMPETITIVE_CLASS_ASSIGNMENT" -eq 1 ]]; then
      PREFIX_GRAPH_ARGS+=(--competitive-class-assignment)
    fi
    "${PREFIX_GRAPH_ARGS[@]}" \
      2>&1 | tee "$SIM_LOG_DIR/prefix_scene_graphs.log"
  fi
fi

if [[ "$SKIP_SCENE_GRAPH" -eq 0 && "$PREPARE_INSPECTIONS" -eq 1 ]]; then
  activate_env dream_det
  INSPECTION_ARGS=(
    python tools/run_simulated_fine_inspection.py
    "${FINE_COMMON_ARGS[@]}"
  )
  if [[ "$RUN_FINE_INSPECTION" -eq 1 ]]; then
    echo "[sim-experiment] reconciling online fine results with the finalized coarse graph (no API calls)"
    INSPECTION_ARGS+=(--reconcile-online-results)
  else
    echo "[sim-experiment] preparing predicted-fixture RGB-D inspection replays"
  fi
  "${INSPECTION_ARGS[@]}" 2>&1 | tee "$SIM_LOG_DIR/fine_inspection.log"
fi

echo "[sim-experiment] building withheld GT, metrics and immutable baseline"
activate_env dream_det
FINALIZE_ARGS=(
  python tools/simulated_world_model_experiment.py finalize
  --episode-dir "$SIM_EPISODE_DIR"
)
if [[ "$SKIP_SCENE_GRAPH" -eq 0 ]]; then
  FINALIZE_ARGS+=(--build-baseline)
fi
"${FINALIZE_ARGS[@]}" 2>&1 | tee "$SIM_LOG_DIR/finalize.log"

echo "[sim-experiment] complete: $SIM_EPISODE_DIR"
echo "[sim-experiment] summary: $SIM_EVAL_DIR/experiment_summary.json"
