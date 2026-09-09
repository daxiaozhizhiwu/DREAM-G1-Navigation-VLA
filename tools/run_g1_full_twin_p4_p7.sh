#!/usr/bin/env bash
set -eo pipefail

# One RGB-D transport fans out to FoundationPose and official Isaac ROS nvblox.
# G1 state, odometry and camera access are read-only; this launcher contains no
# Unitree motion command publisher. Grasp/release are confirmation events only.

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
CONTAINER="${NVBLOX_CONTAINER:-dream_nvblox_runtime}"
: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to the host address reachable from G1}"
: "${ROBOT_CAMERA_CONFIG:?Set ROBOT_CAMERA_CONFIG to the G1 D435i calibration}"
: "${LIVE_MAP_SESSION_CONTRACT:?Set LIVE_MAP_SESSION_CONTRACT to the generated map-authoritative session contract}"
TARGET_CONFIG="${TARGET_CONFIG:-}"
FOUNDATIONPOSE_DYNAMIC_TARGET_DIR="${FOUNDATIONPOSE_DYNAMIC_TARGET_DIR:-}"
if [[ -z "$TARGET_CONFIG" && -z "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" ]]; then
  echo "Set TARGET_CONFIG or FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" >&2
  exit 2
fi
export SIM_MAP_CALIBRATION="${SIM_MAP_CALIBRATION:-$LIVE_MAP_SESSION_CONTRACT}"
if [[ -n "${MAP_REFERENCE_ALIGNMENT:-}" ]]; then
  echo "MAP_REFERENCE_ALIGNMENT is forbidden when navigation map_T_base is authoritative" >&2
  exit 2
fi
SUPPORT_SURFACE_MODE="${SUPPORT_SURFACE_MODE:-vision}"
if [[ "$SUPPORT_SURFACE_MODE" != vision && "$SUPPORT_SURFACE_MODE" != surveyed ]]; then
  echo "SUPPORT_SURFACE_MODE must be vision or surveyed" >&2
  exit 2
fi
if [[ "$SUPPORT_SURFACE_MODE" == surveyed && -z "${DEPTH_RECOVERY_SUPPORT_SURFACE:-}" ]]; then
  echo "surveyed support mode requires DEPTH_RECOVERY_SUPPORT_SURFACE" >&2
  exit 2
fi
if [[ "$SUPPORT_SURFACE_MODE" == vision ]]; then
  : "${DEPTH_RECOVERY_SUPPORT_SURFACE:?vision support mode requires the online service output path}"
  export ALLOW_PENDING_ONLINE_SUPPORT_SURFACE=1
  export ALLOW_ONLINE_SUPPORT_SURFACE=1
fi
if [[ "${FORMAL_ACCEPTANCE:-0}" == 1 ]]; then
  if [[ "${REQUIRE_TWIN_ACCEPTANCE:-1}" != 1 ]]; then
    echo "FORMAL_ACCEPTANCE requires REQUIRE_TWIN_ACCEPTANCE=1" >&2
    exit 2
  fi
  for diagnostic_flag in \
    ALLOW_UNVALIDATED_CAMERA_EXTRINSIC \
    ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT \
    ALLOW_DIAGNOSTIC_SUPPORT_SURFACE; do
    if [[ "${!diagnostic_flag:-0}" != 0 ]]; then
      echo "FORMAL_ACCEPTANCE forbids $diagnostic_flag=${!diagnostic_flag}" >&2
      exit 2
    fi
  done
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_full_twin_p4_p7_$STAMP}"
for path in "$ROBOT_CAMERA_CONFIG" "$LIVE_MAP_SESSION_CONTRACT"; do
  if [[ ! -f "$path" ]]; then
    echo "required input not found: $path" >&2
    exit 2
  fi
done
if [[ -e "$OUT" ]]; then
  echo "refusing existing output directory: $OUT" >&2
  exit 2
fi
case "$(realpath -m "$OUT")" in
  "$(realpath "$ROOT")"/*) ;;
  *)
    echo "OUT must be below $ROOT so the pinned nvblox container can write reports" >&2
    exit 2
    ;;
esac
if ! docker inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "nvblox container not found: $CONTAINER" >&2
  exit 3
fi
if [[ "$(docker inspect "$CONTAINER" --format '{{.State.Running}}')" != true ]]; then
  echo "nvblox container is not running: $CONTAINER" >&2
  exit 3
fi
MESH_BIND_ENDPOINT="${NVBLOX_MESH_BIND_ENDPOINT:-tcp://0.0.0.0:56050}"
MESH_CONNECT_ENDPOINT="${NVBLOX_MESH_ENDPOINT:-tcp://127.0.0.1:56050}"
MESH_PORT="${MESH_BIND_ENDPOINT##*:}"
if [[ ! "$MESH_PORT" =~ ^[0-9]+$ ]]; then
  echo "cannot parse NVBLOX_MESH_BIND_ENDPOINT port: $MESH_BIND_ENDPOINT" >&2
  exit 2
fi
if ss -ltn | awk '{print $4}' | grep -Eq "(^|:)${MESH_PORT}$"; then
  echo "tcp port $MESH_PORT is already in use; refusing a duplicate mesh stream" >&2
  exit 3
fi
active_nvblox="$(docker exec "$CONTAINER" bash -lc \
  "ps -eo stat=,args= | awk '\$1 !~ /^Z/ && /\/nvblox_node( |$)/ {print}'" 2>/dev/null || true)"
if [[ -n "$active_nvblox" ]]; then
  echo "a non-zombie nvblox node is already running in $CONTAINER" >&2
  echo "$active_nvblox" >&2
  exit 3
fi

mkdir -p "$OUT/nvblox"
RUN_OUT="$OUT"
RELATIVE_OUT="${OUT#"$ROOT"/}"
CONTAINER_OUT="/workspaces/isaac_ros-dev/DREAM/$RELATIVE_OUT"
RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
ENABLE_DYNAMIC_DEPTH_FILTER="${ENABLE_DYNAMIC_DEPTH_FILTER:-1}"
if [[ -n "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" ]]; then
  ENABLE_DYNAMIC_DEPTH_FILTER=0
fi
if [[ "$ENABLE_DYNAMIC_DEPTH_FILTER" == 1 ]]; then
  G1_RGB_TOPIC="${G1_RGB_TOPIC:-/g1_nvblox_filtered/color/image_raw}"
  G1_DEPTH_TOPIC="${G1_DEPTH_TOPIC:-/g1_nvblox_filtered/depth/image_rect_raw}"
  G1_CAMERA_INFO_TOPIC="${G1_CAMERA_INFO_TOPIC:-/g1_nvblox_filtered/color/camera_info}"
  G1_DEPTH_CAMERA_INFO_TOPIC="${G1_DEPTH_CAMERA_INFO_TOPIC:-/g1_nvblox_filtered/depth/camera_info}"
elif [[ "$ENABLE_DYNAMIC_DEPTH_FILTER" == 0 ]]; then
  G1_RGB_TOPIC="${G1_RGB_TOPIC:-/g1_operation/color/image_raw}"
  G1_DEPTH_TOPIC="${G1_DEPTH_TOPIC:-/g1_operation/depth/image_rect_raw}"
  G1_CAMERA_INFO_TOPIC="${G1_CAMERA_INFO_TOPIC:-/g1_operation/color/camera_info}"
  G1_DEPTH_CAMERA_INFO_TOPIC="${G1_DEPTH_CAMERA_INFO_TOPIC:-/g1_operation/depth/camera_info}"
else
  echo "ENABLE_DYNAMIC_DEPTH_FILTER must be 0 or 1" >&2
  exit 2
fi
export ENABLE_DYNAMIC_DEPTH_FILTER

preflight_args=(
  --robot-camera-config "$ROBOT_CAMERA_CONFIG"
  --live-map-session-contract "$LIVE_MAP_SESSION_CONTRACT"
  --nvblox-container "$CONTAINER"
  --output "$OUT/preflight_readiness.json"
  --require-config-ready
)
if [[ -n "$TARGET_CONFIG" ]]; then
  if [[ ! -f "$TARGET_CONFIG" ]]; then
    echo "required input not found: $TARGET_CONFIG" >&2
    exit 2
  fi
  preflight_args+=(--target-config "$TARGET_CONFIG")
else
  preflight_args+=(--allow-deferred-target-bootstrap)
fi
if [[ "${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-0}" == 1 ]]; then
  preflight_args+=(--allow-unvalidated-camera-extrinsic)
fi
if [[ "$SUPPORT_SURFACE_MODE" == surveyed \
      && -n "${DEPTH_RECOVERY_SUPPORT_SURFACE:-}" \
      && -f "$DEPTH_RECOVERY_SUPPORT_SURFACE" ]]; then
  preflight_args+=(
    --depth-recovery-support-surface "$DEPTH_RECOVERY_SUPPORT_SURFACE"
  )
elif [[ "$SUPPORT_SURFACE_MODE" == vision ]]; then
  echo "Online visual support surface is pending and will be hot-loaded after table discovery."
fi
if ! "$DREAM_PYTHON" "$ROOT/tools/check_g1_mainline_readiness.py" \
    "${preflight_args[@]}" >"$OUT/preflight_readiness.log" 2>&1; then
  echo "live configuration preflight failed before any G1 stream was started" >&2
  echo "see $OUT/preflight_readiness.json and $OUT/preflight_readiness.log" >&2
  exit 3
fi

nvblox_client_pid=""
mesh_client_pid=""
active_pid=""
recorder_pid=""
fault_pid=""

container_has_live_process() {
  local kind="$1"
  if [[ "$kind" == mesh ]]; then
    docker exec "$CONTAINER" bash -lc \
      "ps -eo stat=,args= | awk '\$1 !~ /^Z/ && /python3 tools\/run_nvblox_mesh_stream.py( |$)/ {found=1} END {exit !found}'" \
      >/dev/null 2>&1
  else
    docker exec "$CONTAINER" bash -lc \
      "ps -eo stat=,comm= | awk '\$1 !~ /^Z/ && \$2 == \"nvblox_node\" {found=1} END {exit !found}'" \
      >/dev/null 2>&1
  fi
}

stop_container_process() {
  local kind="$1"
  local signal pattern
  if [[ "$kind" == mesh ]]; then
    pattern="-f '^python3 tools/run_nvblox_mesh_stream.py'"
  else
    pattern="-x nvblox_node"
  fi
  for signal in INT TERM KILL; do
    docker exec "$CONTAINER" bash -lc \
      "pkill -$signal $pattern 2>/dev/null || true" >/dev/null 2>&1 || true
    for _attempt in $(seq 1 80); do
      if ! container_has_live_process "$kind"; then
        return 0
      fi
      sleep 0.25
    done
  done
  return 0
}

wait_pid_bounded() {
  local pid="$1"
  local attempts="${2:-80}"
  if [[ -z "$pid" ]]; then
    return 0
  fi
  for _attempt in $(seq 1 "$attempts"); do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return 0
    fi
    sleep 0.25
  done
  kill -TERM "$pid" 2>/dev/null || true
  sleep 0.5
  kill -KILL "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

cleanup() {
  trap - EXIT INT TERM HUP
  for pid in "$recorder_pid" "$active_pid" "$fault_pid" "$mesh_client_pid" "$nvblox_client_pid"; do
    if [[ -n "$pid" ]]; then kill -INT "$pid" 2>/dev/null || true; fi
  done
  # docker exec clients do not reliably forward SIGINT to their process in the
  # container.  Stop the real producers explicitly so the mesh report is
  # flushed before their local clients are reaped.
  stop_container_process mesh
  stop_container_process nvblox
  for pid in "$recorder_pid" "$active_pid" "$fault_pid" "$mesh_client_pid" "$nvblox_client_pid"; do
    wait_pid_bounded "$pid"
  done
}
trap cleanup EXIT INT TERM HUP

docker exec \
  -e RMW_IMPLEMENTATION="$RMW_IMPLEMENTATION" \
  -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" \
  -e NVBLOX_GLOBAL_FRAME="${NVBLOX_GLOBAL_FRAME:-map}" \
  -e NVBLOX_VOXEL_SIZE_M="${NVBLOX_VOXEL_SIZE_M:-0.05}" \
  -e G1_RGB_TOPIC="$G1_RGB_TOPIC" \
  -e G1_DEPTH_TOPIC="$G1_DEPTH_TOPIC" \
  -e G1_CAMERA_INFO_TOPIC="$G1_CAMERA_INFO_TOPIC" \
  -e G1_DEPTH_CAMERA_INFO_TOPIC="$G1_DEPTH_CAMERA_INFO_TOPIC" \
  "$CONTAINER" bash -lc \
  'cd /workspaces/isaac_ros-dev/DREAM && exec bash deploy/nvblox/run_g1_nvblox_node.sh rgbd' \
  >"$OUT/nvblox/node.log" 2>&1 &
nvblox_client_pid=$!

service_ready=0
for _attempt in $(seq 1 120); do
  if docker exec \
      -e RMW_IMPLEMENTATION="$RMW_IMPLEMENTATION" \
      -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" \
      "$CONTAINER" bash -lc \
      'source /opt/ros/humble/setup.bash && source /workspaces/isaac_ros-dev/install/setup.bash && ros2 service type /nvblox_node/save_ply' \
      >/dev/null 2>&1; then
    service_ready=1
    break
  fi
  if ! kill -0 "$nvblox_client_pid" 2>/dev/null; then
    echo "nvblox exited during startup" >&2
    tail -n 80 "$OUT/nvblox/node.log" >&2 || true
    exit 4
  fi
  sleep 0.5
done
if [[ "$service_ready" != 1 ]]; then
  echo "nvblox services did not become ready within 60 seconds" >&2
  exit 4
fi

docker exec \
  -e RMW_IMPLEMENTATION="$RMW_IMPLEMENTATION" \
  -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" \
  "$CONTAINER" bash -lc \
  "source /opt/ros/humble/setup.bash && \
   source /workspaces/isaac_ros-dev/install/setup.bash && \
   cd /workspaces/isaac_ros-dev/DREAM && \
   exec python3 tools/run_nvblox_mesh_stream.py \
     --mesh-topic /nvblox_node/mesh \
     --bind-endpoint '$MESH_BIND_ENDPOINT' \
     --source live_ros --require-live \
     --full-snapshot-period-sec '${NVBLOX_FULL_SNAPSHOT_PERIOD_SEC:-0}' \
     --coalesce-period-sec '${NVBLOX_COALESCE_PERIOD_SEC:-0.15}' \
     --maximum-blocks-per-message '${NVBLOX_MAXIMUM_BLOCKS_PER_MESSAGE:-64}' \
     --output-dir '$CONTAINER_OUT/nvblox/mesh_stream'" \
  >"$OUT/nvblox/mesh_stream.log" 2>&1 &
mesh_client_pid=$!

if [[ "${RECORD_SCREEN:-0}" == 1 ]]; then
  VIDEO_PATH="${VIDEO_PATH:-$OUT/g1_full_twin_desktop.mp4}"
else
  VIDEO_PATH="${VIDEO_PATH:-}"
fi

export OUT="$RUN_OUT/active_object"
export NVBLOX_MESH_ENDPOINT="$MESH_CONNECT_ENDPOINT"
export ENABLE_NVBLOX_CAMERA_TF_BRIDGE=1
# Operational fixed-map review may intentionally show the immutable reviewed
# semantic preview beside the live nvblox mesh. Preserve an explicit caller
# choice; the default full-twin mode still uses only nvblox.
export USE_POINTCLOUD_FALLBACK="${USE_POINTCLOUD_FALLBACK:-0}"
export REQUIRE_LIVE_G1="${REQUIRE_LIVE_G1:-1}"
export REQUIRE_LIVE_NVBLOX="${REQUIRE_LIVE_NVBLOX:-1}"
export REQUIRE_G1_FK_FOR_ATTACHMENT="${REQUIRE_G1_FK_FOR_ATTACHMENT:-1}"
export NVBLOX_MAX_UPDATES_PER_LOOP="${NVBLOX_MAX_UPDATES_PER_LOOP:-1}"
export OBJECT_MAX_UPDATES_PER_LOOP="${OBJECT_MAX_UPDATES_PER_LOOP:-3}"
export VIEWER_RENDER_HZ="${VIEWER_RENDER_HZ:-15}"
export ENABLE_RGBD_VIEWER="${ENABLE_RGBD_VIEWER:-1}"
if [[ "${ENABLE_FAULT_INJECTION:-0}" == 1 ]]; then
  export TRACKED_STATE_ENDPOINT="${TRACKED_STATE_ENDPOINT:-tcp://127.0.0.1:56125}"
  export OBJECT_DISPLAY_STATE_ENDPOINT="${FAULT_OUTPUT_ENDPOINT:-tcp://127.0.0.1:56129}"
  fault_args=(
    --input-endpoint "$TRACKED_STATE_ENDPOINT"
    --output-endpoint "${FAULT_BIND_ENDPOINT:-tcp://0.0.0.0:56129}"
    --output-dir "$RUN_OUT/fault"
    --diagnostic-only
    --drop-every-n "${FAULT_DROP_EVERY_N:-10}"
    --blackout-start-sec "${FAULT_BLACKOUT_START_SEC:-5}"
    --blackout-duration-sec "${FAULT_BLACKOUT_DURATION_SEC:-2}"
    --fixed-delay-ms "${FAULT_FIXED_DELAY_MS:-0}"
  )
  if [[ -n "${FAULT_BLACKOUT_OBJECT_ID:-}" ]]; then
    fault_args+=(--blackout-object-id "$FAULT_BLACKOUT_OBJECT_ID")
  fi
  "$DREAM_PYTHON" "$ROOT/tools/run_object_state_fault_proxy.py" \
    "${fault_args[@]}" >"$RUN_OUT/fault_proxy.log" 2>&1 &
  fault_pid=$!
fi
bash "$ROOT/tools/run_g1_active_object_twin.sh" >"$RUN_OUT/active_object_launcher.log" 2>&1 &
active_pid=$!
if [[ "${RECORD_SCREEN:-0}" == 1 ]]; then
  if [[ "${ARRANGE_WINDOWS:-1}" == 1 ]]; then
    "$DREAM_PYTHON" "$ROOT/tools/arrange_twin_windows.py" \
      --timeout-sec "${WINDOW_STARTUP_TIMEOUT_SEC:-300}" \
      >"$RUN_OUT/window_layout.log" 2>&1
  elif [[ "${ARRANGE_WINDOWS:-1}" != 0 ]]; then
    echo "ARRANGE_WINDOWS must be 0 or 1" >&2
    exit 2
  fi
  recorder_codec_args=(-c:v libx264 -preset ultrafast -crf 23)
  # Avoid grep -q under pipefail: its early exit SIGPIPEs ffmpeg and makes a
  # present NVENC encoder look absent.
  if ffmpeg -hide_banner -encoders 2>/dev/null | grep 'h264_nvenc' >/dev/null; then
    recorder_codec_args=(-c:v h264_nvenc -preset p4 -tune ll -rc vbr -cq 25 -b:v 0)
  fi
  ffmpeg -y -nostdin -f x11grab -draw_mouse 0 \
    -framerate "${VIDEO_FPS:-20}" \
    -video_size "${VIDEO_SIZE:-1920x1080}" -i "${DISPLAY:-:0.0}+0,0" \
    "${recorder_codec_args[@]}" -pix_fmt yuv420p \
    -movflags +frag_keyframe+empty_moov+default_base_moof "$VIDEO_PATH" \
    >"$OUT/screen_record.log" 2>&1 &
  recorder_pid=$!
fi
set +e
wait "$active_pid"
active_rc=$?
set -e
active_pid=""

if [[ -n "$fault_pid" ]]; then
  kill -INT "$fault_pid" 2>/dev/null || true
  wait "$fault_pid" 2>/dev/null || true
  fault_pid=""
  "$DREAM_PYTHON" "$ROOT/tools/evaluate_object_fault_recovery.py" \
    --fault-events "$RUN_OUT/fault/events.jsonl" \
    --omnigibson-object-states \
      "$RUN_OUT/active_object/twin/live/omnigibson/object_states.jsonl" \
    --output "$RUN_OUT/fault/downstream_recovery_report.json" || true
fi

if [[ -n "$recorder_pid" ]]; then
  kill -INT "$recorder_pid" 2>/dev/null || true
  wait "$recorder_pid" 2>/dev/null || true
  recorder_pid=""
fi

if [[ "$active_rc" -ne 0 ]]; then
  echo "active G1/object twin exited with status $active_rc" >&2
  echo "see $RUN_OUT/active_object_launcher.log" >&2
  exit "$active_rc"
fi

for artifact in ply timings rates; do
  case "$artifact" in
    ply) service=save_ply; type=nvblox_msgs/srv/FilePath; filename=online_reconstruction_mesh.ply ;;
    timings) service=save_timings; type=nvblox_msgs/srv/FilePath; filename=online_timings.txt ;;
    rates) service=save_rates; type=nvblox_msgs/srv/FilePath; filename=online_rates.txt ;;
  esac
  timeout --signal=TERM --kill-after=5s "${NVBLOX_SAVE_TIMEOUT_SEC:-20}s" docker exec \
    -e RMW_IMPLEMENTATION="$RMW_IMPLEMENTATION" \
    -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" \
    "$CONTAINER" bash -lc \
    "source /opt/ros/humble/setup.bash && source /workspaces/isaac_ros-dev/install/setup.bash && \
     timeout --signal=TERM --kill-after=2s '${NVBLOX_SAVE_TIMEOUT_SEC:-20}s' \
       ros2 service call /nvblox_node/$service $type \"{file_path: '$CONTAINER_OUT/nvblox/$filename'}\"" \
    >"$RUN_OUT/nvblox/save_$artifact.log" 2>&1 || true
done

stop_container_process mesh
wait_pid_bounded "$mesh_client_pid"
mesh_client_pid=""
stop_container_process nvblox
wait_pid_bounded "$nvblox_client_pid"
nvblox_client_pid=""

finalizer_args=(
  --omnigibson-report "$RUN_OUT/active_object/twin/live/omnigibson/report.json"
  --rerun-report "$RUN_OUT/active_object/twin/live/rerun/report.json"
  --foundationpose-report "$RUN_OUT/active_object/foundationpose/report.json"
  --pose-tf-report "$RUN_OUT/active_object/pose_tf/report.json"
  --attachment-report "$RUN_OUT/active_object/attachment/report.json"
  --mesh-stream-report "$RUN_OUT/nvblox/mesh_stream/report.json"
  --require-nvblox
  --output "$RUN_OUT/acceptance_report.json"
  --min-g1-apply-hz "${MIN_G1_APPLY_HZ:-20}"
  --min-object-hz "${MIN_OBJECT_HZ:-1}"
  --min-mesh-hz "${MIN_MESH_HZ:-3}"
  --min-render-fps "${MIN_RENDER_FPS:-10}"
  --max-object-bridge-p95-ms "${MAX_OBJECT_BRIDGE_P95_MS:-100}"
  --max-mesh-bridge-p95-ms "${MAX_MESH_BRIDGE_P95_MS:-500}"
  --max-pose-tf-rejection-ratio "${MAX_POSE_TF_REJECTION_RATIO:-0}"
)
if [[ "$ENABLE_DYNAMIC_DEPTH_FILTER" == 1 ]]; then
  finalizer_args+=(
    --dynamic-depth-filter-report "$RUN_OUT/active_object/dynamic_depth_filter/report.json"
    --require-dynamic-depth-filter
  )
fi
if [[ -n "${PRE_SCAN_SNAPSHOT:-}" || -n "${POST_SCAN_SNAPSHOT:-}" ]]; then
  : "${PRE_SCAN_SNAPSHOT:?Both PRE_SCAN_SNAPSHOT and POST_SCAN_SNAPSHOT are required}"
  : "${POST_SCAN_SNAPSHOT:?Both PRE_SCAN_SNAPSHOT and POST_SCAN_SNAPSHOT are required}"
  "$DREAM_PYTHON" "$ROOT/tools/diff_scene_twin_snapshots.py" \
    --previous "$PRE_SCAN_SNAPSHOT" --current "$POST_SCAN_SNAPSHOT" \
    --output "$RUN_OUT/pre_post_events.jsonl" \
    --report "$RUN_OUT/pre_post_diff_report.json"
  finalizer_args+=(
    --scene-diff-report "$RUN_OUT/pre_post_diff_report.json"
    --require-scene-diff
  )
fi
if [[ "${REQUIRE_MANIPULATION_ACCEPTANCE:-1}" == 1 ]]; then
  finalizer_args+=(--require-manipulation)
fi
if [[ "${ENABLE_FAULT_INJECTION:-0}" == 1 ]]; then
  finalizer_args+=(
    --fault-report "$RUN_OUT/fault/report.json"
    --fault-recovery-report "$RUN_OUT/fault/downstream_recovery_report.json"
    --require-fault
  )
fi
if [[ "${FORMAL_ACCEPTANCE:-0}" == 1 ]]; then
  finalizer_args+=(--formal --require-pose-accuracy)
  finalizer_args+=(--pose-accuracy-report "${POSE_ACCURACY_REPORT:?FORMAL_ACCEPTANCE requires POSE_ACCURACY_REPORT}")
fi
if [[ -n "$VIDEO_PATH" ]]; then
  finalizer_args+=(--video "$VIDEO_PATH" --require-video)
fi
set +e
"$DREAM_PYTHON" "$ROOT/tools/finalize_g1_full_twin_run.py" \
  "${finalizer_args[@]}"
acceptance_rc=$?
set -e

echo "P4-P7 run finished: $RUN_OUT"
echo "Acceptance report: $RUN_OUT/acceptance_report.json"
echo "A FAIL report is expected when no confirmed grasp/release, surveyed calibration, or independent pose truth was supplied."
if [[ "$acceptance_rc" -ne 0 && "${REQUIRE_TWIN_ACCEPTANCE:-1}" != 1 ]]; then
  echo "Operational session completed; target-level acceptance was not required."
  exit 0
fi
exit "$acceptance_rc"
