#!/usr/bin/env bash
set -eo pipefail

# Complete real-G1 read-only operation chain:
# D435i RGB-D -> FoundationPose -> map-frame ObjectTwinState ->
# G1 + map + table + Coke cans in OmniGibson and Rerun.
# This script creates no Unitree command publisher.

set +u
source /opt/ros/humble/setup.bash

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
FP_PYTHON="${FP_PYTHON:-/home/fq/miniforge3/envs/foundationpose/bin/python}"
G1_SSH="${G1_SSH:-g1-dream}"
G1_IP="${G1_IP:-192.168.0.240}"
: "${DREAM_HOST_IP:?Set DREAM_HOST_IP to the host address reachable from G1}"
: "${ROBOT_CAMERA_CONFIG:?Set ROBOT_CAMERA_CONFIG to the G1 base_T_camera calibration YAML}"
TARGET_CONFIG="${TARGET_CONFIG:-}"
FOUNDATIONPOSE_DYNAMIC_TARGET_DIR="${FOUNDATIONPOSE_DYNAMIC_TARGET_DIR:-}"
FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS="${FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS:-32}"
FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME="${FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME:-3}"
if [[ -z "$TARGET_CONFIG" && -z "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" ]]; then
  echo "Set TARGET_CONFIG or FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" >&2
  exit 2
fi

RELAY_PORT="${RGBD_RELAY_PORT:-56120}"
CONTROL_PORT="${RGBD_CONTROL_PORT:-56121}"
FANOUT_ENDPOINT="${RGBD_FANOUT_ENDPOINT:-tcp://127.0.0.1:56122}"
STATE_ENDPOINT="${FOUNDATIONPOSE_STATE_ENDPOINT:-tcp://127.0.0.1:56123}"
ESTIMATE_ENDPOINT="${FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT:-tcp://127.0.0.1:56124}"
FOUNDATIONPOSE_HEALTH_ENDPOINT="${FOUNDATIONPOSE_HEALTH_ENDPOINT:-tcp://127.0.0.1:56128}"
ENABLE_ATTACHMENT_TRACKER="${ENABLE_ATTACHMENT_TRACKER:-1}"
ENABLE_DYNAMIC_DEPTH_FILTER="${ENABLE_DYNAMIC_DEPTH_FILTER:-0}"
TRACKED_STATE_ENDPOINT="${TRACKED_STATE_ENDPOINT:-tcp://127.0.0.1:56125}"
MANIPULATION_BIND_ENDPOINT="${MANIPULATION_BIND_ENDPOINT:-tcp://0.0.0.0:56126}"
ATTACHMENT_EVENT_ENDPOINT="${ATTACHMENT_EVENT_ENDPOINT:-tcp://0.0.0.0:56127}"
FK_PORT="${G1_FK_PORT:-56031}"
SIM_MAP_CALIBRATION_PATH="${SIM_MAP_CALIBRATION:-}"
LIVE_MAP_SESSION_CONTRACT="${LIVE_MAP_SESSION_CONTRACT:-}"
if [[ -n "$LIVE_MAP_SESSION_CONTRACT" ]]; then
  SIM_MAP_CALIBRATION_PATH="${SIM_MAP_CALIBRATION_PATH:-$LIVE_MAP_SESSION_CONTRACT}"
  NAVIGATION_POSE_TOPIC="$($DREAM_PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["navigation_pose_topic"])' "$LIVE_MAP_SESSION_CONTRACT")"
else
  SIM_MAP_CALIBRATION_PATH="${SIM_MAP_CALIBRATION_PATH:-$ROOT/configs/twin/sim_map_calibration.diagnostic_identity.json}"
  NAVIGATION_POSE_TOPIC="${ODOM_TOPIC:-/dog_odom}"
fi
DEPTH_RECOVERY_SUPPORT_SURFACE="${DEPTH_RECOVERY_SUPPORT_SURFACE:-}"
OPERATION_TIMEOUT_SEC="${OPERATION_TIMEOUT_SEC:-3600}"
RGBD_OPERATION_FPS="${RGBD_OPERATION_FPS:-10}"
RGBD_OPERATION_WIDTH="${RGBD_OPERATION_WIDTH:-640}"
RGBD_OPERATION_HEIGHT="${RGBD_OPERATION_HEIGHT:-360}"
RGBD_OPERATION_JPEG_QUALITY="${RGBD_OPERATION_JPEG_QUALITY:-80}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_active_object_twin_$STAMP}"

for path in "$ROBOT_CAMERA_CONFIG" "$SIM_MAP_CALIBRATION_PATH"; do
  if [[ ! -f "$path" ]]; then
    echo "required input not found: $path" >&2
    exit 2
  fi
done
if (( FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS < 1 || FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS > 32 )); then
  echo "FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS must remain within [1, 32]" >&2
  exit 2
fi
if (( FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME < 1 || FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME > FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS )); then
  echo "FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME must remain within [1, FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS]" >&2
  exit 2
fi
if [[ -n "$TARGET_CONFIG" ]]; then
  if [[ ! -f "$TARGET_CONFIG" ]]; then
    echo "required input not found: $TARGET_CONFIG" >&2
    exit 2
  fi
  TARGET_COUNT="$($DREAM_PYTHON - "$TARGET_CONFIG" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
targets = payload.get("targets") if isinstance(payload, dict) else None
if not isinstance(targets, list) or not 1 <= len(targets) <= 32:
    raise SystemExit("TARGET_CONFIG must contain between one and 32 targets")
print(len(targets))
PY
)"
else
  TARGET_COUNT=0
fi
if [[ -n "$DEPTH_RECOVERY_SUPPORT_SURFACE" && ! -f "$DEPTH_RECOVERY_SUPPORT_SURFACE" && "${ALLOW_PENDING_ONLINE_SUPPORT_SURFACE:-0}" != 1 ]]; then
  echo "depth-recovery support surface not found: $DEPTH_RECOVERY_SUPPORT_SURFACE" >&2
  exit 2
fi
if [[ -e "$OUT" ]]; then
  echo "refusing existing output directory: $OUT" >&2
  exit 2
fi
mkdir -p "$OUT/rgbd_frames" "$OUT/foundationpose"

receiver_pid=""
profile_pid=""
pose_tf_pid=""
attachment_pid=""
remote_pid=""
remote_camera_pidfile=""
twin_pid=""
depth_filter_pid=""
state_gate_pid=""
rgbd_viewer_pid=""
relay_ready=0
stop_remote_camera_session() {
  [[ -n "$remote_camera_pidfile" ]] || return 0
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$G1_SSH" \
    bash -s -- "$remote_camera_pidfile" <<'REMOTE_STOP' || true
set -u
pidfile="$1"
[[ -s "$pidfile" ]] || exit 0
pid="$(cat "$pidfile" 2>/dev/null || true)"
[[ "$pid" =~ ^[0-9]+$ ]] || exit 0
[[ -r "/proc/$pid/cmdline" ]] || { rm -f -- "$pidfile"; exit 0; }
command_line="$(tr '\0' ' ' < "/proc/$pid/cmdline")"
case "$command_line" in
  *run_g1_highres_rgbd_operation_20260805.sh*|*run_g1_highres_rgbd_relay.sh*)
    kill -TERM "$pid" 2>/dev/null || true
    ;;
  *)
    echo "refusing to stop pid $pid from unexpected command: $command_line" >&2
    exit 3
    ;;
esac
for _wait in $(seq 1 100); do
  kill -0 "$pid" 2>/dev/null || break
  sleep 0.1
done
if kill -0 "$pid" 2>/dev/null; then
  echo "RGB-D session pid $pid did not stop within 10 seconds" >&2
  exit 4
fi
rm -f -- "$pidfile"
REMOTE_STOP
}
cleanup() {
  trap - EXIT INT TERM
  if [[ "$relay_ready" == 1 ]]; then
    "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" stop --host "$G1_IP" --port "$CONTROL_PORT" >/dev/null 2>&1 || true
    "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" shutdown --host "$G1_IP" --port "$CONTROL_PORT" >/dev/null 2>&1 || true
  fi
  # The SSH client can exit before an NX-side RealSense retry finishes.  Stop
  # the exact session by its unique remote pidfile so no read-only camera
  # process survives a failed host-side readiness gate.
  stop_remote_camera_session
  for pid in "$twin_pid" "$rgbd_viewer_pid" "$depth_filter_pid" "$state_gate_pid" "$attachment_pid" "$profile_pid" "$pose_tf_pid" "$receiver_pid" "$remote_pid"; do
    [[ -n "$pid" ]] && kill -INT "$pid" 2>/dev/null || true
  done
  for pid in "$twin_pid" "$rgbd_viewer_pid" "$depth_filter_pid" "$state_gate_pid" "$attachment_pid" "$profile_pid" "$pose_tf_pid" "$receiver_pid" "$remote_pid"; do
    [[ -n "$pid" ]] && wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

receiver_args=(
  --bind "$DREAM_HOST_IP" --port "$RELAY_PORT"
  --publish-prefix /g1_relay_operation --operation-publish-prefix /g1_operation
  --compressed-zmq-bind-endpoint "$FANOUT_ENDPOINT"
  --queue-size "${RGBD_RECEIVER_QUEUE_SIZE:-2}"
  --qos-reliability best_effort --qos-depth 1
)
if [[ "${SAVE_RGBD_FRAMES:-1}" == 1 ]]; then
  receiver_args+=(
    --save-latest-dir "$OUT/rgbd_frames"
    --save-recent-count "${RGBD_RECENT_FRAME_COUNT:-64}"
  )
elif [[ "${SAVE_RGBD_FRAMES:-1}" != 0 ]]; then
  echo "SAVE_RGBD_FRAMES must be 0 or 1" >&2
  exit 2
fi
"$DREAM_PYTHON" "$ROOT/tools/g1_rgbd_compressed_receiver.py" \
  "${receiver_args[@]}" > "$OUT/rgbd_receiver.log" 2>&1 &
receiver_pid=$!

if [[ "${ENABLE_RGBD_VIEWER:-1}" == 1 ]]; then
  rgbd_viewer_args=(
    --subscribe-endpoint "$FANOUT_ENDPOINT" \
    --report "$OUT/rgbd_viewer_report.json" \
  )
  if [[ -n "${VLM_VISUALIZATION_PATH:-}" ]]; then
    rgbd_viewer_args+=(--vlm-overlay-path "$VLM_VISUALIZATION_PATH")
  fi
  if [[ -n "${DEMO_STATUS_FILE:-}" ]]; then
    rgbd_viewer_args+=(--demo-status-file "$DEMO_STATUS_FILE")
  fi
  "$DREAM_PYTHON" "$ROOT/tools/run_g1_rgbd_fanout_viewer.py" \
    "${rgbd_viewer_args[@]}" > "$OUT/rgbd_viewer.log" 2>&1 &
  rgbd_viewer_pid=$!
elif [[ "${ENABLE_RGBD_VIEWER:-1}" != 0 ]]; then
  echo "ENABLE_RGBD_VIEWER must be 0 or 1" >&2
  exit 2
fi

ENABLE_RGBD_POSE_TF_BRIDGE="${ENABLE_RGBD_POSE_TF_BRIDGE:-${ENABLE_NVBLOX_CAMERA_TF_BRIDGE:-0}}"
if [[ "$ENABLE_RGBD_POSE_TF_BRIDGE" != 0 && "$ENABLE_RGBD_POSE_TF_BRIDGE" != 1 ]]; then
  echo "ENABLE_RGBD_POSE_TF_BRIDGE must be 0 or 1" >&2
  exit 2
fi
if [[ -n "${NVBLOX_MESH_ENDPOINT:-}" || "$ENABLE_RGBD_POSE_TF_BRIDGE" == 1 ]]; then
  pose_tf_args=(
    --frame-subscribe-endpoint "$FANOUT_ENDPOINT"
    --robot-camera-config "$ROBOT_CAMERA_CONFIG"
    --source g1_d435i_tcp_read_only
    --require-live
    --output-dir "$OUT/pose_tf"
  )
  if [[ -n "$LIVE_MAP_SESSION_CONTRACT" ]]; then
    pose_tf_args+=(--live-map-session-contract "$LIVE_MAP_SESSION_CONTRACT")
  else
    pose_tf_args+=(--map-reference-alignment "${MAP_REFERENCE_ALIGNMENT:?Legacy nvblox camera TF requires MAP_REFERENCE_ALIGNMENT}")
  fi
  if [[ "${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-0}" == 1 ]]; then
    pose_tf_args+=(--allow-unvalidated-camera-extrinsic)
  fi
  if [[ "${ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT:-0}" == 1 ]]; then
    pose_tf_args+=(--allow-diagnostic-map-reference-alignment)
  fi
  if [[ "${ENABLE_GROUND_CONSISTENCY_GATE:-1}" == 1 ]]; then
    pose_tf_args+=(
      --ground-consistency-gate
      --ground-gate-required-passes "${GROUND_GATE_REQUIRED_PASSES:-5}"
      --ground-gate-maximum-frames "${GROUND_GATE_MAXIMUM_FRAMES:-20}"
      --ground-gate-maximum-tilt-deg "${GROUND_GATE_MAXIMUM_TILT_DEG:-3.0}"
      --ground-gate-maximum-rms-m "${GROUND_GATE_MAXIMUM_RMS_M:-0.03}"
      --ground-gate-expected-z-m "${GROUND_GATE_EXPECTED_Z_M:-0.0}"
      --ground-gate-maximum-height-error-m "${GROUND_GATE_MAXIMUM_HEIGHT_ERROR_M:-0.15}"
    )
  elif [[ "${ENABLE_GROUND_CONSISTENCY_GATE:-1}" != 0 ]]; then
    echo "ENABLE_GROUND_CONSISTENCY_GATE must be 0 or 1" >&2
    exit 2
  fi
  "$DREAM_PYTHON" "$ROOT/tools/run_g1_rgbd_pose_tf_bridge.py" \
    "${pose_tf_args[@]}" > "$OUT/pose_tf.log" 2>&1 &
  pose_tf_pid=$!
fi

if [[ "$ENABLE_ATTACHMENT_TRACKER" == 1 ]]; then
  attachment_args=(
    --input-state-endpoint "$STATE_ENDPOINT"
    --manipulation-endpoint "$MANIPULATION_BIND_ENDPOINT"
    --manipulation-transport pull
    --output-state-endpoint "$TRACKED_STATE_ENDPOINT"
    --output-event-endpoint "$ATTACHMENT_EVENT_ENDPOINT"
    --fk-subscribe-endpoint "tcp://127.0.0.1:$FK_PORT"
    --sim-map-calibration "$SIM_MAP_CALIBRATION_PATH"
    --fk-max-age-sec "${ATTACHMENT_FK_MAX_AGE_SEC:-0.5}"
    --output-dir "$OUT/attachment"
  )
  if [[ "${REQUIRE_G1_FK_FOR_ATTACHMENT:-1}" == 1 ]]; then
    attachment_args+=(--require-fk)
    if [[ "${REQUIRE_LIVE_G1:-1}" == 1 ]]; then
      attachment_args+=(--require-live-fk)
    fi
  elif [[ "${REQUIRE_G1_FK_FOR_ATTACHMENT:-1}" != 0 ]]; then
    echo "REQUIRE_G1_FK_FOR_ATTACHMENT must be 0 or 1" >&2
    exit 2
  fi
  "$DREAM_PYTHON" "$ROOT/tools/run_attachment_tracker.py" \
    "${attachment_args[@]}" > "$OUT/attachment.log" 2>&1 &
  attachment_pid=$!
  # An explicitly configured diagnostic proxy (for example the P6 packet-loss
  # injector) may sit between the attachment output and the display.  The
  # default remains the direct production path.
  DISPLAY_STATE_ENDPOINT="${OBJECT_DISPLAY_STATE_ENDPOINT:-$TRACKED_STATE_ENDPOINT}"
else
  DISPLAY_STATE_ENDPOINT="${OBJECT_DISPLAY_STATE_ENDPOINT:-$STATE_ENDPOINT}"
fi

# Agent runs can keep the camera/FoundationPose warm while making actual
# OmniGibson object updates session-scoped.  Missing or inactive control state
# fails closed: the last trusted object pose remains displayed.
if [[ -n "${OBJECT_SYNC_GATE_FILE:-}" ]]; then
  ungated_display_endpoint="$DISPLAY_STATE_ENDPOINT"
  gated_display_endpoint="${OBJECT_SYNC_GATE_ENDPOINT:-tcp://127.0.0.1:56129}"
  "$DREAM_PYTHON" "$ROOT/tools/run_object_state_session_gate.py" \
    --input-endpoint "$ungated_display_endpoint" \
    --output-endpoint "$gated_display_endpoint" \
    --control-file "$OBJECT_SYNC_GATE_FILE" \
    --report "$OUT/object_state_session_gate.json" \
    > "$OUT/object_state_session_gate.log" 2>&1 &
  state_gate_pid=$!
  DISPLAY_STATE_ENDPOINT="$gated_display_endpoint"
fi

profile_args=(
  --frame-subscribe-endpoint "$FANOUT_ENDPOINT"
  --estimate-bind-endpoint "$ESTIMATE_ENDPOINT"
  --state-bind-endpoint "$STATE_ENDPOINT"
  --health-bind-endpoint "$FOUNDATIONPOSE_HEALTH_ENDPOINT"
  --output-dir "$OUT/foundationpose"
  --robot-camera-config "$ROBOT_CAMERA_CONFIG"
  --runtime-camera-config "$OUT/pose_tf/effective_camera_config.yaml"
  --idle-timeout-sec 60
  --expected-width "$RGBD_OPERATION_WIDTH"
  --expected-height "$RGBD_OPERATION_HEIGHT"
  --registration-iterations "${FOUNDATIONPOSE_REGISTRATION_ITERATIONS:-4}"
  --tracking-iterations "${FOUNDATIONPOSE_TRACKING_ITERATIONS:-2}"
  --maximum-targets-per-frame "$FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME"
  --state-maximum-sensor-age-ms "${FOUNDATIONPOSE_STATE_MAXIMUM_SENSOR_AGE_MS:-500}"
  --state-maximum-linear-speed-mps "${FOUNDATIONPOSE_STATE_MAXIMUM_LINEAR_SPEED_MPS:-1.5}"
  --state-maximum-angular-speed-deg-s "${FOUNDATIONPOSE_STATE_MAXIMUM_ANGULAR_SPEED_DEG_S:-360}"
  --state-translation-slack-m "${FOUNDATIONPOSE_STATE_TRANSLATION_SLACK_M:-0.05}"
  --state-angular-slack-deg "${FOUNDATIONPOSE_STATE_ANGULAR_SLACK_DEG:-20}"
  --state-maximum-direct-gap-sec "${FOUNDATIONPOSE_STATE_MAXIMUM_DIRECT_GAP_SEC:-0.5}"
  --state-jump-confirmation-frames "${FOUNDATIONPOSE_STATE_JUMP_CONFIRMATION_FRAMES:-3}"
  --state-reacquire-translation-m "${FOUNDATIONPOSE_STATE_REACQUIRE_TRANSLATION_M:-0.15}"
  --state-reacquire-angular-deg "${FOUNDATIONPOSE_STATE_REACQUIRE_ANGULAR_DEG:-35}"
  --state-symmetry-equivalence "${FOUNDATIONPOSE_STATE_SYMMETRY_EQUIVALENCE:-none}"
  --state-minimum-distinct-object-separation-m "${FOUNDATIONPOSE_STATE_MINIMUM_DISTINCT_OBJECT_SEPARATION_M:-0.0}"
  --state-maximum-upright-tilt-deg "${FOUNDATIONPOSE_STATE_MAXIMUM_UPRIGHT_TILT_DEG:-0.0}"
  --maximum-camera-depth-residual-m "${FOUNDATIONPOSE_MAXIMUM_CAMERA_DEPTH_RESIDUAL_M:-0.10}"
  --camera-depth-validation-patch-radius-px "${FOUNDATIONPOSE_CAMERA_DEPTH_PATCH_RADIUS_PX:-8}"
)
if [[ "${FOUNDATIONPOSE_STATE_DISABLE_DISCONTINUOUS_REACQUISITION:-0}" == 1 ]]; then
  profile_args+=(--state-disable-discontinuous-reacquisition)
elif [[ "${FOUNDATIONPOSE_STATE_DISABLE_DISCONTINUOUS_REACQUISITION:-0}" != 0 ]]; then
  echo "FOUNDATIONPOSE_STATE_DISABLE_DISCONTINUOUS_REACQUISITION must be 0 or 1" >&2
  exit 2
fi
if [[ "${ENABLE_RED_COKE_MASK_RECOVERY:-0}" == 1 ]]; then
  profile_args+=(
    --enable-red-coke-mask-recovery
    --color-recovery-confirmation-frames "${COLOR_RECOVERY_CONFIRMATION_FRAMES:-3}"
    --color-recovery-maximum-association-px "${COLOR_RECOVERY_MAXIMUM_ASSOCIATION_PX:-180}"
    --color-tracking-maximum-association-px "${COLOR_TRACKING_MAXIMUM_ASSOCIATION_PX:-70}"
    --minimum-red-mask-axis-ratio "${MINIMUM_RED_MASK_AXIS_RATIO:-1.6}"
    --minimum-red-mask-pixels "${MINIMUM_RED_MASK_PIXELS:-500}"
    --current-red-bootstrap-confirmation-frames "${CURRENT_RED_BOOTSTRAP_CONFIRMATION_FRAMES:-3}"
    --current-red-bootstrap-minimum-separation-px "${CURRENT_RED_BOOTSTRAP_MINIMUM_SEPARATION_PX:-80}"
    --current-red-bootstrap-maximum-centroid-jitter-px "${CURRENT_RED_BOOTSTRAP_MAXIMUM_CENTROID_JITTER_PX:-25}"
  )
elif [[ "${ENABLE_RED_COKE_MASK_RECOVERY:-0}" != 0 ]]; then
  echo "ENABLE_RED_COKE_MASK_RECOVERY must be 0 or 1" >&2
  exit 2
fi
if [[ "${FOUNDATIONPOSE_CURRENT_RED_BOOTSTRAP:-0}" == 1 ]]; then
  profile_args+=(--bootstrap-current-red-instances)
elif [[ "${FOUNDATIONPOSE_CURRENT_RED_BOOTSTRAP:-0}" != 0 ]]; then
  echo "FOUNDATIONPOSE_CURRENT_RED_BOOTSTRAP must be 0 or 1" >&2
  exit 2
fi
if [[ "${FOUNDATIONPOSE_BOOTSTRAP_LEVEL_CAMERA_FROM_RED_AXES:-0}" == 1 ]]; then
  profile_args+=(--bootstrap-level-camera-from-red-axes)
elif [[ "${FOUNDATIONPOSE_BOOTSTRAP_LEVEL_CAMERA_FROM_RED_AXES:-0}" != 0 ]]; then
  echo "FOUNDATIONPOSE_BOOTSTRAP_LEVEL_CAMERA_FROM_RED_AXES must be 0 or 1" >&2
  exit 2
fi
if [[ -n "${FOUNDATIONPOSE_BOOTSTRAP_OBJECT_ORIGIN_SUPPORT_Z_M:-}" ]]; then
  profile_args+=(
    --bootstrap-object-origin-support-z-m "${FOUNDATIONPOSE_BOOTSTRAP_OBJECT_ORIGIN_SUPPORT_Z_M}"
    --bootstrap-object-origin-maximum-correction-m "${FOUNDATIONPOSE_BOOTSTRAP_OBJECT_ORIGIN_MAXIMUM_CORRECTION_M:-0.12}"
  )
fi
if [[ -n "${FOUNDATIONPOSE_SUPPORT_CONTACT_SURFACE_Z_M:-}" ]]; then
  : "${FOUNDATIONPOSE_SUPPORT_CONTACT_CENTER_X_M:?Set support contact center X}"
  : "${FOUNDATIONPOSE_SUPPORT_CONTACT_CENTER_Y_M:?Set support contact center Y}"
  : "${FOUNDATIONPOSE_SUPPORT_CONTACT_RADIUS_M:?Set support contact radius}"
  profile_args+=(
    --support-contact-surface-z-m "$FOUNDATIONPOSE_SUPPORT_CONTACT_SURFACE_Z_M"
    --support-contact-center-xy-m "$FOUNDATIONPOSE_SUPPORT_CONTACT_CENTER_X_M" "$FOUNDATIONPOSE_SUPPORT_CONTACT_CENTER_Y_M"
    --support-contact-radius-m "$FOUNDATIONPOSE_SUPPORT_CONTACT_RADIUS_M"
    --support-contact-confirmation-frames "${FOUNDATIONPOSE_SUPPORT_CONTACT_CONFIRMATION_FRAMES:-3}"
    --support-contact-acquire-tolerance-m "${FOUNDATIONPOSE_SUPPORT_CONTACT_ACQUIRE_TOLERANCE_M:-0.04}"
    --support-contact-release-height-m "${FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_HEIGHT_M:-0.06}"
    --support-contact-release-rise-m "${FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_RISE_M:-0.012}"
  )
fi
if [[ "${FOUNDATIONPOSE_STATIC_BASE_LOCAL_MAP:-0}" == 1 ]]; then
  profile_args+=(--static-base-local-map-frame)
elif [[ "${FOUNDATIONPOSE_STATIC_BASE_LOCAL_MAP:-0}" != 0 ]]; then
  echo "FOUNDATIONPOSE_STATIC_BASE_LOCAL_MAP must be 0 or 1" >&2
  exit 2
fi
if [[ "${FOUNDATIONPOSE_ANCHOR_REFERENCE_TO_FIRST_POSE:-0}" == 1 ]]; then
  profile_args+=(--anchor-reference-to-first-pose)
elif [[ "${FOUNDATIONPOSE_ANCHOR_REFERENCE_TO_FIRST_POSE:-0}" != 0 ]]; then
  echo "FOUNDATIONPOSE_ANCHOR_REFERENCE_TO_FIRST_POSE must be 0 or 1" >&2
  exit 2
fi
if [[ "${FOUNDATIONPOSE_ANCHOR_REFERENCE_PLANAR_ONLY:-0}" == 1 ]]; then
  profile_args+=(--anchor-reference-planar-only)
elif [[ "${FOUNDATIONPOSE_ANCHOR_REFERENCE_PLANAR_ONLY:-0}" != 0 ]]; then
  echo "FOUNDATIONPOSE_ANCHOR_REFERENCE_PLANAR_ONLY must be 0 or 1" >&2
  exit 2
fi
profile_args+=(
  --tracking-overlay-every-frames "${FOUNDATIONPOSE_TRACKING_OVERLAY_EVERY_FRAMES:-2}"
)
if [[ "${FOUNDATIONPOSE_RUN_LOCAL_RGBD_VISUAL_ODOMETRY:-0}" == 1 ]]; then
  profile_args+=(--run-local-rgbd-visual-odometry)
elif [[ "${FOUNDATIONPOSE_RUN_LOCAL_RGBD_VISUAL_ODOMETRY:-0}" != 0 ]]; then
  echo "FOUNDATIONPOSE_RUN_LOCAL_RGBD_VISUAL_ODOMETRY must be 0 or 1" >&2
  exit 2
fi
if [[ -n "$TARGET_CONFIG" ]]; then
  profile_args+=(--target-config "$TARGET_CONFIG")
fi
if [[ -n "${FOUNDATIONPOSE_PARENT_ID_OVERRIDE:-}" ]]; then
  profile_args+=(--parent-id-override "$FOUNDATIONPOSE_PARENT_ID_OVERRIDE")
fi
if [[ -n "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" ]]; then
  profile_args+=(
    --dynamic-target-dir "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR"
    --maximum-dynamic-targets "$FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS"
  )
fi
if [[ -n "$LIVE_MAP_SESSION_CONTRACT" ]]; then
  profile_args+=(--live-map-session-contract "$LIVE_MAP_SESSION_CONTRACT")
elif [[ -n "${MAP_REFERENCE_ALIGNMENT:-}" ]]; then
  profile_args+=(--map-reference-alignment "$MAP_REFERENCE_ALIGNMENT")
fi
if [[ "${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-0}" == 1 ]]; then
  profile_args+=(--allow-unvalidated-camera-extrinsic)
fi
if [[ "${ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT:-0}" == 1 ]]; then
  profile_args+=(--allow-diagnostic-map-reference-alignment)
fi
if [[ -n "$DEPTH_RECOVERY_SUPPORT_SURFACE" ]]; then
  profile_args+=(
    --depth-recovery-support-surface "$DEPTH_RECOVERY_SUPPORT_SURFACE"
    --reinitialize-gate-m "${DEPTH_REINITIALIZE_GATE_M:-0.12}"
    --recovery-registration-iterations "${RECOVERY_REGISTRATION_ITERATIONS:-2}"
    --maximum-recovery-association-m "${MAXIMUM_RECOVERY_ASSOCIATION_M:-0.55}"
    --maximum-recovered-pose-centroid-residual-m "${MAXIMUM_RECOVERED_POSE_CENTROID_RESIDUAL_M:-0.16}"
    --maximum-recovery-proposal-area-ratio "${MAXIMUM_RECOVERY_PROPOSAL_AREA_RATIO:-0.08}"
    --maximum-recovery-proposal-width-ratio "${MAXIMUM_RECOVERY_PROPOSAL_WIDTH_RATIO:-0.30}"
    --maximum-recovery-proposal-height-ratio "${MAXIMUM_RECOVERY_PROPOSAL_HEIGHT_RATIO:-0.55}"
    --maximum-recovery-proposal-world-span-m "${MAXIMUM_RECOVERY_PROPOSAL_WORLD_SPAN_M:-0.24}"
    --reinitialize-confirmation-frames "${RECOVERY_REINITIALIZE_CONFIRMATION_FRAMES:-3}"
  )
  if [[ "${CLAMP_BOTTOM_ORIGIN_TO_SUPPORT:-0}" == 1 ]]; then
    profile_args+=(--clamp-bottom-origin-to-support)
  elif [[ "${CLAMP_BOTTOM_ORIGIN_TO_SUPPORT:-0}" != 0 ]]; then
    echo "CLAMP_BOTTOM_ORIGIN_TO_SUPPORT must be 0 or 1" >&2
    exit 2
  fi
  if [[ "${SNAP_BOTTOM_ORIGIN_TO_SUPPORT:-0}" == 1 ]]; then
    profile_args+=(--snap-bottom-origin-to-support)
  elif [[ "${SNAP_BOTTOM_ORIGIN_TO_SUPPORT:-0}" != 0 ]]; then
    echo "SNAP_BOTTOM_ORIGIN_TO_SUPPORT must be 0 or 1" >&2
    exit 2
  fi
  if [[ "${ENABLE_FOUNDATIONPOSE_DEPTH_RECOVERY:-1}" == 0 ]]; then
    profile_args+=(--disable-depth-recovery)
  elif [[ "${ENABLE_FOUNDATIONPOSE_DEPTH_RECOVERY:-1}" != 1 ]]; then
    echo "ENABLE_FOUNDATIONPOSE_DEPTH_RECOVERY must be 0 or 1" >&2
    exit 2
  fi
  if [[ "${HUMAN_HAND_OBJECT_MOTION:-0}" == 1 ]]; then
    profile_args+=(
      --human-hand-object-motion
      --hold-tracked-pose-on-recovery-rejection
    )
  elif [[ "${HUMAN_HAND_OBJECT_MOTION:-0}" != 0 ]]; then
    echo "HUMAN_HAND_OBJECT_MOTION must be 0 or 1" >&2
    exit 2
  fi
  if [[ "${STATIC_SUPPORTED_OBJECTS:-0}" == 1 ]]; then
    profile_args+=(
      --static-supported-objects
      --hold-tracked-pose-on-recovery-rejection
    )
  elif [[ "${STATIC_SUPPORTED_OBJECTS:-0}" != 0 ]]; then
    echo "STATIC_SUPPORTED_OBJECTS must be 0 or 1" >&2
    exit 2
  fi
  if [[ "${ALLOW_ONLINE_SUPPORT_SURFACE:-0}" == 1 ]]; then
    profile_args+=(
      --allow-online-support-surface
      --support-surface-reload-sec "${SUPPORT_SURFACE_RELOAD_SEC:-1.0}"
    )
  elif [[ "${ALLOW_ONLINE_SUPPORT_SURFACE:-0}" != 0 ]]; then
    echo "ALLOW_ONLINE_SUPPORT_SURFACE must be 0 or 1" >&2
    exit 2
  fi
  if [[ "${FOUNDATIONPOSE_SUPPORT_CONTACT_FROM_ONLINE_SURFACE:-0}" == 1 ]]; then
    profile_args+=(
      --support-contact-from-online-surface
      --support-contact-confirmation-frames "${FOUNDATIONPOSE_SUPPORT_CONTACT_CONFIRMATION_FRAMES:-3}"
      --support-contact-acquire-tolerance-m "${FOUNDATIONPOSE_SUPPORT_CONTACT_ACQUIRE_TOLERANCE_M:-0.04}"
      --support-contact-release-height-m "${FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_HEIGHT_M:-0.06}"
      --support-contact-release-rise-m "${FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_RISE_M:-0.012}"
    )
  elif [[ "${FOUNDATIONPOSE_SUPPORT_CONTACT_FROM_ONLINE_SURFACE:-0}" != 0 ]]; then
    echo "FOUNDATIONPOSE_SUPPORT_CONTACT_FROM_ONLINE_SURFACE must be 0 or 1" >&2
    exit 2
  fi
  if [[ "${ALLOW_DIAGNOSTIC_SUPPORT_SURFACE:-0}" == 1 ]]; then
    profile_args+=(--allow-diagnostic-support-surface)
  elif [[ "${ALLOW_DIAGNOSTIC_SUPPORT_SURFACE:-0}" != 0 ]]; then
    echo "ALLOW_DIAGNOSTIC_SUPPORT_SURFACE must be 0 or 1" >&2
    exit 2
  fi
fi
CUDA_HOME=/usr/local/cuda-12.1 "$FP_PYTHON" "$ROOT/tools/run_g1_foundationpose_operation_service.py" \
  "${profile_args[@]}" > "$OUT/foundationpose.log" 2>&1 &
profile_pid=$!

if ! "$DREAM_PYTHON" "$ROOT/tools/wait_for_zmq_health.py" \
    --endpoint "$FOUNDATIONPOSE_HEALTH_ENDPOINT" \
    --timeout-sec "${FOUNDATIONPOSE_STARTUP_TIMEOUT_SEC:-180}" \
    --process-pid "$profile_pid" > "$OUT/foundationpose_health.json"; then
  echo "FoundationPose did not become ready; see $OUT/foundationpose.log" >&2
  tail -n 80 "$OUT/foundationpose.log" >&2 || true
  exit 4
fi

if [[ "$ENABLE_DYNAMIC_DEPTH_FILTER" == 1 ]]; then
  "$DREAM_PYTHON" "$ROOT/tools/run_dynamic_object_depth_filter.py" \
    --frame-subscribe-endpoint "$FANOUT_ENDPOINT" \
    --estimate-subscribe-endpoint "$ESTIMATE_ENDPOINT" \
    --target-config "$TARGET_CONFIG" \
    --publish-prefix "${DYNAMIC_DEPTH_FILTER_PREFIX:-/g1_nvblox_filtered}" \
    --output-dir "$OUT/dynamic_depth_filter" \
    --dilation-px "${DYNAMIC_DEPTH_FILTER_DILATION_PX:-5}" \
    --maximum-mask-ratio "${DYNAMIC_DEPTH_FILTER_MAXIMUM_MASK_RATIO:-0.35}" \
    > "$OUT/dynamic_depth_filter.log" 2>&1 &
  depth_filter_pid=$!
elif [[ "$ENABLE_DYNAMIC_DEPTH_FILTER" != 0 ]]; then
  echo "ENABLE_DYNAMIC_DEPTH_FILTER must be 0 or 1" >&2
  exit 2
fi

remote_camera_pidfile="/tmp/g1_dream_rgbd_sessions/active_object_${STAMP}_$$.pid"
ssh "$G1_SSH" \
  "SESSION_PIDFILE=$remote_camera_pidfile DREAM_HOST_IP=$DREAM_HOST_IP ODOM_TOPIC=${RGBD_SENDER_ODOM_TOPIC:-$NAVIGATION_POSE_TOPIC} STREAM_PROFILE_MODE=operation_10hz RGBD_RELAY_PORT=$RELAY_PORT RGBD_CAPTURE_CONTROL_PORT=$CONTROL_PORT SENDER_SCRIPT=/home/dev/g1_rgbd_compressed_sender_operation_20260805.py OPERATION_TIMEOUT_SEC=$OPERATION_TIMEOUT_SEC bash /home/dev/run_g1_highres_rgbd_operation_20260805.sh" \
  > "$OUT/g1_camera_sender.log" 2>&1 &
remote_pid=$!

ready=0
for _attempt in $(seq 1 60); do
  if "$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" status --host "$G1_IP" --port "$CONTROL_PORT" > "$OUT/control_status.json" 2>/dev/null; then
    ready=1
    break
  fi
  if ! kill -0 "$remote_pid" 2>/dev/null; then
    break
  fi
  sleep 0.5
done
if [[ "$ready" != 1 ]]; then
  echo "G1 RGB-D control endpoint did not become ready; see $OUT/g1_camera_sender.log" >&2
  exit 4
fi
relay_ready=1

export OBJECT_ESTIMATE_ENDPOINT="$DISPLAY_STATE_ENDPOINT"
export OBJECT_ASSET_REGISTRY="${OBJECT_ASSET_REGISTRY:-$ROOT/configs/twin/assets.coke_can_demo.json}"
if [[ -n "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" ]]; then
  export OBJECT_POOL_SIZE="${OBJECT_POOL_SIZE:-$FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS}"
else
  export OBJECT_POOL_SIZE="${OBJECT_POOL_SIZE:-$TARGET_COUNT}"
fi
if (( OBJECT_POOL_SIZE < TARGET_COUNT || OBJECT_POOL_SIZE < 1 || OBJECT_POOL_SIZE > 32 )); then
  echo "OBJECT_POOL_SIZE must cover the configured/dynamic target capacity and remain <= 32" >&2
  exit 2
fi
if [[ -n "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" ]] \
    && (( OBJECT_POOL_SIZE < FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS )); then
  echo "OBJECT_POOL_SIZE must cover FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS" >&2
  exit 2
fi
RUN_OUT="$OUT"
export OUT="$RUN_OUT/twin"
bash "$ROOT/tools/run_g1_active_scene_twin.sh" > "$RUN_OUT/twin_launcher.log" 2>&1 &
twin_pid=$!
# The scene-twin child inherited its dedicated OUT value at fork.  Restore the
# active-object root for the remaining RGB-D/pose readiness artifacts so the
# parent orchestrator and this launcher's own gates observe the same paths.
export OUT="$RUN_OUT"

fk_ready=0
for _attempt in $(seq 1 120); do
  if ! kill -0 "$twin_pid" 2>/dev/null; then
    echo "twin exited before opening FK endpoint; see $RUN_OUT/twin_launcher.log" >&2
    exit 5
  fi
  if "$DREAM_PYTHON" -c 'import socket,sys; s=socket.create_connection(("127.0.0.1",int(sys.argv[1])),0.25); s.close()' "$FK_PORT" 2>/dev/null; then
    fk_ready=1
    break
  fi
  sleep 0.5
done
if [[ "$fk_ready" != 1 ]]; then
  echo "timed out waiting for the G1/OmniGibson mirror" >&2
  exit 5
fi

sleep 1
"$DREAM_PYTHON" "$ROOT/tools/control_g1_rgbd_stream.py" start \
  --host "$G1_IP" --port "$CONTROL_PORT" \
  --fps "$RGBD_OPERATION_FPS" \
  --width "$RGBD_OPERATION_WIDTH" --height "$RGBD_OPERATION_HEIGHT" \
  --jpeg-quality "$RGBD_OPERATION_JPEG_QUALITY" \
  --timeout-sec "$OPERATION_TIMEOUT_SEC" > "$OUT/control_start.json"

# A live pose file is written only after RGB header time, navigation
# map_T_base, frame ids and the RGB-D ground gate all agree.  Opening this gate
# before declaring the stack ready catches clock/frame problems immediately
# instead of waiting for the end-of-run acceptance report.
if [[ -n "$pose_tf_pid" ]]; then
  pose_ready=0
  for _attempt in $(seq 1 "${POSE_TF_READY_ATTEMPTS:-120}"); do
    for critical_pid in "$receiver_pid" "$profile_pid" "$remote_pid" "$twin_pid" "$pose_tf_pid"; do
      if [[ -n "$critical_pid" ]] && ! kill -0 "$critical_pid" 2>/dev/null; then
        echo "A critical RGB-D/pose/twin process exited before pose readiness" >&2
        tail -n 80 "$OUT/pose_tf.log" >&2 || true
        tail -n 80 "$OUT/foundationpose.log" >&2 || true
        exit 6
      fi
    done
    if [[ -s "$OUT/pose_tf/poses.jsonl" ]] \
        && (( $(wc -l < "$OUT/pose_tf/poses.jsonl") >= 1 )); then
      pose_ready=1
      break
    fi
    sleep 0.5
  done
  if [[ "$pose_ready" != 1 ]]; then
    echo "No validated timestamp-matched map_T_camera was published within the readiness window" >&2
    tail -n 80 "$OUT/pose_tf/errors.jsonl" >&2 || true
    tail -n 80 "$OUT/pose_tf/ground_consistency.jsonl" >&2 || true
    exit 6
  fi
fi

echo "Real-G1 object twin is running. Ctrl-C performs a clean read-only shutdown."
echo "Output: $RUN_OUT"
if [[ "$ENABLE_ATTACHMENT_TRACKER" == 1 ]]; then
  echo "Confirmed grasp/release input: $MANIPULATION_BIND_ENDPOINT (controller PUSH -> tracker PULL)"
  echo "Carried pose authority: verified G1 FK tcp://127.0.0.1:$FK_PORT (HAND_POSE matrix is not required)"
  echo "Attachment audit events: $ATTACHMENT_EVENT_ENDPOINT"
fi
while kill -0 "$twin_pid" 2>/dev/null; do
  if [[ -n "$pose_tf_pid" ]] && ! kill -0 "$pose_tf_pid" 2>/dev/null; then
    set +e
    wait "$pose_tf_pid"
    pose_tf_rc=$?
    set -e
    pose_tf_pid=""
    echo "G1 RGB-D map-pose bridge exited with status $pose_tf_rc; object synchronization stopped fail-closed" >&2
    tail -n 80 "$RUN_OUT/pose_tf.log" >&2 || true
    exit 6
  fi
  for critical_name_pid in \
      "RGB-D receiver:$receiver_pid" \
      "FoundationPose:$profile_pid" \
      "G1 RGB-D sender:$remote_pid" \
      "object attachment/state relay:$attachment_pid" \
      "object state session gate:$state_gate_pid" \
      "dynamic depth filter:$depth_filter_pid"; do
    critical_name="${critical_name_pid%%:*}"
    critical_pid="${critical_name_pid#*:}"
    if [[ -n "$critical_pid" ]] && ! kill -0 "$critical_pid" 2>/dev/null; then
      echo "$critical_name exited while the twin was active; stopping fail-closed" >&2
      exit 6
    fi
  done
  sleep 0.5
done
wait "$twin_pid"
twin_pid=""
