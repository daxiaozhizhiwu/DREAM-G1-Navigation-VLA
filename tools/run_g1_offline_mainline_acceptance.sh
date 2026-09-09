#!/usr/bin/env bash
set -euo pipefail

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
DREAM_DET_PYTHON="${DREAM_DET_PYTHON:-/home/fq/miniforge3/envs/dream_det/bin/python}"
ISAACSIM_PYTHON="${ISAACSIM_PYTHON:-/home/fq/miniforge3/envs/isaacsim51/bin/python}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="$ROOT/debug/g1_offline_mainline_acceptance_${RUN_ID}"
SEMANTIC_CONFIG="$ROOT/configs/simulation/restaurant_brunch_full_pipeline.yaml"
SIM_CAMERA_CONFIG="$ROOT/configs/twin/g1_camera_extrinsic.simulation_identity.yaml"
SIM_SUPPORT_SURFACE="$ROOT/configs/twin/coke_demo_support_surface.simulation.json"
REGRESSION_MODE="full"
RECORD_VIDEO=1
VISUAL=0
RERUN_CONNECT_URL="${DREAM_RERUN_CONNECT_URL:-}"
RERUN_APPLICATION_ID="${DREAM_RERUN_APPLICATION_ID:-DREAM_G1_integrated_mission}"
RERUN_RECORDING_ID="${DREAM_RERUN_RECORDING_ID:-}"

usage() {
  cat <<'EOF'
Usage: bash tools/run_g1_offline_mainline_acceptance.sh [options]

Options:
  --output-root PATH       New output directory.
  --quick                  Quick pytest + 160-frame semantic smoke profile.
  --no-video               Do not record the three-window twin video.
  --visual                 Show OmniGibson during active perception.
  --rerun-connect-url URL  Publish all visual stages into one existing Rerun server.
  --rerun-application-id ID
                           Shared application ID for the mission recording.
  --rerun-recording-id ID  Shared stable recording ID for the mission recording.
  -h, --help               Show this message.

This is the G1-powered-off acceptance path. It runs workstation regression,
sensor-only semantic mapping / lidar navigation / scene-graph construction,
one-frame Coke bootstrap with GroundingDINO+SAM2, production FoundationPose,
official nvblox, mock-G1 joint transport, OmniGibson and Rerun. Simulator truth
is isolated from algorithms and read only by post-run evaluators.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --quick)
      REGRESSION_MODE="quick"
      SEMANTIC_CONFIG="$ROOT/configs/simulation/restaurant_brunch_fine_inspection_smoke.yaml"
      shift
      ;;
    --no-video) RECORD_VIDEO=0; shift ;;
    --visual) VISUAL=1; shift ;;
    --rerun-connect-url) RERUN_CONNECT_URL="$2"; VISUAL=1; shift 2 ;;
    --rerun-application-id) RERUN_APPLICATION_ID="$2"; shift 2 ;;
    --rerun-recording-id) RERUN_RECORDING_ID="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[offline-mainline] unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -n "$RERUN_CONNECT_URL" && -z "$RERUN_RECORDING_ID" ]]; then
  echo "[offline-mainline] shared Rerun requires --rerun-recording-id" >&2
  exit 2
fi

cd "$ROOT"
OUTPUT_ROOT="$(realpath -m "$OUTPUT_ROOT")"
if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "[offline-mainline] refusing existing output: $OUTPUT_ROOT" >&2
  exit 2
fi
mkdir -p "$OUTPUT_ROOT"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
# Calling an environment's python executable directly does not run its conda
# activation hooks.  Make the OmniGibson asset root explicit for every Isaac
# subprocess in this multi-stage runner; otherwise the second simulator launch
# falls back to BEHAVIOR-1K/datasets and reports robot asset version `None`.
export OMNIGIBSON_DATA_PATH="${OMNIGIBSON_DATA_PATH:-/home/fq/omnigibson_data}"
OG_ROBOT_ASSET_VERSION="$OMNIGIBSON_DATA_PATH/omnigibson-robot-assets/VERSION"
if [[ ! -s "$OG_ROBOT_ASSET_VERSION" ]]; then
  echo "[offline-mainline] missing OmniGibson robot asset version: $OG_ROBOT_ASSET_VERSION" >&2
  exit 3
fi
for required_fixture in "$SEMANTIC_CONFIG" "$SIM_CAMERA_CONFIG" "$SIM_SUPPORT_SURFACE"; do
  if [[ ! -s "$required_fixture" ]]; then
    echo "[offline-mainline] missing offline fixture: $required_fixture" >&2
    exit 3
  fi
done

log_mission_phase() {
  local phase="$1"
  shift
  if [[ -z "$RERUN_CONNECT_URL" ]]; then
    return 0
  fi
  "$DREAM_PYTHON" tools/log_g1_integrated_mission_phase.py \
    --connect-url "$RERUN_CONNECT_URL" \
    --application-id "$RERUN_APPLICATION_ID" \
    --recording-id "$RERUN_RECORDING_ID" \
    --phase "$phase" "$@"
}

echo "[offline-mainline] 1/6 workstation regression ($REGRESSION_MODE)"
if [[ "$REGRESSION_MODE" == "quick" ]]; then
  bash tools/run_g1_offline_regression.sh --quick \
    2>&1 | tee "$OUTPUT_ROOT/regression.log"
else
  bash tools/run_g1_offline_regression.sh \
    2>&1 | tee "$OUTPUT_ROOT/regression.log"
fi

echo "[offline-mainline] 2/6 active-perception semantic world model"
SEMANTIC_EPISODE_ID="g1_offline_acceptance_${RUN_ID}"
SEMANTIC_ARGS=(
  bash tools/run_simulated_world_model_experiment.sh
  --config "$SEMANTIC_CONFIG"
  --episode-id "$SEMANTIC_EPISODE_ID"
  --prepare-inspections
)
if [[ "$VISUAL" -eq 1 ]]; then
  SEMANTIC_ARGS+=(--show-sim --open-rerun)
fi
if [[ -n "$RERUN_CONNECT_URL" ]]; then
  SEMANTIC_ARGS+=(
    --rerun-connect-url "$RERUN_CONNECT_URL"
    --rerun-application-id "$RERUN_APPLICATION_ID"
    --rerun-recording-id "$RERUN_RECORDING_ID"
  )
fi
log_mission_phase mapping_start
"${SEMANTIC_ARGS[@]}" 2>&1 | tee "$OUTPUT_ROOT/semantic_world_model.log"
# shellcheck disable=SC1091
source /tmp/dream_sim_last_episode.env
SEMANTIC_EPISODE="$SIM_EPISODE_DIR"
if [[ "$(basename "$SEMANTIC_EPISODE")" != "$SEMANTIC_EPISODE_ID" ]]; then
  echo "[offline-mainline] episode handoff was overwritten: $SEMANTIC_EPISODE" >&2
  exit 3
fi
log_mission_phase mapping_complete --semantic-episode "$SEMANTIC_EPISODE"

echo "[offline-mainline] 3/6 current-frame Coke bootstrap (no pose/identity oracle)"
log_mission_phase bootstrap_start
BOOTSTRAP_SOURCE="$OUTPUT_ROOT/bootstrap_source"
"$ISAACSIM_PYTHON" tools/run_identical_bottle_rgbd_source.py \
  --frame-bind-endpoint tcp://127.0.0.1:61200 \
  --ground-truth-bind-endpoint tcp://127.0.0.1:61201 \
  --output-dir "$BOOTSTRAP_SOURCE" \
  --rate-hz 8 \
  --image-width 640 \
  --image-height 360 \
  --pre-sequence-hold-sec 48 \
  --post-hold-sec 0 \
  --scene-profile room_scan \
  --asset-profile coke_can_v1 \
  --visual-usd "$ROOT/assets/twin/coke_can_v1/visual/coke_can_v1.usda" \
  --max-frames 380 \
  2>&1 | tee "$OUTPUT_ROOT/bootstrap_source.log"

BOOTSTRAP_DIR="$OUTPUT_ROOT/coke_bootstrap"
"$DREAM_PYTHON" tools/prepare_g1_coke_targets_from_latest_frame.py \
  --receiver-dir "$BOOTSTRAP_SOURCE" \
  --output-dir "$BOOTSTRAP_DIR" \
  2>&1 | tee "$OUTPUT_ROOT/coke_bootstrap.log"
log_mission_phase bootstrap_complete --bootstrap-dir "$BOOTSTRAP_DIR"
if [[ -n "$RERUN_CONNECT_URL" ]]; then
  # Keep the sensor-derived RGB/depth/mask result visible long enough for the
  # integrated recorder; this is a display hold and does not affect inference.
  sleep 10
fi

echo "[offline-mainline] 4/6 production-shaped object twin"
TWIN_DIR="$OUTPUT_ROOT/object_twin"
TWIN_ARGS=(
  "$DREAM_PYTHON" tools/run_full_scene_object_twin_demo.py
  --output-dir "$TWIN_DIR"
  --environment-mode online_nvblox
  --scene-profile room_scan
  --rate-hz 8
  --image-width 640
  --image-height 360
  --foundationpose-target-config "$BOOTSTRAP_DIR/g1_coke_targets.json"
  --robot-camera-config "$SIM_CAMERA_CONFIG"
  --depth-recovery-support-surface "$SIM_SUPPORT_SURFACE"
  --recovery-registration-iterations 2
  --base-port 62000
)
if [[ -n "$RERUN_CONNECT_URL" ]]; then
  log_mission_phase operation_start
  TWIN_ARGS+=(
    --rerun-connect-url "$RERUN_CONNECT_URL"
    --rerun-application-id "$RERUN_APPLICATION_ID"
    --rerun-recording-id "$RERUN_RECORDING_ID"
    --rerun-entity-prefix mission/operation
  )
fi
if [[ "$RECORD_VIDEO" -eq 0 ]]; then
  TWIN_ARGS+=(--no-record-video)
fi
"${TWIN_ARGS[@]}" 2>&1 | tee "$OUTPUT_ROOT/object_twin.log"

echo "[offline-mainline] 5/6 G1-offline readiness doctor"
"$DREAM_PYTHON" tools/check_g1_mainline_readiness.py \
  --target-config "$BOOTSTRAP_DIR/g1_coke_targets.json" \
  --output "$OUTPUT_ROOT/readiness.json" \
  2>&1 | tee "$OUTPUT_ROOT/readiness.log"

echo "[offline-mainline] 6/6 aggregate truth-isolated acceptance"
"$DREAM_PYTHON" tools/finalize_g1_offline_mainline.py \
  --semantic-episode "$SEMANTIC_EPISODE" \
  --bootstrap-report "$BOOTSTRAP_DIR/bootstrap_report.json" \
  --twin-run "$TWIN_DIR" \
  --readiness-report "$OUTPUT_ROOT/readiness.json" \
  --output "$OUTPUT_ROOT/acceptance.json" \
  2>&1 | tee "$OUTPUT_ROOT/finalize.log"
log_mission_phase complete --acceptance-report "$OUTPUT_ROOT/acceptance.json"

printf '[offline-mainline] OFFLINE_CHAIN_PASS\n  output: %s\n  semantic episode: %s\n' \
  "$OUTPUT_ROOT" "$SEMANTIC_EPISODE"
