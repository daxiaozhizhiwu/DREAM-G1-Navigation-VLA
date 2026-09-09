#!/usr/bin/env bash
set -eo pipefail

ROOT=/home/fq/BJHYZJ_FQ/DREAM
set +u
source /home/fq/miniforge3/etc/profile.d/conda.sh
conda activate dream_det
if [[ ( -z "${OUT:-}" || -z "${REL:-}" ) && -f /tmp/g1_dream_last_run.env ]]; then
  source /tmp/g1_dream_last_run.env
fi
set -u

unset ALL_PROXY all_proxy
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"

: "${OUT:?OUT is not set}"
: "${REL:?REL is not set}"
: "${G1_ROBOT_IP:?G1_ROBOT_IP is not set}"
: "${DASHSCOPE_API_KEY:?Fill DASHSCOPE_API_KEY before starting fine inspection}"
mkdir -p "$OUT"

G1_ALLOWED_PARENT_CLASSES="${G1_ALLOWED_PARENT_CLASSES:-${G1_INSPECTION_SUPPORT_CLASSES:-table,desk,shelf,cabinet,counter,fridge,bed,sofa}}"
G1_ARRIVAL_DISTANCE_M="${G1_ARRIVAL_DISTANCE_M:-0.35}"
G1_ARRIVAL_YAW_DEG="${G1_ARRIVAL_YAW_DEG:-15}"
G1_ARRIVAL_CONFIRM_SAMPLES="${G1_ARRIVAL_CONFIRM_SAMPLES:-3}"
G1_ARRIVAL_MIN_STABLE_SEC="${G1_ARRIVAL_MIN_STABLE_SEC:-1.0}"
G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS="${G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS:-0.08}"
G1_ARRIVAL_MAX_YAW_SPEED_DEGPS="${G1_ARRIVAL_MAX_YAW_SPEED_DEGPS:-8.0}"
G1_CAPTURE_SETTLE_SEC="${G1_CAPTURE_SETTLE_SEC:-0.8}"
G1_POST_INSPECTION_HOLD_SEC="${G1_POST_INSPECTION_HOLD_SEC:-0}"
G1_CAPTURE_CONTROL_PORT="${G1_CAPTURE_CONTROL_PORT:-56121}"
G1_CAPTURE_WIDTH="${G1_CAPTURE_WIDTH:-0}"
G1_CAPTURE_HEIGHT="${G1_CAPTURE_HEIGHT:-0}"
G1_CAPTURE_MIN_WIDTH="${G1_CAPTURE_MIN_WIDTH:-640}"
G1_CAPTURE_MIN_HEIGHT="${G1_CAPTURE_MIN_HEIGHT:-360}"
G1_EVIDENCE_RECENT_PROCESS_FRAMES="${G1_EVIDENCE_RECENT_PROCESS_FRAMES:-12}"
G1_EVIDENCE_SEMANTIC_SOURCE_FRAMES="${G1_EVIDENCE_SEMANTIC_SOURCE_FRAMES:-12}"
G1_EVIDENCE_VLM_CONTEXT_FRAMES="${G1_EVIDENCE_VLM_CONTEXT_FRAMES:-2}"
G1_ROBOT_CONFIG="${G1_ROBOT_CONFIG:-configs/robots/g1_d435i_remount_20260731_head_pitch_20260801_floor_candidate.yaml}"
G1_FINE_CLASS_FILE="${G1_FINE_CLASS_FILE:-$ROOT/configs/scene_graph/g1_coke_can_fine_classes.txt}"
G1_FINE_TAXONOMY="${G1_FINE_TAXONOMY:-$ROOT/configs/scene_graph/july_demo_keyword_taxonomy.yaml}"
G1_FINE_KEEP_CLASSES="${G1_FINE_KEEP_CLASSES:-cola bottle,cola can,coke can,coca cola can,drink can,can}"
G1_RELAY_FRAME_DIR="${G1_RELAY_FRAME_DIR:-$OUT}"
FOUNDATIONPOSE_DYNAMIC_TARGET_DIR="${FOUNDATIONPOSE_DYNAMIC_TARGET_DIR:-}"
FOUNDATIONPOSE_HEALTH_ENDPOINT="${FOUNDATIONPOSE_HEALTH_ENDPOINT:-tcp://127.0.0.1:56128}"
FOUNDATIONPOSE_REQUIRE_INITIAL_STATE="${FOUNDATIONPOSE_REQUIRE_INITIAL_STATE:-1}"
G1_FINE_TRIGGER_MODE="${G1_FINE_TRIGGER_MODE:-arrival}"
G1_INSPECTION_OPERATOR_DECISION_FILE="${G1_INSPECTION_OPERATOR_DECISION_FILE:-}"

if [[ "$G1_FINE_TRIGGER_MODE" != arrival && "$G1_FINE_TRIGGER_MODE" != startup_immediate ]]; then
  echo "G1_FINE_TRIGGER_MODE must be arrival or startup_immediate" >&2
  exit 2
fi

if [[ "$G1_ROBOT_CONFIG" != /* ]]; then
  G1_ROBOT_CONFIG="$ROOT/$G1_ROBOT_CONFIG"
fi
if [[ ! -f "$G1_ROBOT_CONFIG" ]]; then
  echo "G1 robot/extrinsic config not found: $G1_ROBOT_CONFIG" >&2
  exit 2
fi
LEGACY_G1_ROBOT_CONFIG="$ROOT/configs/robots/g1_d435i.yaml"
if [[ "$(readlink -f "$G1_ROBOT_CONFIG")" == "$(readlink -f "$LEGACY_G1_ROBOT_CONFIG")" \
      && "${G1_ALLOW_LEGACY_CAMERA_EXTRINSIC:-0}" != 1 ]]; then
  echo "Refusing stale pre-remount G1 camera extrinsics: $G1_ROBOT_CONFIG" >&2
  echo "Prepare a new session with G1_ROBOT_CONFIG=configs/robots/g1_d435i_remount_20260731_head_pitch_20260801_floor_candidate.yaml" >&2
  exit 3
fi

echo "[g1-fine] calibrated robot config: $G1_ROBOT_CONFIG"
echo "[g1-fine] status: $OUT/fine_grained_inspection_status.json"

inspection_mode_args=()
foundationpose_update_args=()
operator_decision_args=()
processed_retry_args=()
if [[ -n "$G1_INSPECTION_OPERATOR_DECISION_FILE" ]]; then
  operator_decision_args+=(
    --operator-decision-file "$G1_INSPECTION_OPERATOR_DECISION_FILE"
  )
fi
if [[ -n "${G1_RETRY_PROCESSED_TARGET_ONCE:-}" ]]; then
  processed_retry_args+=(
    --retry-processed-target-once "$G1_RETRY_PROCESSED_TARGET_ONCE"
  )
fi
if [[ -n "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR" ]]; then
  foundationpose_update_args+=(
    --foundationpose-update-dir "$FOUNDATIONPOSE_DYNAMIC_TARGET_DIR"
    --foundationpose-asset-registry "$ROOT/configs/twin/assets.coke_can_demo.json"
    --foundationpose-asset-id coke_can_v1
    --foundationpose-health-endpoint "$FOUNDATIONPOSE_HEALTH_ENDPOINT"
    --foundationpose-initial-state-timeout-sec "${FOUNDATIONPOSE_INITIAL_STATE_TIMEOUT_SEC:-45}"
    --foundationpose-initial-minimum-states "${FOUNDATIONPOSE_INITIAL_MINIMUM_STATES:-10}"
    --foundationpose-initial-consecutive-tracking-states "${FOUNDATIONPOSE_INITIAL_CONSECUTIVE_TRACKING_STATES:-5}"
  )
  if [[ "$FOUNDATIONPOSE_REQUIRE_INITIAL_STATE" == 1 ]]; then
    foundationpose_update_args+=(--require-foundationpose-initial-state)
  elif [[ "$FOUNDATIONPOSE_REQUIRE_INITIAL_STATE" != 0 ]]; then
    echo "FOUNDATIONPOSE_REQUIRE_INITIAL_STATE must be 0 or 1" >&2
    exit 2
  fi
fi
if [[ -n "${G1_DEMO_FIXED_FINE_IMAGE:-}" ]]; then
  if [[ ! -f "$G1_DEMO_FIXED_FINE_IMAGE" ]]; then
    echo "Fixed demo fine image not found: $G1_DEMO_FIXED_FINE_IMAGE" >&2
    exit 4
  fi
  echo "[g1-fine] scripted demo: waiting for table_001 arrival, then using $G1_DEMO_FIXED_FINE_IMAGE"
  # Publish a readiness/phase record before waiting for the scripted target.
  # The full-stack launcher uses this file as the fine-worker health handshake;
  # without it, the intentional wait until keyframe 40 is mistaken for a
  # startup timeout and the launcher requests a global mapper stop.
  python - "$OUT" "$G1_DEMO_FIXED_FINE_IMAGE" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

out = Path(sys.argv[1])
payload = {
    "schema_version": "dream/g1_fine_inspection_status/v1",
    "updated_at": datetime.now().isoformat(timespec="seconds"),
    "state": "waiting_for_scripted_target",
    "phase": "waiting_for_table_001_arrival",
    "worker_ready": True,
    "target_object": {"object_id": "table_001", "class_name": "table"},
    "fixed_image": sys.argv[2],
    "message": "Fine worker is healthy; waiting for the scripted table and operator arrival.",
}
(out / "fine_grained_inspection_status.json").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
PY
  python - "$OUT" <<'PY'
import json
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
while True:
    try:
        goal = json.loads((out / "navigation_goal_latest.json").read_text(encoding="utf-8"))
    except Exception:
        time.sleep(0.25)
        continue
    target = goal.get("target_object") if isinstance(goal.get("target_object"), dict) else {}
    arrival = goal.get("arrival") if isinstance(goal.get("arrival"), dict) else {}
    if target.get("object_id") == "table_001" and arrival.get("arrived") is True:
        break
    time.sleep(0.25)
PY
  python - "$OUT" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path
out = Path(sys.argv[1])
payload = {
    "schema_version": "dream/g1_inspection_hold/v1",
    "updated_at": datetime.now().isoformat(timespec="seconds"),
    "hold_position_required": True,
    "phase": "recognition_and_graph_materialization",
    "target_object": {"object_id": "table_001", "class_name": "table"},
    "capture_dir": "scripted_fixed_image",
    "operator_instruction": "Keep G1 stationary until this state becomes released.",
}
(out / "inspection_hold_latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
  inspection_mode_args+=(
    --manual-image "$G1_DEMO_FIXED_FINE_IMAGE"
    --manual-parent-id table_001
    --mark-visited
  )
else
  inspection_mode_args+=(
    --continuous
    --max-inspections 0
    --continuous-error-retry-sec 10
    --wait-until-arrived
    --wait-timeout-sec 0
    --wait-poll-sec 1
    --mark-visited
  )
  if [[ "$G1_FINE_TRIGGER_MODE" == startup_immediate ]]; then
    inspection_mode_args+=(--startup-immediate)
  else
    inspection_mode_args+=(--require-arrived)
  fi
  python - "$OUT" "$G1_ALLOWED_PARENT_CLASSES" <<'PY'
import json
import os
import sys
from datetime import datetime
from pathlib import Path

out = Path(sys.argv[1])
startup_immediate = os.environ.get("G1_FINE_TRIGGER_MODE") == "startup_immediate"
payload = {
    "schema_version": "dream/g1_fine_inspection_status/v1",
    "updated_at": datetime.now().isoformat(timespec="seconds"),
    "state": "waiting_for_startup_support" if startup_immediate else "waiting_for_inspection_target",
    "phase": "startup_immediate_worker_ready" if startup_immediate else "continuous_multiview_worker_ready",
    "worker_ready": True,
    "allowed_parent_classes": [
        item.strip() for item in sys.argv[2].split(",") if item.strip()
    ],
    "trigger_mode": "startup_immediate" if startup_immediate else "navigation_arrival",
    "message": (
        "Fine worker is healthy and will inspect the first live support table immediately; no navigation arrival gate."
        if startup_immediate
        else "Fine worker is healthy and waiting for an arrived table viewpoint."
    ),
}
(out / "fine_grained_inspection_status.json").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
PY
fi

# Hardware-free startup probe used by regression tests and field preflight.
# It deliberately stops after the continuous worker readiness record is
# materialized, before camera capture, perception models, or cloud APIs start.
if [[ "${G1_FINE_STARTUP_SMOKE_ONLY:-0}" == 1 ]]; then
  echo "[g1-fine] startup smoke passed; worker readiness record created."
  exit 0
fi

cd "$ROOT"
set +e
python tools/run_g1_local_inspection.py \
  --output-dir "$OUT" \
  --navigation-goal-file "${G1_NAVIGATION_GOAL_FILE:-navigation_goal_latest.json}" \
  "${operator_decision_args[@]}" \
  "${processed_retry_args[@]}" \
  --scene-graph-dir "$REL" \
  --relay-frame-dir "$G1_RELAY_FRAME_DIR" \
  "${inspection_mode_args[@]}" \
  "${foundationpose_update_args[@]}" \
  --arrival-distance-m "$G1_ARRIVAL_DISTANCE_M" \
  --arrival-yaw-deg "$G1_ARRIVAL_YAW_DEG" \
  --arrival-confirm-samples "$G1_ARRIVAL_CONFIRM_SAMPLES" \
  --arrival-min-stable-sec "$G1_ARRIVAL_MIN_STABLE_SEC" \
  --arrival-max-translation-speed-mps "$G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS" \
  --arrival-max-yaw-speed-degps "$G1_ARRIVAL_MAX_YAW_SPEED_DEGPS" \
  --allowed-parent-classes "$G1_ALLOWED_PARENT_CLASSES" \
  --require-forced-capture \
  --capture-control-host "$G1_ROBOT_IP" \
  --capture-control-port "$G1_CAPTURE_CONTROL_PORT" \
  --capture-settle-sec "$G1_CAPTURE_SETTLE_SEC" \
  --post-inspection-hold-sec "$G1_POST_INSPECTION_HOLD_SEC" \
  --capture-burst-count 5 \
  --capture-burst-interval-sec 0.35 \
  --capture-burst-jpeg-quality 95 \
  --capture-width "$G1_CAPTURE_WIDTH" \
  --capture-height "$G1_CAPTURE_HEIGHT" \
  --capture-min-width "$G1_CAPTURE_MIN_WIDTH" \
  --capture-min-height "$G1_CAPTURE_MIN_HEIGHT" \
  --capture-wait-timeout-sec 20 \
  --capture-pose-wait-sec 8 \
  --capture-pose-max-delta-sec 0.75 \
  --capture-max-odom-delta-sec 0.30 \
  --robot-config "$G1_ROBOT_CONFIG" \
  --require-capture-pose \
  --capture-min-valid-depth-ratio 0.05 \
  --evidence-recent-process-frames "$G1_EVIDENCE_RECENT_PROCESS_FRAMES" \
  --evidence-semantic-source-frames "$G1_EVIDENCE_SEMANTIC_SOURCE_FRAMES" \
  --evidence-vlm-context-frames "$G1_EVIDENCE_VLM_CONTEXT_FRAMES" \
  --backend qwen_grounded_sam2 \
  --dovsg-root /home/fq/BJHYZJ_FQ/dovsg/DovSG \
  --local-classes "$G1_FINE_CLASS_FILE" \
  --local-taxonomy "$G1_FINE_TAXONOMY" \
  --box-threshold 0.12 \
  --text-threshold 0.15 \
  --nms-iou 0.50 \
  --local-min-confidence 0.08 \
  --local-min-box-area-ratio 0.00010 \
  --local-max-box-area-ratio 0.60 \
  --local-keep-classes "$G1_FINE_KEEP_CLASSES" \
  --local-drop-classes "floor,wall,ceiling,table,desk,counter,countertop,fridge,refrigerator,television,tv,monitor,cabinet,shelf,door,window,person,chair,equipment,material,electronic" \
  --require-target-support-anchor \
  --allow-sensor-projected-support-vlm-fallback \
  --focus-roi "0,0,1,1" \
  --focus-min-overlap-ratio 0.0 \
  --use-mllm-inventory \
  --mllm-inventory-model qwen3-vl-flash \
  --mllm-inventory-max-extra-classes 12 \
  --mllm-inventory-review-passes 1 \
  --use-mllm-verify \
  --mllm-provider qwen \
  --mllm-model qwen3-vl-flash \
  --mllm-base-url "$DASHSCOPE_BASE_URL" \
  --mllm-confidence-threshold 0.45 \
  --mllm-correction-confidence-threshold 0.60 \
  --mllm-drop-rejected \
  --mllm-drop-unverified \
  --mllm-accept-corrections \
  --mllm-verify-ambiguous-only \
  --mllm-ambiguity-detector-confidence 0.20 \
  --mllm-ambiguity-competitor-ratio 0.80 \
  --require-mllm-confirmed-for-merge \
  --device cuda
fine_status=$?
set -e

if [[ -n "${G1_DEMO_FIXED_FINE_IMAGE:-}" ]]; then
  python - "$OUT" "$fine_status" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path
out = Path(sys.argv[1])
ok = int(sys.argv[2]) == 0
payload = {
    "schema_version": "dream/g1_inspection_hold/v1",
    "updated_at": datetime.now().isoformat(timespec="seconds"),
    "hold_position_required": False,
    "phase": "released" if ok else "inspection_failed",
    "target_object": {"object_id": "table_001", "class_name": "table"},
    "capture_dir": "scripted_fixed_image",
    "operator_instruction": "Fine graph is materialized; manual motion may resume." if ok else "Inspection failed; review the fine status before moving.",
}
(out / "inspection_hold_latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
fi
exit "$fine_status"
