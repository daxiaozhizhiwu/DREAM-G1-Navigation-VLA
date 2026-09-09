#!/usr/bin/env bash
set -eo pipefail

# Deterministic P3 acceptance: audited sensor rosbag -> official nvblox Mesh ->
# OmniGibson. This is deliberately labelled offline and never claims live G1.

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
CONTAINER="${NVBLOX_CONTAINER:-dream_nvblox_runtime}"
BAG="${NVBLOX_BAG:-$ROOT/debug/g1_nvblox_p2_fused_simultaneous_20260806_190200/fused_overlap_mcap}"
AUDIT="${NVBLOX_INPUT_AUDIT:-$ROOT/debug/g1_nvblox_p2_fused_simultaneous_20260806_190200/rgbd_from_fused_window_input_audit.json}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_nvblox_p3_offline_acceptance_$STAMP}"
STATE_PORT="${G1_STATE_PORT:-56030}"
FK_PORT="${G1_FK_PORT:-56031}"
MESH_PORT="${NVBLOX_MESH_PORT:-56050}"
OG_DURATION_SEC="${OG_DURATION_SEC:-70}"
STATE_DURATION_SEC="${STATE_DURATION_SEC:-130}"

if [[ -e "$OUT" ]]; then
  echo "refusing existing output directory: $OUT" >&2
  exit 2
fi
if [[ ! -e "$BAG" || ! -f "$AUDIT" ]]; then
  echo "missing bag or input audit: $BAG ; $AUDIT" >&2
  exit 2
fi
case "$OUT" in "$ROOT"/*) ;; *) echo "OUT must be under $ROOT" >&2; exit 2 ;; esac
case "$BAG" in "$ROOT"/*) ;; *) echo "NVBLOX_BAG must be under $ROOT" >&2; exit 2 ;; esac
case "$AUDIT" in "$ROOT"/*) ;; *) echo "NVBLOX_INPUT_AUDIT must be under $ROOT" >&2; exit 2 ;; esac
if ! docker inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "nvblox container not found: $CONTAINER" >&2
  exit 3
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER")" != true ]]; then
  docker start "$CONTAINER" >/dev/null
fi
if [[ -z "${G1_STATE_INPUT_JSONL:-}" && "${ALLOW_SYNTHETIC_G1:-0}" != 1 ]]; then
  echo "Offline P3 needs G1_STATE_INPUT_JSONL, or explicitly set ALLOW_SYNTHETIC_G1=1." >&2
  echo "Synthetic G1 is accepted only as a labelled display driver, never as live evidence." >&2
  exit 3
fi

mkdir -p "$OUT"
state_pid=""
og_pid=""
cleanup() {
  trap - EXIT INT TERM
  for pid in "$og_pid" "$state_pid"; do
    if [[ -n "$pid" ]]; then kill -INT -- "-$pid" 2>/dev/null || true; fi
  done
  for pid in "$og_pid" "$state_pid"; do
    if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
  done
}
trap cleanup EXIT INT TERM

state_args=(
  --bind-endpoint "tcp://127.0.0.1:$STATE_PORT"
  --duration-sec "$STATE_DURATION_SEC"
  --publish-hz 50
)
if [[ -n "${G1_STATE_INPUT_JSONL:-}" ]]; then
  if [[ ! -f "$G1_STATE_INPUT_JSONL" ]]; then
    echo "G1_STATE_INPUT_JSONL not found: $G1_STATE_INPUT_JSONL" >&2
    exit 2
  fi
  state_args+=(--input-jsonl "$G1_STATE_INPUT_JSONL" --loop)
fi
setsid "$DREAM_PYTHON" "$ROOT/tools/run_g1_state_replay.py" \
  "${state_args[@]}" >"$OUT/g1_state_replay.log" 2>&1 &
state_pid=$!

setsid env OMNI_KIT_ACCEPT_EULA=YES conda run -n isaacsim51 python \
  "$ROOT/tools/run_g1_omnigibson_mirror.py" \
  --state-subscribe-endpoint "tcp://127.0.0.1:$STATE_PORT" \
  --fk-bind-endpoint "tcp://127.0.0.1:$FK_PORT" \
  --output-dir "$OUT/omnigibson" \
  --viewer-render-hz "${VIEWER_RENDER_HZ:-15}" \
  --duration-sec "$OG_DURATION_SEC" \
  --sim-map-calibration "$ROOT/configs/twin/sim_map_calibration.diagnostic_identity.json" \
  --allow-diagnostic-calibration --diagnostic-root-z-offset-m 0.13 \
  --include-legs --headless --add-table \
  --table-center-x-m 0.8 --table-center-y-m 0.0 --table-top-z-m 0.74 \
  --table-size-m 1.20 0.76 0.74 \
  --nvblox-mesh-subscribe-endpoint "tcp://127.0.0.1:$MESH_PORT" \
  >"$OUT/omnigibson.log" 2>&1 &
og_pid=$!

ready=0
for _attempt in $(seq 1 120); do
  if ! kill -0 "$og_pid" 2>/dev/null; then
    echo "OmniGibson exited during startup" >&2
    tail -n 80 "$OUT/omnigibson.log" >&2 || true
    exit 4
  fi
  if "$DREAM_PYTHON" -c \
    'import socket,sys; s=socket.create_connection(("127.0.0.1",int(sys.argv[1])),0.25); s.close()' \
    "$FK_PORT" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 0.5
done
if [[ "$ready" != 1 ]]; then
  echo "OmniGibson did not open FK port $FK_PORT within 60 seconds" >&2
  exit 4
fi

container_root="/workspaces/isaac_ros-dev/DREAM"
container_bag="$container_root/${BAG#"$ROOT"/}"
container_audit="$container_root/${AUDIT#"$ROOT"/}"
container_out="$container_root/${OUT#"$ROOT"/}/nvblox"
docker exec -e NVBLOX_SUBSCRIBER_WARMUP_SEC=3 "$CONTAINER" bash -lc \
  "cd /workspaces/isaac_ros-dev && '$container_root/deploy/nvblox/run_offline_profile.sh' rgbd '$container_bag' '$container_audit' '$container_out'" \
  >"$OUT/nvblox_runner.log" 2>&1

wait "$og_pid"
og_pid=""
kill -INT -- "-$state_pid" 2>/dev/null || true
wait "$state_pid" 2>/dev/null || true
state_pid=""
docker exec "$CONTAINER" chown -R "$(id -u):$(id -g)" "$container_root/${OUT#"$ROOT"/}" >/dev/null

"$DREAM_PYTHON" "$ROOT/tools/finalize_nvblox_omnigibson_run.py" \
  --nvblox-report "$OUT/nvblox/report.json" \
  --omnigibson-report "$OUT/omnigibson/report.json" \
  --output "$OUT/acceptance_report.json"

echo "P3 offline evidence: $OUT"
