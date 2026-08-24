#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
[[ -x "$PYTHON" ]] || { echo "dream Python not found: $PYTHON" >&2; exit 2; }

args=(
  --record-duration-sec "${RECORD_DURATION_SEC:-60}"
  --prepare-delay-sec "${PREPARE_DELAY_SEC:-20}"
  --record-framerate "${RECORD_FRAMERATE:-20}"
  --startup-timeout-sec "${STARTUP_TIMEOUT_SEC:-240}"
)
if [[ -n "${OUTPUT_DIR:-}" ]]; then
  args+=(--output-dir "$OUTPUT_DIR")
fi

exec "$PYTHON" "$ROOT/tools/run_g1_two_coke_auto_recording.py" "${args[@]}"
