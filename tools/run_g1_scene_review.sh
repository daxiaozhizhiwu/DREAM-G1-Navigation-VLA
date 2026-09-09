#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
RUN_DIR="${1:-}"
if [[ -z "$RUN_DIR" ]]; then
  echo "usage: bash tools/run_g1_scene_review.sh debug/g1_complete_teleop_twin_<timestamp>" >&2
  exit 2
fi
shift
if [[ "$RUN_DIR" != /* ]]; then
  RUN_DIR="$ROOT/$RUN_DIR"
fi
if [[ ! -d "$RUN_DIR" ]]; then
  echo "review run directory does not exist: $RUN_DIR" >&2
  exit 2
fi

set +u
source /home/fq/miniforge3/etc/profile.d/conda.sh
conda activate dream
set -u

echo "[manual-review] source artifacts are immutable: $RUN_DIR"
echo "[manual-review] browser UI: http://127.0.0.1:${G1_REVIEW_PORT:-9880}"
echo "[manual-review] Ctrl+C only stops the review server; it does not contact or move G1."

exec python "$ROOT/tools/g1_scene_review_app.py" \
  "$RUN_DIR" \
  --host 127.0.0.1 \
  --port "${G1_REVIEW_PORT:-9880}" \
  --max-cloud-points "${G1_REVIEW_MAX_CLOUD_POINTS:-50000}" \
  "$@"
