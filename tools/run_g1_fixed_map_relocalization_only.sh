#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${DREAM_HOST_IP:?Set DREAM_HOST_IP, normally 192.168.0.185}"
: "${G1_FIXED_NAVIGATION_MAP_YAML:?Set the frozen clean-map YAML path}"
: "${G1_REVIEWED_NAVIGATION_ALIGNMENT:?Set reviewed_map_T_navigation_map JSON}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/debug/g1_fixed_map_relocalization_only_$STAMP}"
SEMANTIC_DIR="$OUTPUT_DIR/semantic/$(basename "$OUTPUT_DIR")"
FIXED_MAP_PGM="$(
  /home/dream/miniforge3/envs/dream/bin/python - "$G1_FIXED_NAVIGATION_MAP_YAML" <<'PY'
from pathlib import Path
import sys, yaml
p=Path(sys.argv[1]).expanduser().resolve()
d=yaml.safe_load(p.read_text()) or {}
print((p.parent/str(d['image'])).resolve())
PY
)"

export OUTPUT_DIR
export G1_FIXED_COARSE_BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
export G1_REVIEWED_INCREMENTAL=1
export G1_REVIEWED_SESSION_NAVIGATION_MODE=off
export ENABLE_REVIEWED_SESSION_NAVIGATION_SHADOW=0
export G1_REUSE_NAVIGATION_TERMINAL1=1
export ENABLE_FINE_INSPECTION=0
export G1_RELOCALIZATION_ONLY=1
export G1_RESUME_POSE_MODE=auto_relocalize
unset G1_RESUME_CURRENT_MAP_XYT
unset G1_SURVEYED_REVIEWED_POSE_ACK
unset RELOCALIZATION_PRIOR_FILE
export RELOCALIZATION_PLANAR_ONLY=1
export RELOCALIZATION_USE_OCCUPANCY_SEARCH=1
export RELOCALIZATION_MIN_FRAMES="${RELOCALIZATION_MIN_FRAMES:-10}"
export RELOCALIZATION_MAX_FRAMES="${RELOCALIZATION_MAX_FRAMES:-24}"
export RELOCALIZATION_VERIFY_FRAMES="${RELOCALIZATION_VERIFY_FRAMES:-5}"
export RELOCALIZATION_MIN_INLIER_POINTS="${RELOCALIZATION_MIN_INLIER_POINTS:-300}"
export RELOCALIZATION_MIN_INLIER_XY_SPAN_M="${RELOCALIZATION_MIN_INLIER_XY_SPAN_M:-0.65}"
export RELOCALIZATION_MIN_INLIER_XY_SECTORS="${RELOCALIZATION_MIN_INLIER_XY_SECTORS:-3}"
export RELOCALIZATION_MIN_DISTINCT_CANDIDATE_FITNESS_MARGIN="${RELOCALIZATION_MIN_DISTINCT_CANDIDATE_FITNESS_MARGIN:-0.04}"
export RELOCALIZATION_MIN_DISTINCT_CANDIDATE_SCORE_MARGIN="${RELOCALIZATION_MIN_DISTINCT_CANDIDATE_SCORE_MARGIN:-0.03}"
export RELOCALIZATION_VERIFY_MAX_TRANSLATION_DRIFT="${RELOCALIZATION_VERIFY_MAX_TRANSLATION_DRIFT:-0.10}"
export RELOCALIZATION_VERIFY_MAX_YAW_DRIFT_DEG="${RELOCALIZATION_VERIFY_MAX_YAW_DRIFT_DEG:-3.0}"
export RELOCALIZATION_READY_TIMEOUT_SEC="${RELOCALIZATION_READY_TIMEOUT_SEC:-900}"
export RELOCALIZATION_FAIL_ACTION=wait
export REQUIRE_LIDAR_RELOCALIZATION_VERIFY=0
export RELOCALIZATION_LIDAR_MAP_PGM="$SEMANTIC_DIR/lidar_nav_map_latest.pgm"
export RELOCALIZATION_LIDAR_MAP_YAML="$SEMANTIC_DIR/lidar_nav_map_latest.yaml"
export RELOCALIZATION_REVIEWED_MAP_PGM="$FIXED_MAP_PGM"
export RELOCALIZATION_REVIEWED_MAP_YAML="$G1_FIXED_NAVIGATION_MAP_YAML"
export RELOCALIZATION_TARGET_FROM_REVIEWED_ALIGNMENT="$G1_REVIEWED_NAVIGATION_ALIGNMENT"
export G1_EXPLICIT_FIXED_LIDAR_RELOCALIZATION_ACK=EXACT_MAP_AND_ALIGNMENT_HASHES_VERIFIED
export RELOCALIZATION_LIDAR_MINIMUM_OVERLAP="${RELOCALIZATION_LIDAR_MINIMUM_OVERLAP:-0.28}"
export DURATION_SEC="${DURATION_SEC:-900}"

# Publish only non-secret hand-off paths for a second terminal.  The navigation
# entrypoint still validates the live orchestrator PID, a <3 s runtime lease,
# committed independent frames, and the exact fixed-map cross-check, so this
# convenience file cannot make a stale relocalization usable.
SESSION_ENV="${G1_FIXED_RELOCALIZATION_SESSION_ENV:-/tmp/g1_fixed_relocalization_last.env}"
SESSION_ENV_TMP="${SESSION_ENV}.$$"
umask 077
{
  printf 'export G1_FIXED_RELOCALIZATION_RUN_DIR=%q\n' "$OUTPUT_DIR"
  printf 'export G1_FIXED_NAVIGATION_MAP_YAML=%q\n' "$G1_FIXED_NAVIGATION_MAP_YAML"
  printf 'export G1_REVIEWED_NAVIGATION_ALIGNMENT=%q\n' "$G1_REVIEWED_NAVIGATION_ALIGNMENT"
  printf 'export G1_FIXED_COARSE_BUNDLE=%q\n' "$G1_FIXED_COARSE_BUNDLE"
} > "$SESSION_ENV_TMP"
mv -f -- "$SESSION_ENV_TMP" "$SESSION_ENV"

echo "[fixed-relocalization] No known robot start pose is supplied."
echo "[fixed-relocalization] RGB-D candidate must also overlap the exact frozen LiDAR map."
echo "[fixed-relocalization] No fine inspection, planner, Token adapter, or motion publisher is started here."
echo "[fixed-relocalization] Second-terminal hand-off: source $SESSION_ENV"

exec bash tools/run_g1_complete_teleop_twin.sh
