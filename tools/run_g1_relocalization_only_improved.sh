#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export DREAM_HOST_IP="${DREAM_HOST_IP:-192.168.0.185}"
export G1_FIXED_COARSE_BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
export G1_REVIEWED_INCREMENTAL=1
export G1_REVIEWED_SESSION_NAVIGATION_MODE=off
export ENABLE_REVIEWED_SESSION_NAVIGATION_SHADOW=0
export ENABLE_FINE_INSPECTION=0
export G1_RELOCALIZATION_ONLY=1

# No surveyed/known start pose is used.  Global proposals are generated from
# the current RGB-D evidence and rejected when a distinct solution is nearly
# as good, when matches cover only a line/small patch, or when independent
# verification frames locally refine to a drifting transform.
unset G1_RESUME_CURRENT_MAP_XYT
unset G1_SURVEYED_REVIEWED_POSE_ACK
unset RELOCALIZATION_PRIOR_FILE
export G1_RESUME_POSE_MODE=auto_relocalize
export RELOCALIZATION_PLANAR_ONLY=1
export RELOCALIZATION_USE_OCCUPANCY_SEARCH="${RELOCALIZATION_USE_OCCUPANCY_SEARCH:-1}"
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
export RELOCALIZATION_READY_TIMEOUT_SEC="${RELOCALIZATION_READY_TIMEOUT_SEC:-600}"
export RELOCALIZATION_FAIL_ACTION="${RELOCALIZATION_FAIL_ACTION:-wait}"

# The old paired-trajectory check is a separate manual experiment.  It is not
# needed to produce the pure relocalization result and was the source of the
# previous indefinite wait.  The new per-frame re-estimation and LiDAR map
# overlap gates remain inside the relocalizer itself.
export REQUIRE_LIDAR_RELOCALIZATION_VERIFY=0

echo "[relocalization-only] No known map pose is supplied and no motion publisher is started."
echo "[relocalization-only] Do not aim only at a tabletop. Keep the robot protected and slowly expose wall/table-edge/corner structure from several views."
echo "[relocalization-only] A repeated/symmetric view is expected to remain blocked rather than commit a guessed pose."

exec bash tools/run_g1_complete_teleop_twin.sh
