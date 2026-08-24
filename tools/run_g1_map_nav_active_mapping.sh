#!/usr/bin/env bash
set -Eeuo pipefail

# Record DREAM RGB-D/semantic/nvblox products while reusing the navigation
# team's authoritative DynamicOccupancyMap stream. This launcher never starts
# Token, SONIC, a planner, or a velocity publisher.

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
export OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/debug/g1_map_nav_active_mapping_$STAMP}"
export G1_REUSE_NAVIGATION_TERMINAL1=1
export G1_ALLOW_MAPPING_SONIC_CONTROLLER=1
export G1_MAP_NAV_HTTP_PORT="${G1_MAP_NAV_HTTP_PORT:-8767}"
export G1_TELEOP_POSE_PUBLISH_TOPIC="${G1_TELEOP_POSE_PUBLISH_TOPIC:-/dream/teleop/fast_lio_pose_full}"
# Presentation-only correction for the official USD's opposite forward axis.
# It does not alter FAST-LIO, camera poses, RGB-D fusion, or the saved map.
export G1_RAW_FULL_POSE_VISUAL_YAW_CORRECTION=1
export G1_REVIEWED_INCREMENTAL=0
export G1_REVIEWED_SESSION_NAVIGATION_MODE=off
export ENABLE_REVIEWED_SESSION_NAVIGATION_SHADOW=0
# A rebuild must never inherit a frozen/relocalization configuration from a
# previous shell and silently reopen the quarantined coarse bundle.
unset G1_FIXED_COARSE_BUNDLE
unset G1_RESUME_MAP
unset G1_RESUME_POSE_MODE
unset G1_RESUME_CURRENT_MAP_XYT
unset RELOCALIZATION_PRIOR_FILE
unset MAP_REFERENCE_ALIGNMENT
export ENABLE_FINE_INSPECTION=0
export G1_COARSE_REVIEW_ONLY=1
export REQUIRE_TWIN_ACCEPTANCE=0
export ALLOW_EMPTY_OBJECT_STREAM=1

# Scene-graph rebuild/browser serialization are the expensive operations that
# can make the semantic keyframe counter appear frozen. DynamicOccupancyMap
# remains independent and continues at LiDAR rate.
export AUTO_SCENE_GRAPH_EVERY="${AUTO_SCENE_GRAPH_EVERY:-20}"
export SEMANTIC_RERUN_EVERY="${SEMANTIC_RERUN_EVERY:-2}"
export DURATION_SEC="${DURATION_SEC:-3600}"

SESSION_ENV="${G1_MAP_NAV_ACTIVE_MAPPING_ENV:-/tmp/g1_map_nav_active_mapping_last.env}"
SESSION_ENV_TMP="${SESSION_ENV}.$$"
umask 077
printf 'export OUTPUT_DIR=%q\n' "$OUTPUT_DIR" > "$SESSION_ENV_TMP"
mv -f -- "$SESSION_ENV_TMP" "$SESSION_ENV"

echo "[map-nav-active] authoritative 2-D source: /g1_lidar_slam/map_nav"
echo "[map-nav-active] pose source: /localization/odom_nav"
echo "[map-nav-active] isolated DREAM full-pose topic: $G1_TELEOP_POSE_PUBLISH_TOPIC"
echo "[map-nav-active] output: $OUTPUT_DIR"
echo "[map-nav-active] monitor env: source $SESSION_ENV"
echo "[map-nav-active] no planner/SONIC/velocity publisher is started here."
echo "[map-nav-active] the LiDAR map is not limited by DREAM's RGB-D keyframe count."

exec bash tools/run_g1_coarse_review_mapping.sh
