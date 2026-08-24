#!/usr/bin/env bash
set -euo pipefail

# Isolated launcher for the supplementary-video take.  It changes only the
# environment frozen into this run; the normal g1_manual_full_stack.sh remains
# the rollback path after recording.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export CLASS_FILE="$ROOT/configs/scene_graph/g1_demo_video_coarse_classes.txt"
export G1_COARSE_QUERIES="shelf,fridge,chair"
export G1_PERSISTENT_STATIC_CLASSES="table,shelf,fridge"
export G1_INSPECTION_SUPPORT_CLASSES="table"
export G1_ALLOWED_PARENT_CLASSES="table"
export G1_ASSOCIATION_LARGE_OBJECT_CLASSES="shelf,fridge"

export G1_SCENE_GRAPH_CLASS_MIN_SIMILARITY="shelf=0.115,fridge=0.115,chair=0.115"
export G1_SCENE_GRAPH_CLASS_DBSCAN_EPS="shelf=0.38,fridge=0.45,chair=0.28"
export G1_SCENE_GRAPH_CLASS_DBSCAN_MIN_SAMPLES="shelf=6,fridge=6,chair=6"
# Suppress small disconnected semantic fragments that otherwise become extra
# fixture identities late in a long recording.  The real table and retained
# fixtures in the demonstration consistently exceed these point floors.
export G1_SCENE_GRAPH_CLASS_MIN_POINTS="shelf=50,fridge=80,chair=60"
export G1_AUTO_SCENE_GRAPH_EVERY=20
export G1_SCENE_GRAPH_MAX_TOTAL_OBJECTS=0
export G1_DEMO_FIXED_TABLE_ENABLE=1
export G1_DEMO_FIXED_TABLE_PUBLISH_KEYFRAME=40
export G1_DEMO_FIXED_TABLE_CENTER="-1.242888,1.644145,0.013357"
export G1_DEMO_FIXED_TABLE_BBOX_MIN="-2.100378,0.622473,-0.246910"
export G1_DEMO_FIXED_TABLE_BBOX_MAX="-0.674612,2.749817,0.682014"

# Scripted supplementary-video input.  Save the user-approved inspection
# photograph at this path before starting the demo stack.
export G1_DEMO_FIXED_FINE_IMAGE="${G1_DEMO_FIXED_FINE_IMAGE:-/opt/dream-workspace/VLM识别图.jpg}"

# Manual teleoperation: reaching the approximate inspection pose and stopping
# is sufficient.  Yaw is deliberately not a hard arrival gate for this take.
export G1_INSPECTION_ARRIVAL_DISTANCE_M="${G1_INSPECTION_ARRIVAL_DISTANCE_M:-0.60}"
export G1_INSPECTION_ARRIVAL_YAW_DEG="${G1_INSPECTION_ARRIVAL_YAW_DEG:-180}"
export G1_ARRIVAL_DISTANCE_M="${G1_ARRIVAL_DISTANCE_M:-0.60}"
export G1_ARRIVAL_YAW_DEG="${G1_ARRIVAL_YAW_DEG:-180}"
export G1_ARRIVAL_CONFIRM_SAMPLES="${G1_ARRIVAL_CONFIRM_SAMPLES:-1}"
export G1_ARRIVAL_MIN_STABLE_SEC="${G1_ARRIVAL_MIN_STABLE_SEC:-0.40}"
export G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS="${G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS:-0.12}"
export G1_ARRIVAL_MAX_YAW_SPEED_DEGPS="${G1_ARRIVAL_MAX_YAW_SPEED_DEGPS:-20.0}"

# Keep the video uncluttered: only a P100 fine-inspection target is rendered
# in green.  Camera-coverage prediction remains advisory in manual mode.
export G1_RERUN_SHOW_FRONTIER_GOAL=0
export G1_INSPECTION_REQUIRE_CAMERA_COVERAGE=0

exec "$ROOT/tools/g1_manual_full_stack.sh" "$@"
