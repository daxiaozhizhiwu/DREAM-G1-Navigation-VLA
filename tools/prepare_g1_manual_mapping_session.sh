#!/usr/bin/env bash
set -euo pipefail

# Prepare one fresh G1 mapping run without starting sensors or sending motion.
# The resulting environment is shared by the receiver, mapper, dashboard and
# fine-inspection processes.

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
G1_HOST_IP="${G1_HOST_IP:-192.168.0.185}"
G1_ROBOT_IP="${G1_ROBOT_IP:-192.168.0.240}"
RUN_ID="${RUN_ID:-g1_manual_$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-${ROOT}/debug/g1_live_mapping/${RUN_ID}}"
REL="${REL:-${OUT}/relation_graph}"
CLASS_FILE="${CLASS_FILE:-${ROOT}/configs/scene_graph/g1_general_indoor_fixtures.txt}"
ENV_FILE="${G1_SESSION_ENV:-/tmp/g1_dream_last_run.env}"

# Freeze caller-selected experiment settings into the per-run environment.
# The defaults below preserve the normal G1 workflow.  A dedicated launcher
# may override them without editing this file or changing later standard runs.
G1_COARSE_QUERIES_VALUE="${G1_COARSE_QUERIES:-floor,table,desk,shelf,cabinet,counter,fridge,bed,sofa,chair,television}"
G1_PERSISTENT_STATIC_CLASSES_VALUE="${G1_PERSISTENT_STATIC_CLASSES:-table,desk,shelf,cabinet,counter,fridge,bed,sofa,television}"
G1_INSPECTION_SUPPORT_CLASSES_VALUE="${G1_INSPECTION_SUPPORT_CLASSES:-table,desk,shelf,cabinet,counter,fridge,bed,sofa}"
G1_ALLOWED_PARENT_CLASSES_VALUE="${G1_ALLOWED_PARENT_CLASSES:-table,desk,shelf,cabinet,counter,fridge,bed,sofa}"
G1_ASSOCIATION_LARGE_OBJECT_CLASSES_VALUE="${G1_ASSOCIATION_LARGE_OBJECT_CLASSES:-table,desk,shelf,cabinet,counter,fridge,bed,sofa,television}"
G1_SCENE_GRAPH_CLASS_MIN_SIMILARITY_VALUE="${G1_SCENE_GRAPH_CLASS_MIN_SIMILARITY:-table=0.110,desk=0.115,shelf=0.115,cabinet=0.115,counter=0.115,fridge=0.115,bed=0.115,sofa=0.115,chair=0.115,television=0.115}"
G1_SCENE_GRAPH_CLASS_DBSCAN_EPS_VALUE="${G1_SCENE_GRAPH_CLASS_DBSCAN_EPS:-table=0.32,desk=0.32,shelf=0.38,cabinet=0.38,counter=0.38,fridge=0.45,bed=0.45,sofa=0.45,chair=0.28,television=0.30}"
G1_SCENE_GRAPH_CLASS_DBSCAN_MIN_SAMPLES_VALUE="${G1_SCENE_GRAPH_CLASS_DBSCAN_MIN_SAMPLES:-table=6,desk=6,shelf=6,cabinet=6,counter=6,fridge=6,bed=6,sofa=6,chair=6,television=6}"
G1_SCENE_GRAPH_CLASS_MIN_POINTS_VALUE="${G1_SCENE_GRAPH_CLASS_MIN_POINTS:-table=30,desk=30,shelf=30,cabinet=30,counter=30,fridge=30,bed=30,sofa=30,chair=25,television=25}"
G1_INSPECTION_ARRIVAL_DISTANCE_M_VALUE="${G1_INSPECTION_ARRIVAL_DISTANCE_M:-0.35}"
G1_INSPECTION_ARRIVAL_YAW_DEG_VALUE="${G1_INSPECTION_ARRIVAL_YAW_DEG:-15}"
G1_ARRIVAL_DISTANCE_M_VALUE="${G1_ARRIVAL_DISTANCE_M:-0.35}"
G1_ARRIVAL_YAW_DEG_VALUE="${G1_ARRIVAL_YAW_DEG:-15}"
G1_ARRIVAL_CONFIRM_SAMPLES_VALUE="${G1_ARRIVAL_CONFIRM_SAMPLES:-3}"
G1_ARRIVAL_MIN_STABLE_SEC_VALUE="${G1_ARRIVAL_MIN_STABLE_SEC:-1.0}"
G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS_VALUE="${G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS:-0.08}"
G1_ARRIVAL_MAX_YAW_SPEED_DEGPS_VALUE="${G1_ARRIVAL_MAX_YAW_SPEED_DEGPS:-8.0}"
G1_RERUN_SHOW_FRONTIER_GOAL_VALUE="${G1_RERUN_SHOW_FRONTIER_GOAL:-0}"
G1_INSPECTION_REQUIRE_CAMERA_COVERAGE_VALUE="${G1_INSPECTION_REQUIRE_CAMERA_COVERAGE:-0}"

if [[ ! -f "$CLASS_FILE" ]]; then
  echo "coarse class file not found: $CLASS_FILE" >&2
  exit 2
fi
if ! ip -4 -o addr show | awk '{print $4}' | cut -d/ -f1 | grep -qx "$G1_HOST_IP"; then
  echo "host IP $G1_HOST_IP is not assigned on this computer" >&2
  exit 3
fi
if ! ping -c 1 -W 2 "$G1_ROBOT_IP" >/dev/null; then
  echo "G1 is not reachable at $G1_ROBOT_IP" >&2
  exit 4
fi

mkdir -p "$OUT" "$REL"

{
  printf "export RUN_ID=%q\n" "$RUN_ID"
  printf "export OUT=%q\n" "$OUT"
  printf "export REL=%q\n" "$REL"
  printf "export CLASS_FILE=%q\n" "$CLASS_FILE"
  printf "export FQPLANNER_EXPORT=%q\n" "${OUT}/fqplanner_export"
  printf "export G1_HOST_IP=%q\n" "$G1_HOST_IP"
  printf "export G1_ROBOT_IP=%q\n" "$G1_ROBOT_IP"
  printf "export G1_ROBOT_CONFIG=%q\n" \
    "${G1_ROBOT_CONFIG:-configs/robots/g1_d435i_remount_20260731_head_pitch_20260801_floor_candidate.yaml}"
  printf "export G1_INCREMENTAL_SESSION=''\n"
  printf "export G1_COARSE_QUERIES=%q\n" "$G1_COARSE_QUERIES_VALUE"
  printf "export G1_PERSISTENT_STATIC_CLASSES=%q\n" "$G1_PERSISTENT_STATIC_CLASSES_VALUE"
  printf "export G1_INSPECTION_SUPPORT_CLASSES=%q\n" "$G1_INSPECTION_SUPPORT_CLASSES_VALUE"
  printf "export G1_ALLOWED_PARENT_CLASSES=%q\n" "$G1_ALLOWED_PARENT_CLASSES_VALUE"
  printf "export G1_ASSOCIATION_LARGE_OBJECT_CLASSES=%q\n" "$G1_ASSOCIATION_LARGE_OBJECT_CLASSES_VALUE"
  printf "export G1_SCENE_GRAPH_CLASS_MIN_SIMILARITY=%q\n" "$G1_SCENE_GRAPH_CLASS_MIN_SIMILARITY_VALUE"
  printf "export G1_SCENE_GRAPH_CLASS_DBSCAN_EPS=%q\n" "$G1_SCENE_GRAPH_CLASS_DBSCAN_EPS_VALUE"
  printf "export G1_SCENE_GRAPH_CLASS_DBSCAN_MIN_SAMPLES=%q\n" "$G1_SCENE_GRAPH_CLASS_DBSCAN_MIN_SAMPLES_VALUE"
  printf "export G1_SCENE_GRAPH_CLASS_MIN_POINTS=%q\n" "$G1_SCENE_GRAPH_CLASS_MIN_POINTS_VALUE"
  printf "export G1_INSPECTION_ARRIVAL_DISTANCE_M=%q\n" "$G1_INSPECTION_ARRIVAL_DISTANCE_M_VALUE"
  printf "export G1_INSPECTION_ARRIVAL_YAW_DEG=%q\n" "$G1_INSPECTION_ARRIVAL_YAW_DEG_VALUE"
  printf "export G1_ARRIVAL_DISTANCE_M=%q\n" "$G1_ARRIVAL_DISTANCE_M_VALUE"
  printf "export G1_ARRIVAL_YAW_DEG=%q\n" "$G1_ARRIVAL_YAW_DEG_VALUE"
  printf "export G1_ARRIVAL_CONFIRM_SAMPLES=%q\n" "$G1_ARRIVAL_CONFIRM_SAMPLES_VALUE"
  printf "export G1_ARRIVAL_MIN_STABLE_SEC=%q\n" "$G1_ARRIVAL_MIN_STABLE_SEC_VALUE"
  printf "export G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS=%q\n" "$G1_ARRIVAL_MAX_TRANSLATION_SPEED_MPS_VALUE"
  printf "export G1_ARRIVAL_MAX_YAW_SPEED_DEGPS=%q\n" "$G1_ARRIVAL_MAX_YAW_SPEED_DEGPS_VALUE"
  printf "export G1_RERUN_SHOW_FRONTIER_GOAL=%q\n" "$G1_RERUN_SHOW_FRONTIER_GOAL_VALUE"
  printf "export G1_INSPECTION_REQUIRE_CAMERA_COVERAGE=%q\n" "$G1_INSPECTION_REQUIRE_CAMERA_COVERAGE_VALUE"
} >"$ENV_FILE"

chmod 600 "$ENV_FILE"

echo "[g1-session] prepared a new read-only/manual-motion mapping session"
echo "[g1-session] env: $ENV_FILE"
echo "[g1-session] output: $OUT"
echo "[g1-session] relation graph: $REL"
echo "[g1-session] host/G1: $G1_HOST_IP -> $G1_ROBOT_IP"
echo "[g1-session] no robot motion command was sent"
