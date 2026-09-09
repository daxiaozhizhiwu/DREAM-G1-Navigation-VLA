#!/usr/bin/env bash
set -eo pipefail

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
PREPARED_MAP="$ROOT/assets/twin/scene_evidence/new_point_20260806/map_evidence_voxel_0100mm.npz"
if [[ -f "$PREPARED_MAP" ]]; then
  DEFAULT_MAP="$PREPARED_MAP"
else
  DEFAULT_MAP="/home/fq/point_mesh/data/new_point.pcd"
fi
USE_POINTCLOUD_FALLBACK="${USE_POINTCLOUD_FALLBACK:-}"
if [[ -z "$USE_POINTCLOUD_FALLBACK" ]]; then
  if [[ -n "${NVBLOX_MESH_ENDPOINT:-}" ]]; then
    USE_POINTCLOUD_FALLBACK=0
  else
    USE_POINTCLOUD_FALLBACK=1
  fi
fi
if [[ "$USE_POINTCLOUD_FALLBACK" != 0 && "$USE_POINTCLOUD_FALLBACK" != 1 ]]; then
  echo "USE_POINTCLOUD_FALLBACK must be 0 or 1" >&2
  exit 2
fi
MAP_POINTCLOUD="${MAP_POINTCLOUD:-$DEFAULT_MAP}"
SCENE_EVIDENCE_PORT="${SCENE_EVIDENCE_PORT:-56040}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_active_scene_twin_$STAMP}"

if [[ "$USE_POINTCLOUD_FALLBACK" == 1 && ! -f "$MAP_POINTCLOUD" ]]; then
  echo "Scene bootstrap map not found: $MAP_POINTCLOUD" >&2
  exit 2
fi
if [[ -e "$OUT" ]]; then
  echo "refusing existing output directory: $OUT" >&2
  exit 2
fi
mkdir -p "$OUT"

bridge_pid=""
cleanup() {
  trap - EXIT INT TERM
  if [[ -n "$bridge_pid" ]]; then
    kill "$bridge_pid" 2>/dev/null || true
    wait "$bridge_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$USE_POINTCLOUD_FALLBACK" == 1 ]]; then
  export MAP_POINTCLOUD
else
  unset MAP_POINTCLOUD
fi
export MAP_POINTCLOUD_VOXEL_M="${MAP_POINTCLOUD_VOXEL_M:-0.10}"
export MAP_POINTCLOUD_MAX_POINTS="${MAP_POINTCLOUD_MAX_POINTS:-180000}"
export MAP_POINTCLOUD_POINT_SIZE_M="${MAP_POINTCLOUD_POINT_SIZE_M:-0.04}"
export ADD_TABLE="${ADD_TABLE:-1}"
export TABLE_CENTER_X_M="${TABLE_CENTER_X_M:-0.8}"
export TABLE_CENTER_Y_M="${TABLE_CENTER_Y_M:-0.0}"
export TABLE_TOP_Z_M="${TABLE_TOP_Z_M:-0.74}"
export TABLE_COLLISION_PROXY="${TABLE_COLLISION_PROXY:-1}"

if [[ -n "${ACTIVE_MAP_TOPIC:-}" ]]; then
  if [[ -f /opt/ros/humble/setup.bash ]]; then
    # The bridge uses the host ROS graph only for registered point-cloud input.
    # Sourcing here keeps static-map-only runs independent of ROS.
    source /opt/ros/humble/setup.bash
  fi
  bridge_args=(
    --ros-pointcloud-topic "$ACTIVE_MAP_TOPIC"
    --bind-endpoint "tcp://0.0.0.0:$SCENE_EVIDENCE_PORT"
    --voxel-size-m "$MAP_POINTCLOUD_VOXEL_M"
    --maximum-points "$MAP_POINTCLOUD_MAX_POINTS"
    --publish-hz "${ACTIVE_MAP_PUBLISH_HZ:-2.0}"
    --report "$OUT/scene_evidence_bridge_report.json"
  )
  if [[ "$USE_POINTCLOUD_FALLBACK" == 1 ]]; then
    bridge_args+=(--pcd "$MAP_POINTCLOUD")
  fi
  IFS=',' read -ra frame_ids <<< "${ACTIVE_MAP_FRAME_IDS:-map,camera_init}"
  for frame_id in "${frame_ids[@]}"; do
    bridge_args+=(--accepted-frame-id "$frame_id")
  done
  "$DREAM_PYTHON" "$ROOT/tools/run_scene_evidence_bridge.py" \
    "${bridge_args[@]}" > "$OUT/scene_evidence_bridge.log" 2>&1 &
  bridge_pid=$!
  export SCENE_EVIDENCE_ENDPOINT="tcp://127.0.0.1:$SCENE_EVIDENCE_PORT"
fi

echo "Output: $OUT"
if [[ "$USE_POINTCLOUD_FALLBACK" == 1 ]]; then
  echo "Static point-cloud fallback: $MAP_POINTCLOUD (visual-only, no collision)"
else
  echo "Static point-cloud fallback: disabled"
fi
if [[ -n "${NVBLOX_MESH_ENDPOINT:-}" ]]; then
  echo "Incremental nvblox Mesh: $NVBLOX_MESH_ENDPOINT (visual-only, no collision)"
fi
if [[ "${ADD_ROUND_TABLE_DEMO:-0}" == 1 ]]; then
  echo "Table: procedural white round pedestal for table2 (visual-only)"
elif [[ "$ADD_TABLE" == 1 ]]; then
  echo "Table: breakfast_table/nvoqyl with hidden box collision proxy"
else
  echo "Table: disabled"
fi
if [[ -n "${ACTIVE_MAP_TOPIC:-}" ]]; then
  echo "Incremental registered cloud: $ACTIVE_MAP_TOPIC -> $SCENE_EVIDENCE_ENDPOINT"
else
  echo "Incremental registered cloud disabled; set ACTIVE_MAP_TOPIC=/cloud_registered to enable it."
fi

export OUT="$OUT/live"
bash "$ROOT/tools/run_g1_live_twin_display.sh"
