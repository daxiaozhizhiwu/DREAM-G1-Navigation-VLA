#!/usr/bin/env bash
set -Eeuo pipefail

# High-recall coarse mapping capture for later manual 3-D bounding-box review.
# It intentionally does not run DashScope fine inspection or create fine nodes.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Local twin services use fixed server ports outside Linux's ephemeral range.
export RGBD_RELAY_PORT="${RGBD_RELAY_PORT:-26120}"
export RGBD_CONTROL_PORT="${RGBD_CONTROL_PORT:-26121}"
export RGBD_FANOUT_ENDPOINT="${RGBD_FANOUT_ENDPOINT:-tcp://127.0.0.1:26122}"
export FOUNDATIONPOSE_STATE_ENDPOINT="${FOUNDATIONPOSE_STATE_ENDPOINT:-tcp://127.0.0.1:26123}"
export FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT="${FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT:-tcp://127.0.0.1:26124}"
export TRACKED_STATE_ENDPOINT="${TRACKED_STATE_ENDPOINT:-tcp://127.0.0.1:26125}"
export MANIPULATION_BIND_ENDPOINT="${MANIPULATION_BIND_ENDPOINT:-tcp://0.0.0.0:26126}"
export ATTACHMENT_EVENT_ENDPOINT="${ATTACHMENT_EVENT_ENDPOINT:-tcp://0.0.0.0:26127}"
export FOUNDATIONPOSE_HEALTH_ENDPOINT="${FOUNDATIONPOSE_HEALTH_ENDPOINT:-tcp://127.0.0.1:26128}"
export FAULT_BIND_ENDPOINT="${FAULT_BIND_ENDPOINT:-tcp://0.0.0.0:26129}"
export FAULT_OUTPUT_ENDPOINT="${FAULT_OUTPUT_ENDPOINT:-tcp://127.0.0.1:26129}"
export G1_FK_PORT="${G1_FK_PORT:-26031}"
export NVBLOX_MESH_BIND_ENDPOINT="${NVBLOX_MESH_BIND_ENDPOINT:-tcp://0.0.0.0:26050}"
export NVBLOX_MESH_ENDPOINT="${NVBLOX_MESH_ENDPOINT:-tcp://127.0.0.1:26050}"

export G1_COARSE_REVIEW_ONLY=1
export ENABLE_FINE_INSPECTION=0
export SEMANTIC_CLASS_FILE="${SEMANTIC_CLASS_FILE:-${SCRIPT_DIR}/../configs/scene_graph/g1_coarse_review_fixtures_20260812.txt}"

echo "[coarse-review] object allowlist: table, chair, fridge, cabinet, fan, television"
echo "[coarse-review] fine inspection: disabled; no DashScope key is required"
echo "[coarse-review] outputs retain semantic_map.pkl, 3-D PLY, bounding boxes, scene graph, nvblox Mesh and Rerun records"

exec bash "${SCRIPT_DIR}/run_g1_complete_teleop_twin.sh"
