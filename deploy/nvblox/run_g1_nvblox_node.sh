#!/usr/bin/env bash
set -eo pipefail

# Run inside the Isaac ROS 3.2 container. This process never publishes robot
# motion commands; it only reconstructs from sensor topics and TF.

export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

MODE="${1:-rgbd}"
ROOT="${DREAM_ROOT:-/workspaces/isaac_ros-dev/DREAM}"
GLOBAL_FRAME="${NVBLOX_GLOBAL_FRAME:-map}"
RGB_TOPIC="${G1_RGB_TOPIC:-/g1_operation/color/image_raw}"
DEPTH_TOPIC="${G1_DEPTH_TOPIC:-/g1_operation/depth/image_rect_raw}"
CAMERA_INFO_TOPIC="${G1_CAMERA_INFO_TOPIC:-/g1_operation/color/camera_info}"
DEPTH_CAMERA_INFO_TOPIC="${G1_DEPTH_CAMERA_INFO_TOPIC:-/g1_operation/depth/camera_info}"
LIDAR_TOPIC="${G1_LIDAR_TOPIC:-/fast_lio2/cloud_registered_body}"
LOG_LEVEL="${NVBLOX_LOG_LEVEL:-info}"
VOXEL_SIZE_M="${NVBLOX_VOXEL_SIZE_M:-}"
MAX_INTEGRATION_DISTANCE_M="${NVBLOX_MAX_INTEGRATION_DISTANCE_M:-}"
UPDATE_MESH_RATE_HZ="${NVBLOX_UPDATE_MESH_RATE_HZ:-}"

source /opt/ros/humble/setup.bash
if [[ -f /workspaces/isaac_ros-dev/install/setup.bash ]]; then
  set +u
  source /workspaces/isaac_ros-dev/install/setup.bash
fi
set -u

case "$MODE" in
  rgbd)
    PROFILE="$ROOT/configs/twin/nvblox_g1_rgbd.yaml"
    USE_DEPTH=true
    USE_COLOR=true
    USE_LIDAR=false
    ;;
  lidar)
    PROFILE="$ROOT/configs/twin/nvblox_g1_mid360.yaml"
    USE_DEPTH=false
    USE_COLOR=false
    USE_LIDAR=true
    ;;
  fused)
    PROFILE="$ROOT/configs/twin/nvblox_g1_rgbd_mid360_fused.yaml"
    USE_DEPTH=true
    USE_COLOR=true
    USE_LIDAR=true
    ;;
  *)
    echo "usage: $0 {rgbd|lidar|fused}" >&2
    exit 2
    ;;
esac

runtime_args=()
if [[ -n "$VOXEL_SIZE_M" ]]; then
  runtime_args+=(-p voxel_size:="$VOXEL_SIZE_M")
fi
if [[ -n "$MAX_INTEGRATION_DISTANCE_M" ]]; then
  runtime_args+=(-p static_mapper.projective_integrator_max_integration_distance_m:="$MAX_INTEGRATION_DISTANCE_M")
fi
if [[ -n "$UPDATE_MESH_RATE_HZ" ]]; then
  runtime_args+=(-p update_mesh_rate_hz:="$UPDATE_MESH_RATE_HZ")
fi

test -f "$PROFILE"
exec ros2 run nvblox_ros nvblox_node --ros-args \
  --params-file "$PROFILE" \
  -p global_frame:="$GLOBAL_FRAME" \
  -p use_depth:="$USE_DEPTH" \
  -p use_color:="$USE_COLOR" \
  -p use_lidar:="$USE_LIDAR" \
  "${runtime_args[@]}" \
  -r camera_0/color/image:="$RGB_TOPIC" \
  -r camera_0/color/camera_info:="$CAMERA_INFO_TOPIC" \
  -r camera_0/depth/image:="$DEPTH_TOPIC" \
  -r camera_0/depth/camera_info:="$DEPTH_CAMERA_INFO_TOPIC" \
  -r pointcloud:="$LIDAR_TOPIC" \
  --log-level "$LOG_LEVEL"
