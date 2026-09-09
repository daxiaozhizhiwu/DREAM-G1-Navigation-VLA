#!/usr/bin/env bash
set -euo pipefail

# Prepare a pinned Isaac ROS 3.2 / ROS Humble workspace without modifying the
# existing DREAM, FoundationPose, Isaac Sim, or OmniGibson environments.

ACTION="${1:-check}"
ISAAC_ROS_WS="${ISAAC_ROS_WS:-/home/fq/isaac_ros_ws}"
DREAM_ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
COMMON_REPO="$ISAAC_ROS_WS/src/isaac_ros_common"
NVBLOX_REPO="$ISAAC_ROS_WS/src/isaac_ros_nvblox"
RELEASE="${ISAAC_ROS_RELEASE:-release-3.2}"

check_host() {
  source /etc/os-release
  printf 'os=%s\n' "$PRETTY_NAME"
  printf 'arch=%s\n' "$(uname -m)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  if ! command -v docker >/dev/null 2>&1; then
    echo "BLOCKED: docker is not installed. Install Docker Engine and NVIDIA Container Toolkit with sudo." >&2
    return 3
  fi
  docker --version
  if ! docker info >/dev/null 2>&1; then
    echo "BLOCKED: current user cannot access the Docker daemon." >&2
    return 4
  fi
  docker run --rm --gpus all ubuntu:22.04 nvidia-smi >/dev/null
  echo "PASS: Docker GPU access is available."
}

prepare_sources() {
  mkdir -p "$ISAAC_ROS_WS/src"
  if [[ ! -d "$COMMON_REPO/.git" ]]; then
    git clone --depth 1 --branch "$RELEASE" \
      https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_common.git "$COMMON_REPO"
  fi
  if [[ ! -d "$NVBLOX_REPO/.git" ]]; then
    git clone --depth 1 --recursive --branch "$RELEASE" \
      https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox.git "$NVBLOX_REPO"
  fi
  printf 'workspace=%s\nrelease=%s\n' "$ISAAC_ROS_WS" "$RELEASE"
  git -C "$COMMON_REPO" rev-parse HEAD
  git -C "$NVBLOX_REPO" rev-parse HEAD
  echo "Sources prepared. Build inside the official Isaac ROS dev container:"
  echo "  $COMMON_REPO/scripts/run_dev.sh -d $ISAAC_ROS_WS -a '-v $DREAM_ROOT:/workspaces/isaac_ros-dev/DREAM:rw'"
  echo "  bash /workspaces/isaac_ros-dev/DREAM/deploy/nvblox/build_inside_container.sh"
}

case "$ACTION" in
  check) check_host ;;
  prepare) prepare_sources ;;
  all)
    check_host
    prepare_sources
    ;;
  *)
    echo "usage: $0 {check|prepare|all}" >&2
    exit 2
    ;;
esac
