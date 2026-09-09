#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"

if [[ ! -f "$ROS_SETUP" ]]; then
  echo "ROS 2 Humble not found at $ROS_SETUP" >&2
  echo "Install ROS 2 Humble before running this script." >&2
  exit 1
fi

sudo apt-get update
sudo apt-get install -y \
  gnome-terminal \
  iproute2 \
  iputils-ping \
  openssh-client \
  python3-colcon-common-extensions \
  python3-lark \
  python3-msgpack \
  python3-numpy \
  python3-opencv \
  python3-pytest \
  python3-yaml \
  python3-zmq \
  python3-tk \
  rsync \
  ros-humble-ament-index-python \
  ros-humble-geometry-msgs \
  ros-humble-nav-msgs \
  ros-humble-robot-state-publisher \
  ros-humble-rmw-fastrtps-cpp \
  ros-humble-rviz2 \
  ros-humble-sensor-msgs \
  ros-humble-sensor-msgs-py \
  ros-humble-slam-toolbox \
  ros-humble-std-msgs \
  ros-humble-tf2-ros \
  ros-humble-visualization-msgs \
  tmux

set +u
source "$ROS_SETUP"
set -u

cd "$PROJECT_ROOT/g1pilot_ros"
colcon --log-base log-humble build \
  --packages-select g1pilot \
  --symlink-install \
  --build-base build-humble \
  --install-base install-humble

echo "Workstation setup complete."
echo "Next: NX_HOST=<nx-ip> bash $PROJECT_ROOT/scripts/validate_connection.sh network"
