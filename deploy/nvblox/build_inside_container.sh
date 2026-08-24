#!/usr/bin/env bash
set -eo pipefail

# Run inside the Isaac ROS 3.2 dev container after mounting this DREAM tree.

ISAAC_ROS_WS="${ISAAC_ROS_WS:-/workspaces/isaac_ros-dev}"
source /opt/ros/humble/setup.bash
set -u
cd "$ISAAC_ROS_WS"

retry() {
  local max_attempts="$1"
  shift
  local attempt=1
  until "$@"; do
    if (( attempt >= max_attempts )); then
      return 1
    fi
    echo "Command failed (attempt ${attempt}/${max_attempts}); retrying..." >&2
    attempt=$((attempt + 1))
    sleep 2
  done
}

# Keep transient mirror failures recoverable while still failing closed after
# a bounded number of attempts. This also applies to apt invoked by rosdep.
printf '%s\n' \
  'Acquire::Retries "5";' \
  'Acquire::http::Timeout "30";' \
  'Acquire::https::Timeout "30";' \
  | sudo tee /etc/apt/apt.conf.d/80-isaac-ros-retries >/dev/null
retry 3 sudo apt-get update
retry 3 sudo apt-get install -y python3-numpy python3-zmq ros-humble-rosbag2-storage-mcap
retry 3 rosdep update
rosdep install -i -r \
  --from-paths "$ISAAC_ROS_WS/src/isaac_ros_nvblox" \
  --rosdistro humble -y
colcon build --symlink-install \
  --base-paths "$ISAAC_ROS_WS/src/isaac_ros_nvblox" \
  --packages-up-to isaac_ros_nvblox
# Colcon-generated setup files may inspect optional shell variables such as
# COLCON_TRACE. Temporarily disable nounset while loading the overlay, then
# restore fail-closed shell behaviour for the interface checks below.
set +u
source "$ISAAC_ROS_WS/install/setup.bash"
set -u
ros2 pkg prefix nvblox_ros
ros2 interface show nvblox_msgs/msg/Mesh
