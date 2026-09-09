#!/usr/bin/env bash
set -Eeo pipefail

package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "$package_dir/.." && pwd)"

source /opt/ros/humble/setup.bash
source "$repo_dir/G1-Nav-master/install/setup.bash"
source "$repo_dir/install/perception_navigation/setup.bash"
set -u

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-50}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
workspace_dir="$(dirname "$repo_dir")"
export PROJECT_LOG_ROOT="${PROJECT_LOG_ROOT:-$workspace_dir/project_logs}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$PROJECT_LOG_ROOT/ros}"
mkdir -p "$ROS_LOG_DIR"

live_nodes="$(timeout 3s ros2 node list 2>/dev/null || true)"
node_pattern='(^|/)(dijkstra_planner|nav2point_sonic|g1_map_localization_gateway|g1_perception_navigation_gateway|operator_console|external_navigation_operator_console|perception_navigation_operator_console)$'
if grep -Eq "$node_pattern" <<<"$live_nodes"; then
  echo "ERROR: another terminal 2 navigation/planning stack is active:" >&2
  grep -E "$node_pattern" <<<"$live_nodes" >&2 || true
  echo "Stop the old terminal 2 before starting this independent branch." >&2
  exit 1
fi

echo "Starting perception-host API navigation terminal 2."
echo "Perception host -> navigation host -> existing Token/SONIC chain."
echo "Local operator unlock and emergency stop remain authoritative."

exec ros2 launch g1_external_navigation \
  perception_host_navigation.launch.py "$@"
