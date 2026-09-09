#!/usr/bin/env bash
set -Eeo pipefail

package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "$package_dir/.." && pwd)"

source /opt/ros/humble/setup.bash
source "$repo_dir/G1-Nav-master/install/setup.bash"
source "$repo_dir/install/map_localization/setup.bash"
set -u

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-50}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
workspace_dir="$(dirname "$repo_dir")"
export PROJECT_LOG_ROOT="${PROJECT_LOG_ROOT:-$workspace_dir/project_logs}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$PROJECT_LOG_ROOT/ros}"
mkdir -p "$ROS_LOG_DIR"

live_nodes="$(timeout 3s ros2 node list 2>/dev/null || true)"
if grep -Eq '(^|/)(dijkstra_planner|nav2point_sonic|g1_map_localization_gateway|operator_console|external_navigation_operator_console)$' \
    <<<"$live_nodes"; then
  echo "ERROR: an existing terminal 2 navigation/planning node is active:" >&2
  grep -E '(^|/)(dijkstra_planner|nav2point_sonic|g1_map_localization_gateway|operator_console|external_navigation_operator_console)$' \
    <<<"$live_nodes" >&2 || true
  echo "Stop the old terminal 2 before starting external navigation." >&2
  exit 1
fi

echo "Starting the existing operator console with three map/localization modes."
echo "Do not run the standard navigation terminal 2 at the same time."
echo "The local operator must still unlock automatic motion explicitly."

exec ros2 launch g1_external_navigation external_navigation.launch.py "$@"
