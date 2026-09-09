#!/usr/bin/env bash
set -Eeo pipefail

package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "$package_dir/.." && pwd)"
log_file="$(mktemp /tmp/g1_perception_gateway_smoke.XXXXXX.log)"

source /opt/ros/humble/setup.bash
source "$repo_dir/install/perception_navigation/setup.bash"
set -u

# This test cannot discover NX or the robot and starts only the API gateway.
export ROS_DOMAIN_ID=199
export ROS_LOCALHOST_ONLY=1

ros2 run g1_external_navigation perception_navigation_gateway \
  --ros-args \
  --params-file "$package_dir/config/perception_host_navigation.yaml" \
  >"$log_file" 2>&1 &
gateway_pid=$!

cleanup_gateway() {
  kill "$gateway_pid" 2>/dev/null || true
  wait "$gateway_pid" 2>/dev/null || true
}
trap cleanup_gateway EXIT

python3 "$package_dir/test/perception_contract_smoke.py"
cleanup_gateway
trap - EXIT

sed -n '1,180p' "$log_file"
echo "Isolated perception-host contract test complete: $log_file"
