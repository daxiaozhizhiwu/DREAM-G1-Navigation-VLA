#!/usr/bin/env bash
set -Eeo pipefail

package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "$package_dir/.." && pwd)"

source /opt/ros/humble/setup.bash
if [[ ! -f "$repo_dir/G1-Nav-master/install/setup.bash" ]]; then
  echo "ERROR: build the existing g1pilot package first." >&2
  exit 1
fi
source "$repo_dir/G1-Nav-master/install/setup.bash"
set -u

colcon --log-base "$repo_dir/log/perception_navigation" build \
  --base-paths "$package_dir" \
  --packages-select g1_external_navigation \
  --symlink-install \
  --build-base "$repo_dir/build/perception_navigation" \
  --install-base "$repo_dir/install/perception_navigation"

echo "Perception-host navigation API build complete."
echo "The existing g1pilot source and installed motion chain were not rebuilt."
