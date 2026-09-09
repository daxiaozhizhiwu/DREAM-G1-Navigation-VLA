#!/usr/bin/env bash
set -Eeo pipefail

package_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
repo_dir="$(cd "$package_dir/.." && pwd)"

source /opt/ros/humble/setup.bash
colcon --log-base "$repo_dir/G1-Nav-master/log" build \
  --base-paths "$repo_dir/G1-Nav-master" \
  --packages-select g1pilot \
  --symlink-install \
  --build-base "$repo_dir/G1-Nav-master/build" \
  --install-base "$repo_dir/G1-Nav-master/install"
source "$repo_dir/G1-Nav-master/install/setup.bash"
set -u

colcon --log-base "$repo_dir/log/map_localization" build \
  --base-paths "$package_dir" \
  --packages-select g1_external_navigation \
  --symlink-install \
  --build-base "$repo_dir/build/map_localization" \
  --install-base "$repo_dir/install/map_localization"

echo "Existing operator console + three-mode localization extension build complete."
