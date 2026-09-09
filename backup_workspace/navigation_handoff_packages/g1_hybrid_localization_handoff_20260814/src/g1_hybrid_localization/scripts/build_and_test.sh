#!/usr/bin/env bash
set -euo pipefail
source /opt/ros/humble/setup.bash
workspace="${1:-$PWD}"
cd "$workspace"
colcon build --symlink-install --packages-select g1_hybrid_localization
source install/setup.bash
python3 -m pytest -q src/g1_hybrid_localization/test/test_scan_matcher.py
