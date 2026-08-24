#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
MAP_YAML="${G1_FIXED_NAVIGATION_MAP_YAML:-$ROOT/configs/navigation/active_fixed_map/active_map.yaml}"
CONTROL_POINTS="${G1_REVIEWED_NAVIGATION_CONTROL_POINTS:-$ROOT/configs/navigation/g1_reviewed_navigation_alignment_control_points.json}"
ALIGNMENT="${G1_REVIEWED_NAVIGATION_ALIGNMENT:-$ROOT/configs/navigation/g1_reviewed_navigation_alignment.json}"

echo "[alignment-review] 只读两张冻结地图，不连接 G1/NX/ROS，不发布运动。"
echo "[alignment-review] 请在左右图上标出三个相同、分散、非共线的固定物理角点。"
echo "[alignment-review] 浏览器：http://127.0.0.1:${G1_ALIGNMENT_REVIEW_PORT:-9880}"

args=(
  "$ROOT/tools/g1_reviewed_navigation_alignment_review_app.py"
  --bundle "$BUNDLE"
  --navigation-map-yaml "$MAP_YAML"
  --control-points-output "$CONTROL_POINTS"
  --output "$ALIGNMENT"
  --host 127.0.0.1
  --port "${G1_ALIGNMENT_REVIEW_PORT:-9880}"
)
if [[ "${G1_ALIGNMENT_REVIEW_NO_BROWSER:-0}" == 1 ]]; then
  args+=(--no-browser)
fi

exec "$PYTHON" "${args[@]}"
