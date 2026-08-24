#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
OUTPUT="${G1_REVIEWED_INSPECTION_VIEWPOINTS:-$ROOT/configs/navigation/g1_reviewed_inspection_viewpoints.yaml}"

NAVIGATION_MAP_YAML="${G1_VIEWPOINT_NAVIGATION_MAP_YAML:-$ROOT/configs/navigation/active_fixed_map/active_map.yaml}"
NAVIGATION_MAP_CONTRACT="${G1_VIEWPOINT_NAVIGATION_MAP_CONTRACT:-$ROOT/configs/navigation/g1_reviewed_navigation_alignment.json}"

if [[ ! -f "$NAVIGATION_MAP_CONTRACT" ]]; then
  echo "[inspection-viewpoint-review] FAIL-CLOSED: 新固定图尚未完成三地标审核对齐：$NAVIGATION_MAP_CONTRACT" >&2
  echo "[inspection-viewpoint-review] 不允许把旧 bundle 点位或无语义绑定的新点位写入当前地图。" >&2
  exit 2
fi

echo "[inspection-viewpoint-review] 只读本地导航快照；不连接 G1、NX 或导航主机，不发布运动指令。"
echo "[inspection-viewpoint-review] 在实际 LiDAR 导航 OccupancyGrid 上提交 table_1 一点 + table_2 一点及固定朝向。"
echo "[inspection-viewpoint-review] 合同绑定地图内容哈希；换图后旧点位不会被静默复用。"
echo "[inspection-viewpoint-review] 浏览器：http://127.0.0.1:${G1_VIEWPOINT_REVIEW_PORT:-9881}"

args=(
  --bundle "$BUNDLE"
  --output "$OUTPUT"
  --host 127.0.0.1
  --port "${G1_VIEWPOINT_REVIEW_PORT:-9881}"
  --robot-radius-m "${G1_SESSION_NAVIGATION_ROBOT_RADIUS_M:-0.30}"
)
if [[ -n "$NAVIGATION_MAP_YAML" ]]; then
  args+=(
    --navigation-map-yaml "$NAVIGATION_MAP_YAML"
    --require-g1map-sidecar
  )
fi
if [[ -n "$NAVIGATION_MAP_CONTRACT" ]]; then
  args+=(--navigation-map-contract "$NAVIGATION_MAP_CONTRACT")
fi

exec "$PYTHON" "$ROOT/tools/g1_inspection_viewpoint_review_app.py" "${args[@]}"
