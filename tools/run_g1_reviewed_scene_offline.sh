#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
RERUN_BIN="${RERUN_BIN:-/home/dream/miniforge3/envs/dream/bin/rerun}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUTPUT_DIR:-$ROOT/debug/g1_reviewed_scene_offline_$STAMP}"

if [[ "${OMNI_KIT_ACCEPT_EULA:-}" != YES ]]; then
  echo "[reviewed-scene] Set OMNI_KIT_ACCEPT_EULA=YES after accepting the NVIDIA EULA." >&2
  exit 2
fi
if [[ -e "$OUT" ]]; then
  echo "[reviewed-scene] refusing existing output: $OUT" >&2
  exit 2
fi
if [[ ! -x "$RERUN_BIN" ]]; then
  echo "[reviewed-scene] Rerun executable missing: $RERUN_BIN" >&2
  exit 2
fi

mkdir -p "$OUT"
printf '%s\n' "$$" > "$OUT/launcher.pid"
printf '%s\n' "$OUT" > /tmp/g1_reviewed_scene_offline_current
echo "[reviewed-scene] 纯离线审查：不执行 SSH、ROS、重定位、导航、FoundationPose 或 G1 状态订阅。"
mapfile -t review_context < <(
  "$DREAM_PYTHON" - "$BUNDLE" <<'PY'
import json, sys
from pathlib import Path

bundle = json.load(open(sys.argv[1], encoding="utf-8"))
source = Path(bundle["source_run_dir"]).expanduser().resolve()
rrd = source / "twin/active_object/twin/live/rerun/g1_live_fk.rrd"
semantic_candidates = sorted((source / "semantic").glob("*/rgb_latest.png"))
semantic = semantic_candidates[-1].parent if semantic_candidates else source / "semantic"
revision = int(bundle.get("created_from_review_revision") or 0)
relation = source / "manual_review/revisions" / f"rev_{revision:04d}" / "scene_graph.png"
if not relation.is_file():
    relation = semantic / "scene_graph/scene_graph.png"
mesh = Path(
    ((bundle.get("artifacts") or {}).get("reviewed_nvblox_mesh") or {}).get("path", "")
).expanduser().resolve()
for value in (source, rrd, semantic, relation, mesh):
    print(value)
PY
)
SOURCE_RUN="${review_context[0]}"
SOURCE_RRD="${review_context[1]}"
SOURCE_SEMANTIC="${review_context[2]}"
SOURCE_RELATION_IMAGE="${review_context[3]}"
SOURCE_REVIEWED_MESH="${review_context[4]}"
"$DREAM_PYTHON" "$ROOT/tools/export_g1_reviewed_scene_preview.py" \
  --bundle "$BUNDLE" \
  --output-dir "$OUT/assets" \
  --maximum-points "${REVIEW_MAXIMUM_POINTS:-350000}" \
  > "$OUT/export.log"

if [[ -f "$SOURCE_REVIEWED_MESH" ]]; then
  echo "[reviewed-scene] 复用审核包中的最终 nvblox 三角网格（不是点球替代）。"
  ln -s "$SOURCE_REVIEWED_MESH" "$OUT/assets/reviewed_nvblox_mesh.npz"
  printf 'reused reviewed mesh: %s\n' "$SOURCE_REVIEWED_MESH" > "$OUT/mesh_extract.log"
else
  if [[ ! -f "$SOURCE_RRD" ]]; then
    echo "[reviewed-scene] previous nvblox Rerun recording missing: $SOURCE_RRD" >&2
    exit 2
  fi
  echo "[reviewed-scene] 从上次正式记录恢复最终 nvblox 三角网格（不是点球替代）。"
  "$DREAM_PYTHON" "$ROOT/tools/extract_nvblox_mesh_from_rerun.py" \
    --recording "$SOURCE_RRD" \
    --output "$OUT/assets/reviewed_nvblox_mesh.npz" \
    --report "$OUT/assets/reviewed_nvblox_mesh.json" \
    > "$OUT/mesh_extract.log"
fi

"$DREAM_PYTHON" "$ROOT/tools/visualize_scene_graph_in_rerun.py" \
  --map "$OUT/assets/reviewed_semantic_preview.npz" \
  --scene-graph-dir "$OUT/assets" \
  --output-rrd "$OUT/reviewed_perception.rrd" \
  --max-map-points "${REVIEW_MAXIMUM_POINTS:-350000}" \
  --show-object-labels \
  --perception-layout \
  --rgb-image "$SOURCE_SEMANTIC/rgb_latest.png" \
  --semantic-map-image "$SOURCE_SEMANTIC/live_map_latest.png" \
  --lidar-map-image "$SOURCE_SEMANTIC/lidar_nav_map_latest.pgm" \
  --relation-image "$SOURCE_RELATION_IMAGE" \
  > "$OUT/rerun_export.log"

"$RERUN_BIN" "$OUT/reviewed_perception.rrd" \
  > "$OUT/rerun_viewer.log" 2>&1 &
rerun_pid=$!
printf '%s\n' "$rerun_pid" > "$OUT/rerun.pid"

cleanup() {
  trap - EXIT INT TERM
  if [[ -n "${rerun_pid:-}" ]]; then
    kill "$rerun_pid" 2>/dev/null || true
    wait "$rerun_pid" 2>/dev/null || true
  fi
  rm -f /tmp/g1_reviewed_scene_offline_current
}
trap cleanup EXIT INT TERM

echo "[reviewed-scene] 原 DREAM 感知布局 Rerun 已打开；该记录也是下次增量会话的初始上下文。"
echo "[reviewed-scene] 正在打开无机器人的 OmniGibson：历史 nvblox Mesh + 粗物体框 + table_1 方桌资产。"
echo "[reviewed-scene] 关闭方式：在本终端按 Ctrl+C；输出目录：$OUT"

cd "$ROOT"
OMNI_KIT_ACCEPT_EULA=YES conda run --no-capture-output -n isaacsim51 \
  python "$ROOT/tools/run_g1_reviewed_scene_omnigibson.py" \
  --preview "$OUT/assets/reviewed_semantic_preview.npz" \
  --mesh "$OUT/assets/reviewed_nvblox_mesh.npz" \
  --scene-objects "$OUT/assets/scene_objects.json" \
  --output-dir "$OUT/omnigibson" \
  --duration-sec "${DURATION_SEC:-1800}" \
  2>&1 | tee "$OUT/omnigibson.log"
