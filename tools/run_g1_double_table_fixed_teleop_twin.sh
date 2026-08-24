#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
VIEWPOINTS="${G1_REVIEWED_INSPECTION_VIEWPOINTS:-$ROOT/configs/navigation/g1_reviewed_inspection_viewpoints.yaml}"
: "${DREAM_HOST_IP:?请设置感知主机地址 DREAM_HOST_IP}"

"$PYTHON" "$ROOT/tools/validate_g1_reviewed_inspection_viewpoints.py" \
  --bundle "$BUNDLE" --viewpoints "$VIEWPOINTS"

export ROBOT_CAMERA_CONFIG="${ROBOT_CAMERA_CONFIG:-$ROOT/configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml}"
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC="${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-1}"
export FORMAL_ACCEPTANCE="${FORMAL_ACCEPTANCE:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export G1_FIXED_COARSE_BUNDLE="$BUNDLE"
export G1_REVIEWED_INSPECTION_VIEWPOINTS="$VIEWPOINTS"
export DEMO_MODE=incremental-teleop
export G1_INSPECTION_OBJECT_ORDER=table_1,table_2
export G1_TABLE_1_REQUIRED_VIEWS=1
export G1_TABLE_2_REQUIRED_VIEWS=1
export G1_POST_INSPECTION_HOLD_SEC=10
export DURATION_SEC="${DURATION_SEC:-1800}"

echo "[double-table-teleop] 人工按 table_1 V1→table_2 V1 遥操；程序不发布运动指令。"
exec bash "$ROOT/tools/run_g1_reviewed_demo.sh"
