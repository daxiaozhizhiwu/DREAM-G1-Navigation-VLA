#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${DREAM_HOST_IP:?请设置感知主机地址 DREAM_HOST_IP}"

export ROBOT_CAMERA_CONFIG="${ROBOT_CAMERA_CONFIG:-$ROOT/configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml}"
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC="${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-1}"
export FORMAL_ACCEPTANCE="${FORMAL_ACCEPTANCE:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export DEMO_MODE=incremental-teleop
export G1_INSPECTION_OBJECT_ORDER=table_1
export G1_TABLE_1_REQUIRED_VIEWS=1
export G1_TABLE_2_REQUIRED_VIEWS=0
export G1_POST_INSPECTION_HOLD_SEC=10
export G1_SESSION_NAVIGATION_ROBOT_RADIUS_M="${G1_SESSION_NAVIGATION_ROBOT_RADIUS_M:-0.30}"
export G1_SESSION_NAVIGATION_MIN_STANDOFF_M="${G1_SESSION_NAVIGATION_MIN_STANDOFF_M:-0.40}"
export G1_SESSION_NAVIGATION_MAX_STANDOFF_M="${G1_SESSION_NAVIGATION_MAX_STANDOFF_M:-1.60}"
export G1_SESSION_NAVIGATION_MIN_VIEW_SEPARATION_DEG="${G1_SESSION_NAVIGATION_MIN_VIEW_SEPARATION_DEG:-15}"
export DURATION_SEC="${DURATION_SEC:-1800}"

echo "[big-table-teleop] 人工遥操任务：table_1 两个角度分离观测点。"
echo "[big-table-teleop] 不连接导航主机、不启动 Token/SONIC、不发布运动指令。"
echo "[big-table-teleop] 每次人工到位后自动细检、可乐罐 6D 同步并停留 10 秒。"

exec bash "$ROOT/tools/run_g1_reviewed_demo.sh"
