#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DREAM_HOST_IP:?请设置感知主机有线/Wi-Fi 地址 DREAM_HOST_IP}"

export ROBOT_CAMERA_CONFIG="${ROBOT_CAMERA_CONFIG:-$ROOT/configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml}"
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC="${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-1}"
export FORMAL_ACCEPTANCE="${FORMAL_ACCEPTANCE:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export DURATION_SEC="${DURATION_SEC:-1800}"
export DEMO_MODE=incremental-teleop

echo "[reviewed-teleop] 大桌 3 视角→小桌 1 视角；运动权仅属于独立人工遥控器。"
echo "[reviewed-teleop] 发现可乐罐后保持该点，直到 mesh 注册和首个 map_T_object 完成。"
exec bash "$ROOT/tools/run_g1_reviewed_demo.sh"
