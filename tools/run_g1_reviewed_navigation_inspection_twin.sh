#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
: "${DREAM_HOST_IP:?请设置感知主机有线/Wi-Fi 地址 DREAM_HOST_IP}"
: "${DISPATCH_ENABLE_FILE:?请设置本次会话专用 DISPATCH_ENABLE_FILE；启动时必须不存在}"
: "${DREAM_NAVIGATION_LIVE_API_ACK:?请设置正式高层接口安全确认}"

if [[ "$DREAM_NAVIGATION_LIVE_API_ACK" != OFFICIAL_HIGH_LEVEL_API_AND_PHYSICAL_ESTOP_READY ]]; then
  echo "[reviewed-navigation] FAIL-CLOSED: 高层接口安全确认字符串不正确。" >&2
  exit 2
fi
if [[ -e "$DISPATCH_ENABLE_FILE" ]]; then
  echo "[reviewed-navigation] FAIL-CLOSED: 发现旧派发门，请在软件急停锁定后先人工删除：$DISPATCH_ENABLE_FILE" >&2
  exit 2
fi

keepouts="${G1_SESSION_KEEPOUTS:-$ROOT/configs/navigation/g1_reviewed_session_keepouts.yaml}"
test_unreviewed="${G1_NAVIGATION_TEST_ALLOW_UNREVIEWED_2D_MAP:-0}"
"$PYTHON" - "$keepouts" "$test_unreviewed" <<'PY'
import sys
from pathlib import Path
import yaml

path = Path(sys.argv[1]).expanduser().resolve()
test_unreviewed = sys.argv[2] == "1"
payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
polygons = payload.get("polygons_reviewed_map") or []
if (payload.get("operator_reviewed") is not True or not polygons) and not test_unreviewed:
    raise SystemExit(
        "[reviewed-navigation] FAIL-CLOSED: 玻璃/禁行区尚未由操作员审核；"
        f"请先完成 {path}，不能由程序猜测。"
    )
if test_unreviewed:
    print("[reviewed-navigation] TEST-ONLY：keepout 审核已旁路；使用现有 2D 图且未知区仍禁止通行")
else:
    print(f"[reviewed-navigation] keepout 审核通过：{len(polygons)} 个多边形")
PY

export ROBOT_CAMERA_CONFIG="${ROBOT_CAMERA_CONFIG:-$ROOT/configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml}"
export ALLOW_UNVALIDATED_CAMERA_EXTRINSIC="${ALLOW_UNVALIDATED_CAMERA_EXTRINSIC:-1}"
export FORMAL_ACCEPTANCE="${FORMAL_ACCEPTANCE:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export DURATION_SEC="${DURATION_SEC:-1800}"
export G1_REUSE_NAVIGATION_TERMINAL1=1
export DEMO_MODE=incremental-navigation-live

echo "[reviewed-navigation] 复用已就绪的导航终端 1 和感知主机接口专用终端 2。"
if [[ -n "${G1_BIG_TABLE_AUTONOMY_ACK:-}" ]]; then
  echo "[reviewed-navigation] Token/SONIC 与派发门由外层一键编排在全部安全门禁通过后自动启动/创建。"
else
  echo "[reviewed-navigation] 本子命令不启动 Token/SONIC，也不会自行创建派发门。"
fi
exec bash "$ROOT/tools/run_g1_reviewed_demo.sh"
