#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUTPUT_DIR:-$ROOT/debug/g1_reviewed_navigation_all_${STAMP}}"
KEEP_OUTS="${G1_SESSION_KEEPOUTS:-$ROOT/configs/navigation/g1_reviewed_session_keepouts.yaml}"
TEST_MAP_MODE="${G1_NAVIGATION_TEST_MODE:-}"
AUTOMATIC_ACK="${G1_DOUBLE_TABLE_AUTONOMY_ACK:-${G1_BIG_TABLE_AUTONOMY_ACK:-}}"
DIRECTION_RECORD="${DIRECTION_VALIDATION_RECORD:-$ROOT/debug/g1_direction_validation_latest.json}"

: "${DREAM_HOST_IP:?请设置感知主机地址 DREAM_HOST_IP}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  : "${SONIC_REAL_CONTROL_ACK:?仅在实体急停、保护人员和场地就绪后设置 PHYSICAL_ESTOP_READY}"
  if [[ "$SONIC_REAL_CONTROL_ACK" != PHYSICAL_ESTOP_READY ]]; then
    echo "[reviewed-all] FAIL-CLOSED: SONIC_REAL_CONTROL_ACK 不正确。" >&2
    exit 2
  fi
fi
if [[ -n "$TEST_MAP_MODE" && "$TEST_MAP_MODE" != UNREVIEWED_2D_MAP_WITH_PHYSICAL_ESTOP ]]; then
  echo "[reviewed-all] FAIL-CLOSED: G1_NAVIGATION_TEST_MODE 值不正确。" >&2
  exit 2
fi
if [[ -n "$AUTOMATIC_ACK" && "$AUTOMATIC_ACK" != BIG_TABLE_ONE_VIEW_AUTONOMY_WITH_PHYSICAL_ESTOP_READY && "$AUTOMATIC_ACK" != DOUBLE_TABLE_1_PLUS_1_AUTONOMY_WITH_PHYSICAL_ESTOP_READY ]]; then
  echo "[reviewed-all] FAIL-CLOSED: 自动细检确认字符串不正确。" >&2
  exit 2
fi

dispatch_file="$OUT/control/double_table_dispatch.enable"
if [[ -e "$dispatch_file" ]]; then
  echo "[reviewed-all] FAIL-CLOSED: 新会话路径中不应存在派发门：$dispatch_file" >&2
  exit 2
fi

args=(
  /usr/bin/python3
  "$ROOT/tools/g1_reviewed_navigation_all_from_perception_host.py"
  --duration-sec "${DURATION_SEC:-1800}"
  --output-dir "$OUT/navigation_runtime"
  --complete-output-dir "$OUT/complete_stack"
  --dispatch-enable-file "$dispatch_file"
  --keepouts "$KEEP_OUTS"
  --nav-host "${NAV_HOST:-192.168.0.194}"
  --nav-user "${NAV_USER:-lgj_4090}"
  --nav-ssh-key "${NAV_SSH_KEY:-/home/fq/.ssh/id_ed25519}"
  --nx-host "${NX_HOST:-192.168.0.240}"
  --nx-user "${NX_USER:-dev}"
  --remote-root "${NAV_RUNTIME_ROOT:-/home/lgj_4090/文档/sonic_wbc/g1-navigation-runtime}"
  --navigation-project-root "${NAV_PROJECT_ROOT:-/home/lgj_4090/文档/sonic_wbc/GR00T-WholeBodyControl}"
  --real-control-ack "${SONIC_REAL_CONTROL_ACK:-}"
  --complete-ready-timeout-sec "${FULL_STACK_READY_TIMEOUT_SEC:-900}"
)
if [[ -f "$DIRECTION_RECORD" ]]; then
  args+=(--direction-validation-record "$DIRECTION_RECORD")
fi
if [[ -n "$AUTOMATIC_ACK" ]]; then
  args+=(
    --automatic-inspection-ack "$AUTOMATIC_ACK"
    --automatic-dispatch-ready-timeout-sec "${AUTOMATIC_DISPATCH_READY_TIMEOUT_SEC:-300}"
  )
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  args+=(--dry-run)
fi
if [[ "$TEST_MAP_MODE" == UNREVIEWED_2D_MAP_WITH_PHYSICAL_ESTOP ]]; then
  args+=(--allow-unreviewed-2d-map-test --allow-stale-terminal1-restart-test)
  export G1_NAVIGATION_TEST_ALLOW_UNREVIEWED_2D_MAP=1
  export REQUIRE_REVIEWED_KEEPOUTS=0
  export G1_SESSION_NAVIGATION_CONTRACT_READY_TIMEOUT_SEC="${G1_SESSION_NAVIGATION_CONTRACT_READY_TIMEOUT_SEC:-900}"
  export G1_SESSION_NAVIGATION_STARTUP_TIMEOUT_SEC="${G1_SESSION_NAVIGATION_STARTUP_TIMEOUT_SEC:-930}"
  export G1_SESSION_NAVIGATION_MAX_MAP_AGE_SEC="${G1_SESSION_NAVIGATION_MAX_MAP_AGE_SEC:-10.0}"
  echo "[reviewed-all] TEST-ONLY 导航膨胀半径：${G1_SESSION_NAVIGATION_ROBOT_RADIUS_M:-0.50} m；地图更新容忍：$G1_SESSION_NAVIGATION_MAX_MAP_AGE_SEC s。"
  echo "[reviewed-all] TEST-ONLY：复用现有终端 1 的 2D 图，跳过玻璃 keepout 审核；正式验收无效。"
fi

export DISPATCH_ENABLE_FILE="$dispatch_file"
export DREAM_NAVIGATION_LIVE_API_ACK=OFFICIAL_HIGH_LEVEL_API_AND_PHYSICAL_ESTOP_READY
export DURATION_SEC="${DURATION_SEC:-1800}"
export G1_SESSION_KEEPOUTS="$KEEP_OUTS"
export G1_DIRECTION_VALIDATION_PERSIST_PATH="$DIRECTION_RECORD"

cd "$ROOT"

# Terminal 1 is launched through perception-host -> navigation-host -> NX.
# Create a private, short-lived agent when the caller has none so every
# authentication action and any key-passphrase prompt remains on this host.
agent_started=0
if ! ssh-add -l >/dev/null 2>&1; then
  eval "$(ssh-agent -s)" >/dev/null
  agent_started=1
fi
if ! ssh-add "${NAV_SSH_KEY:-/home/fq/.ssh/id_ed25519}" >/dev/null; then
  if [[ "$agent_started" == 1 ]]; then
    ssh-agent -k >/dev/null 2>&1 || true
  fi
  echo "[reviewed-all] FAIL-CLOSED: 无法把导航/NX密钥加入本机临时 ssh-agent。" >&2
  exit 3
fi

set +e
"${args[@]}"
rc=$?
set -e
if [[ "$agent_started" == 1 ]]; then
  ssh-agent -k >/dev/null 2>&1 || true
fi
exit "$rc"
