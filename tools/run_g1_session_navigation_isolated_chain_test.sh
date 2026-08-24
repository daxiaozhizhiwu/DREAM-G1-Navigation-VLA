#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"
OUT="${OUTPUT_DIR:-$ROOT/debug/g1_session_navigation_isolated_$(date +%Y%m%d_%H%M%S)}"
DOMAIN="${ROS_DOMAIN_ID:-219}"

if (( DOMAIN < 100 || DOMAIN > 232 )); then
  echo "[isolated-chain] ROS_DOMAIN_ID 必须在 100..232，避免接触真实机器人域。" >&2
  exit 2
fi

mkdir -p "$OUT"
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID="$DOMAIN"
export ROS_LOCALHOST_ONLY=0
export DREAM_ISOLATED_DDS_NAVIGATION_ACK=ISOLATED_NO_G1_NO_NAV2POINT

"$PYTHON" "$ROOT/tools/prepare_g1_session_navigation_fixture.py" \
  --output-dir "$OUT/source"

fixture_pid=""
cleanup() {
  if [[ -n "$fixture_pid" ]] && kill -0 "$fixture_pid" 2>/dev/null; then
    kill -INT "$fixture_pid" 2>/dev/null || true
    wait "$fixture_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$PYTHON" "$ROOT/tools/g1_navigation_gateway_planner_fixture.py" \
  --output-dir "$OUT/gateway_planner_fixture" \
  --duration-sec 20 \
  >"$OUT/gateway_planner_fixture.log" 2>&1 &
fixture_pid=$!

"$PYTHON" "$ROOT/tools/g1_reviewed_session_navigation_bridge.py" \
  --bundle "$ROOT/configs/demo/g1_reviewed_coarse_20260812_rev0002.json" \
  --lidar-map-yaml "$OUT/source/lidar_nav_map_latest.yaml" \
  --lidar-map-pgm "$OUT/source/lidar_nav_map_latest.pgm" \
  --lidar-map-json "$OUT/source/lidar_nav_map_latest.json" \
  --relocalization-result "$OUT/source/relocalization_result.json" \
  --keepouts "$OUT/source/keepouts.yaml" \
  --output-dir "$OUT/perception_branch" \
  --session-id isolated-chain-test \
  --transport-mode isolated-dds-test \
  --publish-isolated-safety-fixture \
  --require-path \
  --duration-sec 18 \
  --goal-ready-timeout-sec 12

wait "$fixture_pid"
fixture_pid=""

"$PYTHON" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
bridge = json.loads((root / "perception_branch/transport_summary.json").read_text())
fixture = json.loads((root / "gateway_planner_fixture/summary.json").read_text())
assert bridge["ok"] and bridge["path_points"] > 1
assert bridge["publisher_audit"]["forbidden_owned_publishers"] == []
assert bridge["publisher_audit"]["nonzero_cmd_vel_samples"] == 0
assert fixture["ok"] and fixture["cmd_vel_publisher"] is False
summary = {
    "schema_version": "dream/g1-session-navigation-isolated-chain-test/v1",
    "ok": True,
    "output_dir": str(root),
    "scope": "synthetic perception branch -> documented gateway fixture -> global path",
    "actual_navigation_host_tested": False,
    "g1_contacted": False,
    "motion_command_published": False,
    "path_points": bridge["path_points"],
    "gateway_ready": bridge["gateway_ready"],
}
(root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
