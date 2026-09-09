#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
NAV_HOST="${NAVIGATION_HOST:-lgj_4090@192.168.0.194}"
DOMAIN="${ROS_DOMAIN_ID:-219}"
OUT="${OUTPUT_DIR:-$ROOT/debug/g1_session_navigation_real_host_isolated_$(date +%Y%m%d_%H%M%S)}"
RUN_ID="dream_nav_isolated_${DOMAIN}_$$_$(date +%s)"
REMOTE_RUN_DIR="/tmp/$RUN_ID"
REMOTE_REPO="/home/lgj_4090/文档/sonic_wbc/GR00T-WholeBodyControl"

if (( DOMAIN < 100 || DOMAIN > 232 )); then
  echo "[real-host-isolated] ROS_DOMAIN_ID 必须在 100..232。" >&2
  exit 2
fi

mkdir -p "$OUT"
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID="$DOMAIN"
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export DREAM_ISOLATED_DDS_NAVIGATION_ACK=ISOLATED_NO_G1_NO_NAV2POINT

remote_ssh_pid=""
cleanup_remote() {
  set +e
  ssh -o BatchMode=yes -o ConnectTimeout=3 "$NAV_HOST" \
    "run_dir='$REMOTE_RUN_DIR'; touch \"\$run_dir/STOP\" 2>/dev/null || true; supervisor=\"\$(cat \"\$run_dir/supervisor.pid\" 2>/dev/null)\"; for _ in \$(seq 1 24); do [[ \"\$supervisor\" =~ ^[0-9]+$ ]] && kill -0 \"\$supervisor\" 2>/dev/null || break; sleep 0.25; done; if [[ \"\$supervisor\" =~ ^[0-9]+$ ]] && [[ -r /proc/\$supervisor/cmdline ]] && tr '\\0' ' ' </proc/\$supervisor/cmdline | grep -Fq '$RUN_ID'; then pgid=\"\$(ps -o pgid= -p \"\$supervisor\" | tr -d ' ')\"; if [[ \"\$pgid\" == \"\$supervisor\" ]]; then kill -TERM -- -\"\$pgid\" 2>/dev/null || true; else kill -TERM \"\$supervisor\" 2>/dev/null || true; fi; fi; set +u; source /opt/ros/humble/setup.bash >/dev/null 2>&1; set -u; export ROS_DOMAIN_ID='$DOMAIN'; timeout 4s ros2 daemon stop >/dev/null 2>&1 || true" \
    >/dev/null 2>&1 || true
  if [[ -n "$remote_ssh_pid" ]]; then
    for _ in $(seq 1 24); do
      kill -0 "$remote_ssh_pid" 2>/dev/null || break
      sleep 0.25
    done
    if kill -0 "$remote_ssh_pid" 2>/dev/null; then
      kill -TERM "$remote_ssh_pid" 2>/dev/null || true
    fi
    wait "$remote_ssh_pid" 2>/dev/null || true
  fi
  set -e
}
trap cleanup_remote EXIT INT TERM

ssh -o BatchMode=yes -o ConnectTimeout=5 "$NAV_HOST" \
  bash -s -- "$DOMAIN" "$REMOTE_RUN_DIR" "$REMOTE_REPO" "$RUN_ID" \
  >"$OUT/remote_supervisor.log" 2>&1 <<'REMOTE' &
set -Eeo pipefail
domain="$1"
run_dir="$2"
repo="$3"
run_id="$4"
mkdir -p "$run_dir"
echo $$ >"$run_dir/supervisor.pid"

set +u
source /opt/ros/humble/setup.bash
source "$repo/G1-Nav-master/install/setup.bash"
source "$repo/install/perception_navigation/setup.bash"
set -u
export ROS_DOMAIN_ID="$domain"
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

gateway_pid=""
planner_pid=""
cleanup() {
  set +e
  for pid in "$planner_pid" "$gateway_pid"; do
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      kill -INT "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$planner_pid" "$gateway_pid"; do
    if [[ "$pid" =~ ^[0-9]+$ ]]; then wait "$pid" 2>/dev/null || true; fi
  done
  echo REMOTE_CLEANUP_COMPLETE
}
trap cleanup EXIT INT TERM

existing="$(timeout 3s ros2 node list 2>/dev/null || true)"
if grep -Eq '(^|/)(g1_perception_navigation_gateway|dream_isolated_dijkstra_planner)$' <<<"$existing"; then
  echo "ERROR: isolated test nodes already exist in ROS_DOMAIN_ID=$domain" >&2
  exit 3
fi

ros2 run g1_external_navigation perception_navigation_gateway \
  --ros-args \
  --params-file "$repo/external_navigation_interface/config/perception_host_navigation.yaml" \
  >"$run_dir/gateway.log" 2>&1 &
gateway_pid=$!

ros2 run g1pilot dijkstra_planner \
  --ros-args \
  -r __node:=dream_isolated_dijkstra_planner \
  -p odom_topic:=/lidar_odometry/pose_fixed \
  -p map_topic:=/g1pilot/navigation_map \
  -p goal_topic:=/g1pilot/goal \
  -p path_topic:=/g1pilot/path \
  -p inflation_radius_m:=0.50 \
  -p allow_unknown:=false \
  -p allow_inflated_start_recovery:=false \
  -p inflated_start_recovery_max_distance_m:=0.55 \
  -p replan_period:=1.0 \
  -p map_replan_near_robot_ignore_distance_m:=0.45 \
  >"$run_dir/planner.log" 2>&1 &
planner_pid=$!

deadline=$((SECONDS + 15))
while (( SECONDS < deadline )); do
  if ! kill -0 "$gateway_pid" 2>/dev/null || ! kill -0 "$planner_pid" 2>/dev/null; then
    echo "ERROR: gateway or planner exited before readiness" >&2
    tail -n 100 "$run_dir/gateway.log" "$run_dir/planner.log" >&2 || true
    exit 4
  fi
  nodes="$(timeout 2s ros2 node list 2>/dev/null || true)"
  if grep -Fxq /g1_perception_navigation_gateway <<<"$nodes" \
      && grep -Fxq /dream_isolated_dijkstra_planner <<<"$nodes"; then
    printf '%s\n' "$nodes" >"$run_dir/nodes_before_input.txt"
    echo "REMOTE_READY run_id=$run_id domain=$domain gateway=$gateway_pid planner=$planner_pid"
    break
  fi
  sleep 0.25
done
if (( SECONDS >= deadline )); then
  echo "ERROR: isolated nodes did not become visible" >&2
  exit 5
fi

while [[ ! -e "$run_dir/STOP" ]]; do
  sleep 1
  kill -0 "$gateway_pid" 2>/dev/null || exit 6
  kill -0 "$planner_pid" 2>/dev/null || exit 7
done
REMOTE
remote_ssh_pid=$!

deadline=$((SECONDS + 20))
while (( SECONDS < deadline )); do
  if grep -q '^REMOTE_READY ' "$OUT/remote_supervisor.log" 2>/dev/null; then
    break
  fi
  if ! kill -0 "$remote_ssh_pid" 2>/dev/null; then
    echo "[real-host-isolated] 远端组件未就绪：" >&2
    tail -n 160 "$OUT/remote_supervisor.log" >&2 || true
    exit 6
  fi
  sleep 0.25
done
if ! grep -q '^REMOTE_READY ' "$OUT/remote_supervisor.log" 2>/dev/null; then
  echo "[real-host-isolated] 等待导航主机隔离组件超时。" >&2
  exit 7
fi

echo "[real-host-isolated] 导航主机真实官方网关 + Dijkstra 已在隔离域 $DOMAIN 就绪。"
echo "[real-host-isolated] 未启动 scan bridge、nav2point、操作台、Token、SONIC；不连接 G1。"

"$PYTHON" "$ROOT/tools/prepare_g1_session_navigation_fixture.py" \
  --output-dir "$OUT/source"

set +e
"$PYTHON" "$ROOT/tools/g1_reviewed_session_navigation_bridge.py" \
  --bundle "$ROOT/configs/demo/g1_reviewed_coarse_20260812_rev0002.json" \
  --lidar-map-yaml "$OUT/source/lidar_nav_map_latest.yaml" \
  --lidar-map-pgm "$OUT/source/lidar_nav_map_latest.pgm" \
  --lidar-map-json "$OUT/source/lidar_nav_map_latest.json" \
  --relocalization-result "$OUT/source/relocalization_result.json" \
  --keepouts "$OUT/source/keepouts.yaml" \
  --output-dir "$OUT/perception_branch" \
  --session-id real-navigation-host-isolated-test \
  --transport-mode isolated-dds-test \
  --publish-isolated-safety-fixture \
  --require-path \
  --duration-sec 18 \
  --goal-ready-timeout-sec 14 \
  >"$OUT/perception_transport.log" 2>&1
bridge_rc=$?
set -e

ssh -o BatchMode=yes "$NAV_HOST" \
  "set +u; source /opt/ros/humble/setup.bash; source '$REMOTE_REPO/G1-Nav-master/install/setup.bash'; set -u; export ROS_DOMAIN_ID='$DOMAIN' ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; ros2 node list; echo CMD_VEL_INFO; ros2 topic info -v /g1pilot/cmd_vel 2>&1 || true; echo LEGACY_PATH_INFO; ros2 topic info -v /g1pilot/path 2>&1 || true" \
  >"$OUT/remote_graph_audit.txt"

ssh -o BatchMode=yes "$NAV_HOST" \
  "cp '$REMOTE_RUN_DIR/gateway.log' '$REMOTE_RUN_DIR/gateway.copy.log'; cp '$REMOTE_RUN_DIR/planner.log' '$REMOTE_RUN_DIR/planner.copy.log'; cat '$REMOTE_RUN_DIR/gateway.copy.log'" \
  >"$OUT/remote_gateway.log"
ssh -o BatchMode=yes "$NAV_HOST" \
  "cat '$REMOTE_RUN_DIR/planner.log'" >"$OUT/remote_planner.log"

cleanup_remote
remote_ssh_pid=""
trap - EXIT INT TERM

"$PYTHON" - "$OUT" "$NAV_HOST" "$DOMAIN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
transport = json.loads((root / "perception_branch/transport_summary.json").read_text())
graph = (root / "remote_graph_audit.txt").read_text(errors="replace")
remote_supervisor = (root / "remote_supervisor.log").read_text(errors="replace")
required_nodes = {
    "/g1_perception_navigation_gateway",
    "/dream_isolated_dijkstra_planner",
}
node_lines = {line.strip() for line in graph.split("CMD_VEL_INFO", 1)[0].splitlines() if line.strip().startswith("/")}
cmd_section = graph.split("CMD_VEL_INFO", 1)[1].split("LEGACY_PATH_INFO", 1)[0] if "CMD_VEL_INFO" in graph else ""
cmd_zero = "Publisher count: 0" in cmd_section or "Unknown topic" in cmd_section
no_forbidden_remote_nodes = not any(
    marker in node_lines
    for marker in (
        "/nav2point_sonic",
        "/perception_navigation_operator_console",
        "/g1_sensor_bridge",
        "/perception_navigation_local_scan_bridge",
    )
)
ok = bool(
    transport.get("ok")
    and transport.get("goal_acknowledged") is True
    and int(transport.get("path_points") or 0) > 1
    and transport.get("gateway_ready") is True
    and (transport.get("publisher_audit") or {}).get("nonzero_cmd_vel_samples") == 0
    and required_nodes.issubset(node_lines)
    and cmd_zero
    and no_forbidden_remote_nodes
    and "REMOTE_CLEANUP_COMPLETE" in remote_supervisor
)
summary = {
    "schema_version": "dream/g1-session-navigation-real-host-isolated-test/v1",
    "ok": ok,
    "navigation_host": sys.argv[2],
    "ros_domain_id": int(sys.argv[3]),
    "actual_navigation_host_tested": True,
    "actual_gateway_executable": "g1_external_navigation/perception_navigation_gateway",
    "actual_planner_executable": "g1pilot/dijkstra_planner",
    "path_points": transport.get("path_points"),
    "gateway_ready": transport.get("gateway_ready"),
    "goal_published": transport.get("goal_published"),
    "goal_acknowledged": transport.get("goal_acknowledged"),
    "goal_subscription_count_at_publish": transport.get("goal_subscription_count_at_publish"),
    "required_nodes_present": required_nodes.issubset(node_lines),
    "forbidden_remote_nodes_absent": no_forbidden_remote_nodes,
    "cmd_vel_publisher_count_zero": cmd_zero,
    "observed_nonzero_cmd_vel_samples": (transport.get("publisher_audit") or {}).get("nonzero_cmd_vel_samples"),
    "remote_cleanup_complete": "REMOTE_CLEANUP_COMPLETE" in remote_supervisor,
    "g1_contacted": False,
    "scan_bridge_started": False,
    "nav2point_started": False,
    "operator_console_started": False,
    "token_started": False,
    "sonic_started": False,
    "motion_command_published": False,
    "output_dir": str(root),
}
(root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(summary, ensure_ascii=False, indent=2))
raise SystemExit(0 if ok else 1)
PY
