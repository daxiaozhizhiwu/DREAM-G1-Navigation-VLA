#!/usr/bin/env bash
set -Eeuo pipefail

# Recover only the supervised operator GUI for the perception-host navigation
# branch.  This helper never starts Token/SONIC and never publishes a goal.
NAV_HOST="${NAV_HOST:-192.168.0.194}"
NAV_USER="${NAV_USER:-lgj_4090}"
NAV_TARGET="${NAV_USER}@${NAV_HOST}"

ssh -o BatchMode=yes -o ConnectTimeout=5 "$NAV_TARGET" 'bash -s' <<'REMOTE'
set -Eeuo pipefail

ROS_SETUP=/opt/ros/humble/setup.bash
NAV_SETUP=/home/lgj_4090/文档/sonic_wbc/GR00T-WholeBodyControl/G1-Nav-master/install/setup.bash
PID_FILE=/tmp/dream_perception_navigation_operator_console.pid
LOG_FILE=/tmp/dream_perception_navigation_operator_console.log

set +u
source "$ROS_SETUP"
source "$NAV_SETUP"
set -u
export ROS_DOMAIN_ID=50
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DISABLE_DAEMON=1

nodes="$(timeout 4 ros2 node list 2>/dev/null || true)"
if grep -Eq '^/(g1pilot_operator_console|perception_navigation_operator_console)$' <<<"$nodes"; then
  echo '[operator-console] 正式控制台已运行。'
else
  desktop_pid="$(pgrep -u "$(id -u)" -x gnome-shell | head -n 1 || true)"
  if [[ -z "$desktop_pid" ]]; then
    echo '[operator-console] FAIL-CLOSED: 导航主机没有已登录的 GNOME 桌面。' >&2
    exit 2
  fi
  desktop_env="$(tr '\0' '\n' <"/proc/$desktop_pid/environ")"
  display="$(grep -m1 '^DISPLAY=' <<<"$desktop_env" | cut -d= -f2- || true)"
  xauthority="$(grep -m1 '^XAUTHORITY=' <<<"$desktop_env" | cut -d= -f2- || true)"
  runtime_dir="$(grep -m1 '^XDG_RUNTIME_DIR=' <<<"$desktop_env" | cut -d= -f2- || true)"
  dbus="$(grep -m1 '^DBUS_SESSION_BUS_ADDRESS=' <<<"$desktop_env" | cut -d= -f2- || true)"
  if [[ -z "$display" || -z "$xauthority" || -z "$runtime_dir" || -z "$dbus" ]]; then
    echo '[operator-console] FAIL-CLOSED: 无法解析导航主机图形会话环境。' >&2
    exit 2
  fi

  setsid -f env \
    DISPLAY="$display" \
    XAUTHORITY="$xauthority" \
    XDG_RUNTIME_DIR="$runtime_dir" \
    DBUS_SESSION_BUS_ADDRESS="$dbus" \
    ROS_DOMAIN_ID=50 \
    ROS_LOCALHOST_ONLY=0 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    ROS_DISABLE_DAEMON=1 \
    bash -lc '
      set -Ee
      source /opt/ros/humble/setup.bash
      source /home/lgj_4090/文档/sonic_wbc/GR00T-WholeBodyControl/G1-Nav-master/install/setup.bash
      echo $$ > /tmp/dream_perception_navigation_operator_console.pid
      exec ros2 run g1pilot operator_console \
        --profile real \
        --raw-map-topic /g1pilot/navigation_map \
        --active-map-topic /g1pilot/perception_operator_map_not_used_for_planning \
        --goal-topic /g1pilot/perception_operator_goal_blocked \
        > /tmp/dream_perception_navigation_operator_console.log 2>&1
    '

  ready=0
  for _ in $(seq 1 30); do
    nodes="$(timeout 3 ros2 node list 2>/dev/null || true)"
    if grep -Eq '^/(g1pilot_operator_console|perception_navigation_operator_console)$' <<<"$nodes"; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if [[ "$ready" != 1 ]]; then
    echo '[operator-console] FAIL-CLOSED: 控制台没有就绪。' >&2
    tail -n 80 "$LOG_FILE" >&2 || true
    exit 1
  fi
  echo "[operator-console] 已在导航主机桌面启动；pid=$(cat "$PID_FILE" 2>/dev/null || echo unknown)"
fi

# A newly started console must be locked.  Subscribe only; do not publish.
python3 - <<'PY'
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


class GateAudit(Node):
    def __init__(self):
        super().__init__('dream_operator_console_locked_gate_audit', enable_rosout=False)
        self.estop = None
        self.enabled = None
        self.create_subscription(Bool, '/g1pilot/emergency_stop', self.on_estop, 10)
        self.create_subscription(Bool, '/g1pilot/auto_enable', self.on_enable, 10)

    def on_estop(self, message):
        self.estop = bool(message.data)

    def on_enable(self, message):
        self.enabled = bool(message.data)


rclpy.init()
node = GateAudit()
deadline = time.monotonic() + 5.0
while time.monotonic() < deadline and (node.estop is None or node.enabled is None):
    rclpy.spin_once(node, timeout_sec=0.1)
estop, enabled = node.estop, node.enabled
node.destroy_node()
rclpy.shutdown()
print(f'[operator-console] emergency_stopped={estop} operator_enabled={enabled}')
if estop is not True or enabled is not False:
    raise SystemExit('[operator-console] FAIL-CLOSED: 控制台没有处于初始锁定态。')
PY
REMOTE
