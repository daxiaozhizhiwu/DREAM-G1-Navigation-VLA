#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
NX_HOST="${NX_HOST:-192.168.5.240}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
NAV_SETUP="${NAV_SETUP:-$PROJECT_ROOT/g1pilot_ros/install-humble/setup.bash}"
MODE="${1:-network}"

pass() { echo "[PASS] $*"; }
fail() { echo "[FAIL] $*" >&2; exit 1; }

network_check() {
  local route source_ip
  route="$(ip -4 route get "$NX_HOST" 2>/dev/null || true)"
  [[ -n "$route" ]] || fail "No IPv4 route to NX $NX_HOST"
  source_ip="$(awk '{for (i=1;i<=NF;i++) if ($i=="src") {print $(i+1); exit}}' <<<"$route")"
  [[ -n "$source_ip" ]] || fail "Cannot determine source IP for NX route"
  pass "Route to NX uses local IP $source_ip"
  ping -c 2 -W 1 "$NX_HOST" >/dev/null || fail "NX does not answer ping"
  pass "NX ping"
  timeout 2 bash -c '</dev/tcp/$1/$2' bash "$NX_HOST" 22 2>/dev/null || \
    fail "NX SSH port 22 is closed"
  pass "NX SSH port 22"
}

ros_environment() {
  [[ -f "$ROS_SETUP" ]] || fail "Missing ROS setup: $ROS_SETUP"
  set +u
  source "$ROS_SETUP"
  [[ -f "$NAV_SETUP" ]] && source "$NAV_SETUP"
  set -u
  export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-50}"
  export ROS_LOCALHOST_ONLY=0
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
}

require_message() {
  local topic="$1"
  timeout 6 ros2 topic echo "$topic" --once >/dev/null 2>&1 || \
    fail "No fresh message on $topic"
  pass "Fresh $topic"
}

network_check
[[ "$MODE" == "network" ]] && exit 0
ros_environment

case "$MODE" in
  perception)
    require_message /localization/odom_nav
    require_message /cloud_registered_body_nav
    require_message /g1_lidar_slam/map_nav
    ;;
  navigation)
    require_message /lidar_odometry/pose_fixed
    require_message /scan
    require_message /g1pilot/navigation_map
    require_message /g1pilot/emergency_stop
    require_message /g1pilot/auto_enable
    ;;
  control)
    ss -ltn | awk '{print $4}' | grep -Eq '(^|:)5556$' || \
      fail "Token adapter is not listening on TCP 5556"
    pass "Token adapter TCP 5556"
    timeout 2 bash -c '</dev/tcp/$1/$2' bash "$NX_HOST" 5557 2>/dev/null || \
      fail "NX feedback TCP 5557 is unreachable"
    pass "NX feedback TCP 5557"
    require_message /g1pilot/navigation_odom
    require_message /g1pilot/emergency_stop
    require_message /g1pilot/auto_enable
    ;;
  *)
    echo "Usage: $0 {network|perception|navigation|control}" >&2
    exit 2
    ;;
esac

echo "Validation profile '$MODE' passed."
