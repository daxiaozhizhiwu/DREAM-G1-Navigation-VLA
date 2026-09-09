#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAV_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$NAV_ROOT/.." && pwd)"
WORKSPACE_ROOT="$(dirname "$PROJECT_ROOT")"
PROJECT_LOG_ROOT="${PROJECT_LOG_ROOT:-$WORKSPACE_ROOT/project_logs}"
ROS_LOG_DIR="${ROS_LOG_DIR:-$PROJECT_LOG_ROOT/ros}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
WS_SETUP="${WS_SETUP:-$NAV_ROOT/install-humble/setup.bash}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-50}"
LOCK_FILE="/tmp/g1pilot_navigation_sonic_domain_${ROS_DOMAIN}.lock"

mkdir -p "$ROS_LOG_DIR"

if [[ ! -f "$ROS_SETUP" ]]; then
  echo "ROS2 Humble setup not found: $ROS_SETUP" >&2
  exit 1
fi
if [[ ! -f "$WS_SETUP" ]]; then
  echo "G1Pilot is not built. Run:" >&2
  echo "  cd $NAV_ROOT" >&2
  echo "  source /opt/ros/humble/setup.bash" >&2
  echo "  colcon --log-base log-humble build --packages-select g1pilot --symlink-install --build-base build-humble --install-base install-humble" >&2
  exit 1
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "Required singleton guard is missing: flock" >&2
  exit 1
fi

# Real mapping and navigation intentionally use the same launch file. Require
# the operator to name the mode so mapping cannot silently inherit the launch
# default and start an autonomous cmd_vel publisher.
ENABLE_NAVIGATION_MODE=""
for launch_arg in "$@"; do
  case "$launch_arg" in
    enable_navigation:=true|enable_navigation:=false)
      if [[ -n "$ENABLE_NAVIGATION_MODE" ]]; then
        echo "enable_navigation must be specified exactly once." >&2
        exit 2
      fi
      ENABLE_NAVIGATION_MODE="${launch_arg#enable_navigation:=}"
      ;;
    enable_navigation:=*)
      echo "enable_navigation must be true or false." >&2
      exit 2
      ;;
  esac
done
if [[ -z "$ENABLE_NAVIGATION_MODE" ]]; then
  echo "Refusing ambiguous terminal 2 mode." >&2
  echo "Use enable_navigation:=true for navigation or :=false for mapping." >&2
  exit 2
fi
echo "G1Pilot terminal 2 mode: $([[ "$ENABLE_NAVIGATION_MODE" == true ]] && echo navigation || echo mapping)."

# Keep exactly one sensor/map/navigation/operator stack per ROS domain.
# Navigation and mapping intentionally share this lock, so they can never
# publish competing scan, TF, map, path or cmd_vel streams.
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "A G1Pilot navigation/mapping terminal 2 is already running on ROS_DOMAIN_ID=$ROS_DOMAIN." >&2
  echo "Stop the existing terminal 2 cleanly before starting another one." >&2
  exit 1
fi

# The file lock protects all launches started after this guard was installed,
# including launches from the other project checkout because both copies use
# the same domain-scoped lock path.  Also inspect the live DDS graph so an
# older/orphaned launch (which cannot own the new lock retroactively) cannot
# be joined by a second planner.  Duplicate publishers on /cmd_vel and /scan
# made the real robot alternate between walking and long stand commands.
GRAPH_NODES="$({
  env -i \
    HOME="$HOME" \
    USER="$USER" \
    LANG="${LANG:-C.UTF-8}" \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    ROS_DOMAIN_ID="$ROS_DOMAIN" \
    ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}" \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    /bin/bash --noprofile --norc -c '
      set +u
      source "$1"
      source "$2"
      ros2 node list --no-daemon --spin-time 3 2>/dev/null || true
    ' bash "$ROS_SETUP" "$WS_SETUP"
} 2>/dev/null)"

EXISTING_CORE_NODES=()
for node_name in \
  /g1_sensor_bridge \
  /dijkstra_planner \
  /nav2point_sonic \
  /operator_console; do
  if grep -Fqx "$node_name" <<<"$GRAPH_NODES"; then
    EXISTING_CORE_NODES+=("$node_name")
  fi
done
if (( ${#EXISTING_CORE_NODES[@]} > 0 )); then
  echo "Existing G1 navigation nodes were found on ROS_DOMAIN_ID=$ROS_DOMAIN:" >&2
  printf '  %s\n' "${EXISTING_CORE_NODES[@]}" >&2
  echo "Stop the old terminal 2 and wait for these nodes to disappear before restarting." >&2
  exit 1
fi

exec env -i \
  HOME="$HOME" \
  USER="$USER" \
  DISPLAY="${DISPLAY:-}" \
  XAUTHORITY="${XAUTHORITY:-}" \
  WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-}" \
  XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-}" \
  DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-}" \
  TERM="${TERM:-xterm-256color}" \
  LANG="${LANG:-C.UTF-8}" \
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  ROS_DOMAIN_ID="$ROS_DOMAIN" \
  ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}" \
  RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  ROS_LOG_DIR="$ROS_LOG_DIR" \
  /bin/bash --noprofile --norc -c '
    set -Ee
    ros_setup="$1"
    workspace_setup="$2"
    shift 2
    source "$ros_setup"
    source "$workspace_setup"
    exec ros2 launch g1pilot navigation_sonic.launch.py "$@"
  ' bash "$ROS_SETUP" "$WS_SETUP" "$@"
