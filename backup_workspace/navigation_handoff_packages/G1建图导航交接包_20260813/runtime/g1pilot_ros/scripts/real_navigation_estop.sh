#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAV_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
WS_SETUP="${WS_SETUP:-$NAV_ROOT/install-humble/setup.bash}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-50}"

for required in "$ROS_SETUP" "$WS_SETUP"; do
  if [[ ! -f "$required" ]]; then
    echo "Required ROS setup is missing: $required" >&2
    exit 1
  fi
done

echo "[E-STOP] Requesting latched operator stop on ROS_DOMAIN_ID=$ROS_DOMAIN"

exec env -i \
  HOME="$HOME" \
  USER="$USER" \
  LANG="${LANG:-C.UTF-8}" \
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  ROS_DOMAIN_ID="$ROS_DOMAIN" \
  ROS_LOCALHOST_ONLY=0 \
  RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  /bin/bash --noprofile --norc -c '
    set -Eeo pipefail
    source "$1"
    source "$2"

    # The request makes the operator console retain the emergency state.
    # Publishing the legacy topic as well gives nav2point and the SONIC
    # adapter an immediate independent stop even if the GUI is busy.
    timeout 2 ros2 topic pub --once \
      /g1pilot/emergency_stop_request std_msgs/msg/Bool "{data: true}" || true
    timeout 2 ros2 topic pub --once \
      /g1pilot/emergency_stop std_msgs/msg/Bool "{data: true}" || true
    timeout 2 ros2 topic pub --once \
      /g1pilot/cancel std_msgs/msg/Bool "{data: true}" || true

    if timeout 3 ros2 topic echo /g1pilot/emergency_stop --once |
        grep -Fq "data: true"; then
      echo "[E-STOP] CONFIRMED: software emergency stop is latched."
      exit 0
    fi

    echo "[E-STOP] No ROS confirmation received." >&2
    echo "Use the physical G1 emergency stop immediately." >&2
    exit 1
  ' bash "$ROS_SETUP" "$WS_SETUP"
