#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SONIC_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROS_SETUP="/opt/ros/humble/setup.bash"
PYTHON="${NAV_PYTHON:-/usr/bin/python3}"
DATASET="$SONIC_ROOT/gear_sonic/data/pose_primitives/derived/sonic_v1_1_motion_control_v3"
WORKSTATION_HOST="${WORKSTATION_HOST:-192.168.5.194}"
NX_HOST="${NX_HOST:-192.168.5.240}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-50}"
TOKEN_NAV_ODOM_TOPIC="${TOKEN_NAV_ODOM_TOPIC:-/g1pilot/navigation_odom}"
START_FILE="/tmp/sonic_token_navigation_real_start_${UID}"
RELEASE_FILE="/tmp/sonic_token_navigation_real_release_${UID}"
READY_FILE="/tmp/sonic_token_navigation_real_ready_${UID}"
ACTION="${1:-start}"

case "$ACTION" in
  arm)
    if ! ss -ltn | awk '{print $4}' | grep -Fq "${WORKSTATION_HOST}:5556"; then
      echo "Token navigation adapter is not listening on ${WORKSTATION_HOST}:5556." >&2
      exit 1
    fi
    touch "$START_FILE"
    echo "Init Done gate released. Continue in the adapter terminal with two Enter stages."
    exit 0
    ;;
  status)
    ss -ltnp | awk '$4 ~ /:5556$/ || $4 ~ /:5557$/ {print}' || true
    for item in "$START_FILE" "$RELEASE_FILE" "$READY_FILE"; do
      [[ -e "$item" ]] && echo "READY_FILE $item" || true
    done
    exit 0
    ;;
  estop)
    exec "$SCRIPT_DIR/real_navigation_estop.sh"
    ;;
  start) ;;
  *) echo "Usage: $0 {start|arm|status|estop}" >&2; exit 2 ;;
esac

if [[ "${SONIC_REAL_CONTROL_ACK:-}" != "PHYSICAL_ESTOP_READY" ]]; then
  echo "Refusing real navigation: set SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY" >&2
  echo "only after the support rig, clear area, and physical E-stop operator are ready." >&2
  exit 2
fi
if tmux has-session -t sonic_v11_scene0033_nav 2>/dev/null || \
   tmux has-session -t sonic_v11_token_remote 2>/dev/null; then
  echo "A MuJoCo SONIC session is still running; stop it before real control." >&2
  exit 1
fi
for required in "$ROS_SETUP" "$PYTHON" "$DATASET"; do
  [[ -e "$required" ]] || { echo "Missing: $required" >&2; exit 1; }
done
if ss -ltn | awk '{print $4}' | grep -Eq '(^|:)5556$'; then
  echo "TCP port 5556 is already occupied." >&2
  exit 1
fi

rm -f "$START_FILE" "$RELEASE_FILE" "$READY_FILE"
trap 'rm -f "$START_FILE" "$RELEASE_FILE" "$READY_FILE"' EXIT

unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION AMENT_PREFIX_PATH \
  CMAKE_PREFIX_PATH COLCON_PREFIX_PATH
# ROS Humble's generated setup files may probe optional variables such as
# AMENT_TRACE_SETUP_FILES.  Temporarily disable nounset while sourcing them,
# then restore the launcher's strict-shell contract immediately afterwards.
set +u
source "$ROS_SETUP"
set -u
export ROS_DOMAIN_ID="$ROS_DOMAIN"
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

echo "Token navigation adapter ready on ${WORKSTATION_HOST}:5556."
echo "Dataset: $DATASET"
echo "Default forward mode: NORMAL (second gear)"
echo "After the NX controller prints Init Done, run in another terminal:"
echo "  $0 arm"

exec "$PYTHON" -u "$SONIC_ROOT/gear_sonic/scripts/sonic_token_navigation_controller.py" \
  --dataset "$DATASET" \
  --real \
  --bind-host "$WORKSTATION_HOST" \
  --port 5556 \
  --feedback-host "$NX_HOST" \
  --feedback-port 5557 \
  --feedback-timeout 1.75 \
  --rate 50 \
  --start-file "$START_FILE" \
  --release-file "$RELEASE_FILE" \
  --ready-file "$READY_FILE" \
  --command-timeout 0.35 \
  --odom-timeout 0.5 \
  --forward-mode normal \
  --slow-turn-threshold-deg 30.0 \
  --turn-speed-hysteresis-deg 5.0 \
  --cmd-vel-topic /g1pilot/cmd_vel \
  --odom-topic "$TOKEN_NAV_ODOM_TOPIC" \
  --turn-error-topic /g1pilot/token_turn_error \
  --emergency-stop-topic /g1pilot/emergency_stop
