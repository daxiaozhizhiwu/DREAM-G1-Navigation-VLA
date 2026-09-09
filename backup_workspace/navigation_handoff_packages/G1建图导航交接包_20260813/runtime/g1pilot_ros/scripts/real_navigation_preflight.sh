#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAV_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SONIC_ROOT="$(cd "$NAV_ROOT/.." && pwd)"
MODE="${1:-local}"
NX_HOST="${NX_HOST:-192.168.5.240}"
NX_USER="${NX_USER:-dev}"
WORKSTATION_HOST="${WORKSTATION_HOST:-192.168.5.194}"
PYTHON="${NAV_PYTHON:-/usr/bin/python3}"

case "$MODE" in
  local|online) ;;
  *)
    echo "Usage: $0 {local|online}" >&2
    exit 2
    ;;
esac

failures=0
check_file() {
  if [[ -e "$1" ]]; then
    echo "[OK] $1"
  else
    echo "[MISSING] $1" >&2
    failures=$((failures + 1))
  fi
}

echo "G1 real-navigation preflight ($MODE; no motion commands)"
for required in \
  /opt/ros/humble/setup.bash \
  "$NAV_ROOT/install-humble/setup.bash" \
  "$PYTHON" \
  "$SONIC_ROOT/gear_sonic/data/pose_primitives/derived/sonic_v1_1_motion_control_v3/dataset_manifest.json"; do
  check_file "$required"
done

for script in \
  "$SCRIPT_DIR/run_nx_perception.sh" \
  "$SCRIPT_DIR/run_nx_sonic_navigation.sh" \
  "$SCRIPT_DIR/run_sonic_rviz.sh" \
  "$SCRIPT_DIR/run_token_navigation_adapter.sh" \
  "$SCRIPT_DIR/run_token_remote_real.sh" \
  "$SCRIPT_DIR/real_navigation_estop.sh"; do
  check_file "$script"
  if [[ -f "$script" ]]; then
    bash -n "$script"
  fi
done

if [[ "$MODE" == "online" ]]; then
  if tmux has-session -t sonic_v11_scene0033_nav 2>/dev/null; then
    echo "[FAIL] MuJoCo navigation is still running; stop it before real mode." >&2
    failures=$((failures + 1))
  fi

  route_source="$(
    ip -4 route get "$NX_HOST" 2>/dev/null |
      awk '{for (i=1; i<=NF; i++) if ($i=="src") {print $(i+1); exit}}'
  )"
  if [[ "$route_source" == "$WORKSTATION_HOST" ]]; then
    echo "[OK] Wi-Fi route: $WORKSTATION_HOST -> $NX_HOST"
  else
    echo "[FAIL] Route to $NX_HOST uses '${route_source:-none}', expected $WORKSTATION_HOST" >&2
    failures=$((failures + 1))
  fi

  if ping -c 1 -W 1 "$NX_HOST" >/dev/null 2>&1; then
    echo "[OK] NX responds: $NX_HOST"
  else
    echo "[FAIL] NX is unreachable: $NX_HOST" >&2
    failures=$((failures + 1))
  fi

  if ss -ltn | awk '{print $4}' | grep -Eq '(^|:)5556$'; then
    echo "[FAIL] Workstation TCP port 5556 is already occupied." >&2
    failures=$((failures + 1))
  else
    echo "[OK] Workstation TCP port 5556 is free"
  fi

  echo "NX login target: $NX_USER@$NX_HOST"
fi

if (( failures > 0 )); then
  echo "Preflight failed with $failures blocking issue(s)." >&2
  exit 1
fi

echo "Preflight PASS. This check did not start perception or robot control."
echo "Before control: use a support rig, clear the area, and assign one person"
echo "to hold the physical G1 emergency stop continuously."
