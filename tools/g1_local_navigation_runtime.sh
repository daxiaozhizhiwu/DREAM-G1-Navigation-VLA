#!/usr/bin/env bash
set -Eeuo pipefail

HANDOFF_ROOT="${G1_NAV_HANDOFF_ROOT:-/home/fq/BJHYZJ_FQ/navigation_handoff_packages/G1建图导航交接包_20260813}"
RUNTIME="$HANDOFF_ROOT/runtime"
G1PILOT="$RUNTIME/g1pilot_ros"
EXTERNAL_API="${G1_EXTERNAL_NAV_API_ROOT:-$HANDOFF_ROOT/supplements/external_navigation_interface_from_194_20260813}"
LOCAL_DEPS="${G1_LOCAL_NAV_DEPS_ROOT:-/home/fq/BJHYZJ_FQ/navigation_handoff_packages/local_runtime_deps_20260813}"
LOCAL_DEBS="${G1_LOCAL_NAV_DEBS_ROOT:-/home/fq/BJHYZJ_FQ/navigation_handoff_packages/local_apt_debs_20260813}"
DREAM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
G1_RECEPTION_NETWORK_CONFIG="${G1_RECEPTION_NETWORK_CONFIG:-$DREAM_ROOT/configs/network/g1_reception_network.env}"
[[ -r "$G1_RECEPTION_NETWORK_CONFIG" ]] || {
  echo "Missing reception network config: $G1_RECEPTION_NETWORK_CONFIG" >&2
  exit 2
}
source "$G1_RECEPTION_NETWORK_CONFIG"
export PYTHONPATH="$DREAM_ROOT/tools:${PYTHONPATH:-}"
export G1_SOURCE_TIMING_REQUIRED="${G1_SOURCE_TIMING_REQUIRED:-0}"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-50}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export NX_HOST="${NX_HOST:-$G1_NX_HOST}"
export NX_USER="${NX_USER:-dev}"
export WORKSTATION_HOST="${WORKSTATION_HOST:-${DREAM_HOST_IP:-$G1_DREAM_HOST}}"
export G1PILOT_SAVED_MAP_DIR="${G1PILOT_SAVED_MAP_DIR:-$DREAM_ROOT/configs/navigation/active_fixed_map}"
LOCAL_PATCH_MANIFEST="${G1_LOCAL_NAV_PATCH_MANIFEST:-$DREAM_ROOT/configs/navigation/g1_local_navigation_runtime_patch_manifest.json}"

usage() {
  echo "usage: $0 {preflight|status|mapping-handheld-perception|mapping-sensor-only|mapping-perception|mapping-teleop|mapping-teleop-status|mapping-teleop-stop|mapping-ui|navigation-perception|navigation-terminal2|token-adapter|token-arm|token-status|token-estop|nx-sonic|nx-sonic-status|nx-sonic-stop}"
}

require_deployment() {
  [[ -f "$G1PILOT/install-humble/setup.bash" ]] || {
    echo "g1pilot local build missing: $G1PILOT/install-humble/setup.bash" >&2
    exit 2
  }
  [[ -f "$EXTERNAL_API/install-humble/setup.bash" ]] || {
    echo "external navigation API local build missing: $EXTERNAL_API/install-humble/setup.bash" >&2
    exit 2
  }
}

verify_handoff_integrity() {
  /usr/bin/python3 - "$HANDOFF_ROOT" "$LOCAL_PATCH_MANIFEST" <<'PY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
patch_manifest_path = Path(sys.argv[2]).resolve()
patches = {}
external_patches = {}
if patch_manifest_path.is_file():
    payload = json.loads(patch_manifest_path.read_text(encoding="utf-8"))
    patches = payload.get("approved_overrides") or {}
    external_patches = payload.get("approved_external_overrides") or {}
manifest_path = root / "交付清单.sha256"
failures = []
approved = []
seen = set()
for line in manifest_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    expected, relative = line.split(maxsplit=1)
    relative = relative.lstrip(" *")
    path = root / relative
    seen.add(relative)
    if not path.is_file():
        failures.append(f"missing:{relative}")
        continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    override = patches.get(relative)
    if actual == expected:
        continue
    if not isinstance(override, dict):
        failures.append(f"unexpected_hash:{relative}:{actual}")
        continue
    if override.get("upstream_sha256") != expected:
        failures.append(f"override_upstream_mismatch:{relative}")
        continue
    if override.get("local_sha256") != actual:
        failures.append(f"override_local_mismatch:{relative}:{actual}")
        continue
    approved.append(relative)
for relative in patches:
    if relative not in seen:
        failures.append(f"override_not_in_upstream_manifest:{relative}")
for relative, override in external_patches.items():
    path = root / relative
    if not path.is_file():
        failures.append(f"external_override_missing:{relative}")
        continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if not isinstance(override, dict):
        failures.append(f"external_override_invalid:{relative}")
        continue
    if override.get("local_sha256") != actual:
        failures.append(f"external_override_local_mismatch:{relative}:{actual}")
        continue
    if not override.get("upstream_sha256"):
        failures.append(f"external_override_upstream_missing:{relative}")
        continue
    approved.append(relative)
if failures:
    raise SystemExit("handoff integrity failure: " + ",".join(failures))
print("handoff integrity PASS")
for relative in approved:
    print(f"approved audited local portability patch: {relative}")
PY
}

source_runtime() {
  # ROS Humble must use Ubuntu's Python 3.10, not an active Conda Python.
  export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
  set +u
  source /opt/ros/humble/setup.bash
  source "$G1PILOT/install-humble/setup.bash"
  source "$EXTERNAL_API/install-humble/setup.bash"
  set -u
  activate_local_dependencies
}

activate_local_dependencies() {
  # Some handoff launchers (notably the real Token/tmux wrapper) do not source
  # the ROS workspace themselves.  Keep the checked user-local dependency
  # prefix available to those entrypoints as well as to source_runtime().
  if [[ -d "$LOCAL_DEPS" ]]; then
    export PATH="$LOCAL_DEPS/usr/bin:$PATH"
    export PYTHONPATH="$LOCAL_DEPS/usr/lib/python3/dist-packages:${PYTHONPATH:-}"
    export LD_LIBRARY_PATH="$LOCAL_DEPS/opt/ros/humble/lib:$LOCAL_DEPS/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
    export AMENT_PREFIX_PATH="$LOCAL_DEPS/opt/ros/humble:${AMENT_PREFIX_PATH:-}"
    export CMAKE_PREFIX_PATH="$LOCAL_DEPS/opt/ros/humble:${CMAKE_PREFIX_PATH:-}"
  fi
}

preflight() {
  require_deployment
  local missing=()
  local package
  for package in python3-msgpack python3-zmq ros-humble-slam-toolbox tmux; do
    if ! dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q 'install ok installed'; then
      missing+=("$package")
    fi
  done
  if ((${#missing[@]})); then
    if [[ ! -f "$LOCAL_DEBS/SHA256SUMS" || ! -d "$LOCAL_DEPS" ]]; then
      echo "missing one-time apt dependencies: ${missing[*]}" >&2
      echo "install them system-wide or restore the checked local dependency prefix." >&2
      return 2
    fi
    (cd "$LOCAL_DEBS" && sha256sum -c SHA256SUMS >/dev/null)
    echo "using checked user-local runtime dependencies for: ${missing[*]}"
  fi
  verify_handoff_integrity
  /usr/bin/python3 "$DREAM_ROOT/tools/verify_g1_latency_runtime.py"
  (
    cd "$EXTERNAL_API"
    sha256sum -c SOURCE_FILES.sha256 >/dev/null
  )
  source_runtime
  /usr/bin/python3 -c 'import rclpy, msgpack, zmq'
  tmux -V
  ros2 pkg prefix slam_toolbox >/dev/null
  echo "LOCAL_NAVIGATION_PREFLIGHT_PASS"
  echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID WORKSTATION_HOST=$WORKSTATION_HOST NX_HOST=$NX_HOST"
  echo "No robot process or motion publisher was started."
}

status() {
  require_deployment
  source_runtime
  echo "local processes:"
  ps -eo pid,etimes,args | rg '([d]ijkstra_planner|[n]av2point_sonic|[p]erception_navigation_gateway|[o]perator_console|[t]oken_navigation_adapter)' || true
  echo "ROS nodes:"
  timeout 4s ros2 node list --no-daemon 2>/dev/null || true
  echo "NX network:"
  ping -c 1 -W 1 "$NX_HOST" >/dev/null 2>&1 && echo reachable || echo unreachable
}

action="${1:-}"
case "$action" in
  preflight)
    preflight
    ;;
  status)
    status
    ;;
  mapping-handheld-perception)
    [[ "${G1_HANDHELD_REMOTE_ACK:-}" == "EXTERNAL_REMOTE_OWNS_MOTION_ESTOP_READY" ]] || {
      echo "set G1_HANDHELD_REMOTE_ACK=EXTERNAL_REMOTE_OWNS_MOTION_ESTOP_READY only after the physical handheld controller, support protection, and E-stop operator are ready" >&2
      exit 3
    }
    echo "[handheld mapping] the workstation will start perception only."
    echo "[handheld mapping] robot motion remains exclusively owned by the physical handheld controller."
    echo "[handheld mapping] Token, SONIC, planner, and cmd_vel will not be started."
    exec env NX_PERCEPTION_MODE=mapping NX_PERCEPTION_SENSOR_ONLY=NO_ACTUATION \
      bash "$G1PILOT/scripts/run_nx_perception.sh"
    ;;
  mapping-sensor-only)
    [[ "${G1_SENSOR_ONLY_ACK:-}" == "NO_ACTUATION_NO_SONIC" ]] || {
      echo "set G1_SENSOR_ONLY_ACK=NO_ACTUATION_NO_SONIC after verifying no SONIC/5556 controller is active" >&2
      exit 3
    }
    exec env NX_PERCEPTION_MODE=mapping NX_PERCEPTION_SENSOR_ONLY=NO_ACTUATION \
      bash "$G1PILOT/scripts/run_nx_perception.sh"
    ;;
  mapping-perception)
    [[ "${SONIC_REAL_CONTROL_ACK:-}" == "PHYSICAL_ESTOP_READY" ]] || {
      echo "set SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY only with physical protection and an e-stop operator" >&2
      exit 3
    }
    exec env NX_PERCEPTION_MODE=mapping \
      NX_PERCEPTION_PRESERVE_CONTROL=SONIC_POSE_STABLE \
      bash "$G1PILOT/scripts/run_nx_perception.sh"
    ;;
  mapping-teleop)
    [[ "${SONIC_REAL_CONTROL_ACK:-}" == "PHYSICAL_ESTOP_READY" ]] || {
      echo "set SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY only with physical protection and an e-stop operator" >&2
      exit 3
    }
    activate_local_dependencies
    command -v tmux >/dev/null || {
      echo "tmux is unavailable; restore $LOCAL_DEPS or install the checked runtime dependencies" >&2
      exit 2
    }
    echo "[keyboard Token mapping] this entrypoint is for workstation keyboard control, not the physical handheld controller."
    exec bash "$G1PILOT/scripts/run_token_remote_real.sh" start
    ;;
  mapping-teleop-status)
    activate_local_dependencies
    exec bash "$G1PILOT/scripts/run_token_remote_real.sh" status
    ;;
  mapping-teleop-stop)
    activate_local_dependencies
    exec bash "$G1PILOT/scripts/run_token_remote_real.sh" stop
    ;;
  mapping-ui)
    source_runtime
    exec bash "$G1PILOT/scripts/run_sonic_rviz.sh" \
      use_sensor_bridge:=true use_slam:=false use_rviz:=true \
      use_operator_console:=true enable_navigation:=false require_operator:=true
    ;;
  navigation-perception)
    exec env NX_PERCEPTION_MODE=navigation \
      bash "$G1PILOT/scripts/run_nx_perception.sh"
    ;;
  navigation-terminal2)
    source_runtime
    exec ros2 launch g1_external_navigation perception_host_navigation.launch.py \
      use_local_scan_bridge:=true use_operator_console:=true require_operator:=true
    ;;
  token-adapter)
    [[ "${SONIC_REAL_CONTROL_ACK:-}" == "PHYSICAL_ESTOP_READY" ]] || {
      echo "set SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY only with physical protection and an e-stop operator" >&2
      exit 3
    }
    activate_local_dependencies
    exec bash "$G1PILOT/scripts/run_token_navigation_adapter.sh" start
    ;;
  token-arm)
    exec bash "$G1PILOT/scripts/run_token_navigation_adapter.sh" arm
    ;;
  token-status)
    exec bash "$G1PILOT/scripts/run_token_navigation_adapter.sh" status
    ;;
  token-estop)
    exec bash "$G1PILOT/scripts/run_token_navigation_adapter.sh" estop
    ;;
  nx-sonic)
    [[ "${SONIC_REAL_CONTROL_ACK:-}" == "PHYSICAL_ESTOP_READY" ]] || {
      echo "set SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY only with physical protection and an e-stop operator" >&2
      exit 3
    }
    exec env SONIC_CHECKPOINT="${SONIC_CHECKPOINT:-sonic_v1_1}" \
      bash "$G1PILOT/scripts/run_nx_sonic_navigation.sh"
    ;;
  nx-sonic-status)
    exec bash "$G1PILOT/scripts/run_nx_sonic_navigation.sh" status
    ;;
  nx-sonic-stop)
    exec bash "$G1PILOT/scripts/run_nx_sonic_navigation.sh" stop
    ;;
  *)
    usage
    exit 2
    ;;
esac
