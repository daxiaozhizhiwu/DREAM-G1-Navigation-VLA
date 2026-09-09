#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
G1_RECEPTION_NETWORK_CONFIG="${G1_RECEPTION_NETWORK_CONFIG:-$ROOT/configs/network/g1_reception_network.env}"
[[ -r "$G1_RECEPTION_NETWORK_CONFIG" ]] || {
  echo "Missing reception network config: $G1_RECEPTION_NETWORK_CONFIG" >&2
  exit 2
}
source "$G1_RECEPTION_NETWORK_CONFIG"
export PYTHONPATH="$ROOT/tools:${PYTHONPATH:-}"
export G1_SOURCE_TIMING_REQUIRED=1
HANDOFF="${G1_NAV_HANDOFF_ROOT:-/home/fq/BJHYZJ_FQ/navigation_handoff_packages/G1建图导航交接包_20260813}"
G1PILOT="$HANDOFF/runtime/g1pilot_ros"
EXTERNAL="$HANDOFF/supplements/external_navigation_interface_from_194_20260813"
HYBRID="/home/fq/BJHYZJ_FQ/navigation_handoff_packages/g1_hybrid_localization_handoff_20260814"
SESSION="g1_fixed_map_relocalize_navigation"
READY_FILE="/tmp/sonic_token_navigation_real_ready_${UID}"
STRAPS_FILE="/tmp/g1_fixed_navigation_straps_removed_${UID}"
NX_OWNERSHIP_FILE="/tmp/g1_fixed_navigation_nx_sonic_owned_${UID}"
LOCAL_DEPS="/home/fq/BJHYZJ_FQ/navigation_handoff_packages/local_runtime_deps_20260813"
export PATH="$LOCAL_DEPS/usr/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
export LD_LIBRARY_PATH="$LOCAL_DEPS/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-50}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$ROOT/configs/navigation/g1_workstation_fastrtps_udp.xml}"
export ROS_DISABLE_DAEMON=1
export NX_HOST="${NX_HOST:-$G1_NX_HOST}"
export NX_USER="${NX_USER:-dev}"
export WORKSTATION_HOST="${WORKSTATION_HOST:-$G1_DREAM_HOST}"
REVIEWED_BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
REVIEWED_VIEWPOINTS="${G1_FIXED_VIEWPOINTS:-$ROOT/configs/navigation/g1_reviewed_inspection_viewpoints.yaml}"
REVIEWED_RELAYS="${G1_FIXED_RELAYS:-$ROOT/configs/navigation/g1_reviewed_navigation_relays.yaml}"
REVIEWED_ALIGNMENT="${G1_REVIEWED_NAVIGATION_ALIGNMENT:-$ROOT/configs/navigation/g1_reviewed_navigation_alignment.json}"
ROBOT_CAMERA_CONFIG="${ROBOT_CAMERA_CONFIG:-$ROOT/configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml}"

usage() {
  echo "usage: $0 {preflight|start|status|attach|stop|estop|shutdown-sonic}"
}

source_ros() {
  set +u
  source /opt/ros/humble/setup.bash
  source "$G1PILOT/install-humble/setup.bash"
  source "$EXTERNAL/install-humble/setup.bash"
  source "$HYBRID/install/setup.bash"
  set -u
}

preflight() {
  for path in \
    "$ROOT/configs/navigation/active_fixed_map/active_map.yaml" \
    "$ROOT/configs/navigation/g1_fixed_map_navigation_gateway.yaml" \
    "$ROOT/tools/g1_fixed_map_contract_publisher.py" \
    "$ROOT/tools/g1_source_timing.py" \
    "$ROOT/tools/g1_world_cloud_scan_bridge.py" \
    "$ROOT/tools/g1_hybrid_localization_web_view.py" \
    "$ROOT/tools/export_g1_reviewed_scene_preview.py" \
    "$ROOT/tools/create_g1_live_map_session.py" \
    "$ROOT/tools/derive_g1_navigation_camera_config.py" \
    "$ROOT/tools/run_g1_active_object_twin.sh" \
    "$ROOT/tools/run_g1_active_scene_twin.sh" \
    "$ROOT/tools/run_g1_frozen_coarse_provider.py" \
    "$ROOT/tools/run_g1_reviewed_relation_rerun.py" \
    "$ROOT/tools/g1_agent_navigation_service.py" \
    "$ROOT/tools/g1_vla_place_replay_handoff.py" \
    "$ROOT/tools/run_object_state_session_gate.py" \
    "$ROOT/tools/run_g1_visual_support_surface_service.py" \
    "$ROOT/tools/run_g1_fine_inspection_demo.sh" \
    "$ROBOT_CAMERA_CONFIG" \
    "$REVIEWED_BUNDLE" \
    "$REVIEWED_VIEWPOINTS" \
    "$REVIEWED_RELAYS" \
    "$REVIEWED_ALIGNMENT" \
    "$HYBRID/src/g1_hybrid_localization/config/hybrid_2d_localization.yaml" \
    "$HYBRID/src/g1_hybrid_localization/config/fixed_map_global_relocalization_20260817.yaml" \
    "$HYBRID/src/g1_hybrid_localization/config/fixed_map_human_reviewed_navigation_20260817.yaml"; do
    [[ -f "$path" ]] || { echo "missing: $path" >&2; return 2; }
  done
  command -v tmux >/dev/null || { echo "tmux is unavailable" >&2; return 2; }
  command -v curl >/dev/null || { echo "curl is unavailable" >&2; return 2; }
  bash "$ROOT/tools/g1_local_navigation_runtime.sh" preflight
  /home/fq/miniforge3/envs/dream/bin/python \
    "$ROOT/tools/validate_g1_saved_navigation_map.py" \
    --map-yaml "$ROOT/configs/navigation/active_fixed_map/active_map.yaml" \
    --robot-radius-m 0.30
  /home/fq/miniforge3/envs/dream/bin/python \
    "$ROOT/tools/verify_g1_frozen_coarse_bundle.py" \
    --bundle "$REVIEWED_BUNDLE"
  /home/fq/miniforge3/envs/dream/bin/python \
    "$ROOT/tools/validate_g1_reviewed_inspection_viewpoints.py" \
    --bundle "$REVIEWED_BUNDLE" \
    --viewpoints "$REVIEWED_VIEWPOINTS"
  /usr/bin/python3 \
    "$ROOT/tools/validate_g1_fixed_map_reviewed_queue.py" \
    --map-yaml "$ROOT/configs/navigation/active_fixed_map/active_map.yaml" \
    --viewpoints "$REVIEWED_VIEWPOINTS" \
    --relays "$REVIEWED_RELAYS" \
    --order table_2,relay_1,relay_2,relay_3,table_1 \
    --robot-radius-m 0.15
  /usr/bin/python3 \
    "$ROOT/tools/validate_g1_fixed_map_reviewed_queue.py" \
    --map-yaml "$ROOT/configs/navigation/active_fixed_map/active_map.yaml" \
    --viewpoints "$REVIEWED_VIEWPOINTS" \
    --relays "$REVIEWED_RELAYS" \
    --order table_2,relay_1,relay_2,relay_3,relay_4 \
    --robot-radius-m 0.15
  /home/fq/miniforge3/envs/dream/bin/python \
    "$ROOT/tools/validate_g1_reviewed_navigation_alignment.py" \
    --alignment "$REVIEWED_ALIGNMENT" \
    --bundle "$REVIEWED_BUNDLE" \
    --map-yaml "$ROOT/configs/navigation/active_fixed_map/active_map.yaml"
  /usr/bin/python3 -m py_compile \
    "$ROOT/tools/g1_fixed_map_contract_publisher.py" \
    "$ROOT/tools/g1_world_cloud_scan_bridge.py" \
    "$ROOT/tools/g1_hybrid_localization_web_view.py" \
    "$ROOT/tools/derive_g1_navigation_camera_config.py" \
    "$ROOT/tools/validate_g1_fixed_map_reviewed_queue.py" \
    "$ROOT/tools/build_local_image_relation_graph.py" \
    "$ROOT/tools/run_g1_reviewed_relation_rerun.py" \
    "$ROOT/tools/run_g1_visual_support_surface_service.py" \
    "$ROOT/tools/run_g1_foundationpose_operation_service.py" \
    "$ROOT/tools/run_g1_omnigibson_mirror.py" \
    "$ROOT/tools/g1_vla_topic_wrapper.py" \
    "$ROOT/tools/g1_agent_navigation_service.py" \
    "$ROOT/tools/g1_vla_place_replay_handoff.py" \
    "$ROOT/tools/run_object_state_session_gate.py" \
    "$ROOT/tools/run_g1_local_inspection.py"
  echo "FIXED_MAP_RELOCALIZE_NAVIGATION_PREFLIGHT_PASS"
  echo "No controller, perception process or motion command was started."
}

lock_web_if_present() {
  curl --max-time 2 -fsS -X POST -H 'Content-Type: application/json' \
    -d '{}' http://127.0.0.1:9882/lock-navigation >/dev/null 2>&1 || true
}

stop_diagnostic_processes() {
  local -a patterns=(
    'tools/g1_hybrid_localization_web_view.py'
    'g1_fixed_map_global_localizer'
    'g1_fixed_map_contract_publisher.py'
    'g1_world_cloud_scan_bridge.py'
    'tools/g1_source_timing.py'
    'g1_amcl_fixed_map_shadow'
  )
  local pattern
  for pattern in "${patterns[@]}"; do
    pkill -INT -f "$pattern" 2>/dev/null || true
  done
  sleep 1
}

wait_for_text() {
  local target="$1" text="$2" timeout_sec="$3"
  local pane_text
  local deadline=$((SECONDS + timeout_sec))
  while (( SECONDS < deadline )); do
    # Join terminal-wrapped lines so readiness does not depend on window width.
    # Capture before matching: grep -q can otherwise SIGPIPE tmux under pipefail.
    pane_text="$(tmux capture-pane -p -J -t "$target" -S -400 2>/dev/null)" || return 1
    grep -Fq -- "$text" <<<"$pane_text" && return 0
    [[ "$(tmux display-message -p -t "$target" '#{pane_dead}' 2>/dev/null || echo 1)" == 1 ]] && return 1
    sleep 1
  done
  return 1
}

wait_for_world_inputs() {
  source_ros
  /usr/bin/python3 - <<'READINESS_PY'
import json
import time
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from g1_source_timing import sample_is_fresh, status_is_fresh

rclpy.init()
node = Node("g1_integrated_world_input_gate")
qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
seen = {"odom": 0, "cloud": 0}
stamps = {"odom": None, "cloud": None}
timing = {}
def on_timing(message):
    global timing
    try:
        payload = json.loads(message.data)
        if isinstance(payload, dict):
            timing = payload
    except (ValueError, TypeError):
        pass
def on_sample(name, message):
    stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
    if not sample_is_fresh(timing, stamp, time.monotonic()):
        seen[name] = 0
        return
    if stamps[name] is None or stamp > stamps[name]:
        seen[name] += 1
        stamps[name] = stamp
node.create_subscription(String, "/g1pilot/perception_source_status", on_timing, qos)
node.create_subscription(Odometry, "/localization/odom_nav", lambda m: on_sample("odom", m), qos)
node.create_subscription(PointCloud2, "/cloud_registered_world_nav", lambda m: on_sample("cloud", m), qos)
deadline = time.monotonic() + 240.0
stable_since = None
ready = False
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.05)
    now = time.monotonic()
    fresh = status_is_fresh(timing, now) and all(sample_is_fresh(timing, stamp, now) for stamp in stamps.values())
    stable_since = (now if stable_since is None else stable_since) if fresh else None
    if stable_since is not None and now - stable_since >= 2.0 and min(seen.values()) >= 10:
        ready = True
        break
node.destroy_node()
rclpy.shutdown()
if not ready:
    raise SystemExit(f"fresh source/transport input timeout: {seen}, timing={timing}")
print(f"world input ready: {seen}; source age and round trip stable for 2s")
READINESS_PY
}

new_window() {
  local name="$1" command="$2"
  tmux new-window -t "$SESSION" -n "$name" -c "$ROOT" \
    "bash -lc $(printf '%q' "$command")"
  tmux set-option -t "$SESSION:$name" remain-on-exit on
}

new_window_with_dashscope() {
  local name="$1" command="$2"
  tmux new-window -t "$SESSION" -n "$name" -c "$ROOT" \
    -e "DASHSCOPE_API_KEY=$DASHSCOPE_API_KEY" \
    "bash -lc $(printf '%q' "$command")"
  tmux set-option -t "$SESSION:$name" remain-on-exit on
}

start_workflow() {
  local vla_camera_pipeline="${G1_VLA_CAMERA_PIPELINE:-enabled}"
  local sequential_vla_handoff="${G1_VLA_SEQUENTIAL_ACTION_HANDOFF:-0}"
  local agent_enabled="${G1_ENABLE_AGENT_HTTP:-${G1_ENABLE_AGENT_HANDOFF:-0}}"
  local agent_navigation_only="${G1_AGENT_NAVIGATION_ONLY:-1}"
  local action_arbiter_host="${G1_ACTION_ARBITER_HOST:-$G1_VLA_HOST}"
  local sonic_action_host="$WORKSTATION_HOST"
  case "$vla_camera_pipeline" in
    enabled|disabled) ;;
    *)
      echo "G1_VLA_CAMERA_PIPELINE must be enabled or disabled" >&2
      return 2
      ;;
  esac
  case "$sequential_vla_handoff" in
    0|1) ;;
    *)
      echo "G1_VLA_SEQUENTIAL_ACTION_HANDOFF must be 0 or 1" >&2
      return 2
      ;;
  esac
  case "$agent_enabled" in
    0|1) ;;
    *)
      echo "G1_ENABLE_AGENT_HTTP must be 0 or 1" >&2
      return 2
      ;;
  esac
  case "$agent_navigation_only" in
    0|1) ;;
    *)
      echo "G1_AGENT_NAVIGATION_ONLY must be 0 or 1" >&2
      return 2
      ;;
  esac
  if [[ "$agent_enabled" == 1 && "${G1_ENABLE_VLA_HANDOFF:-0}" == 1 ]]; then
    echo "Agent HTTP mode and VLA handoff mode are mutually exclusive per run." >&2
    echo "This preserves the validated VLA integration while preventing two task owners." >&2
    return 2
  fi
  if [[ "$agent_enabled" == 1 ]]; then
    [[ "$agent_navigation_only" == 1 ]] || {
      echo "The fq/reception-lan/v1 integration requires G1_AGENT_NAVIGATION_ONLY=1." >&2
      return 2
    }
    # In the new three-party contract VLA is the sole RealSense owner. DREAM
    # exposes only world data and reviewed navigation, regardless of inherited
    # G1_VLA_CAMERA_PIPELINE values in the operator shell.
    vla_camera_pipeline=disabled
    sequential_vla_handoff=0
    sonic_action_host="$action_arbiter_host"
    export G1_WEB_BIND="${G1_WEB_BIND:-0.0.0.0}"
    [[ "${G1_AGENT_REAL_CONTROL_ACK:-}" == "AGENT_HTTP_NAVIGATION_AUTHORIZED" ]] || {
      echo "Set G1_AGENT_REAL_CONTROL_ACK=AGENT_HTTP_NAVIGATION_AUTHORIZED only for an approved Agent navigation test." >&2
      return 3
    }
    if [[ "$action_arbiter_host" != "$WORKSTATION_HOST" ]]; then
      timeout 3 bash -c \
        "</dev/tcp/$action_arbiter_host/5556" 2>/dev/null || {
          echo "External Agent/VLA action arbiter is not listening at $action_arbiter_host:5556." >&2
          echo "DREAM does not own or start that service. Ask the Agent/VLA side to start" >&2
          echo "its navigation relay first, then rerun this workflow." >&2
          return 5
        }
      echo "External Agent/VLA action arbiter TCP precheck PASS: $action_arbiter_host:5556."
    fi
  fi
  if [[ "$agent_enabled" == 0 && ( "$vla_camera_pipeline" == disabled || "$sequential_vla_handoff" == 1 ) ]]; then
    [[ "${G1_ENABLE_VLA_HANDOFF:-0}" == 1 ]] || {
      echo "Camera-disabled/sequential VLA mode requires G1_ENABLE_VLA_HANDOFF=1" >&2
      return 2
    }
  fi
  [[ "${SONIC_REAL_CONTROL_ACK:-}" == "PHYSICAL_ESTOP_READY" ]] || {
    echo "Set SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY only after support protection and a physical E-stop operator are ready." >&2
    return 3
  }
  [[ "$vla_camera_pipeline" == disabled || -n "${DASHSCOPE_API_KEY:-}" ]] || {
    echo "DASHSCOPE_API_KEY is required for arrival-triggered fine inspection." >&2
    echo "Read it silently into this shell before start; it is passed only as" >&2
    echo "the fine worker window environment and is never written to a file." >&2
    return 3
  }
  preflight
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Workflow session already exists. Run '$0 stop' first." >&2
    return 4
  fi
  local nx_action="nx-sonic"
  if env NX_HOST="$NX_HOST" NX_USER="$NX_USER" \
      bash "$G1PILOT/scripts/run_nx_sonic_navigation.sh" status \
      >/dev/null 2>&1; then
    [[ "${G1_REUSE_EXISTING_NX_SONIC_ACK:-}" == \
      "EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED" ]] || {
      echo "NX SONIC is already running. Refusing to alter local navigation" >&2
      echo "processes or attach a new Token adapter without explicit" >&2
      echo "ownership/stand verification. Do not reuse a controller that" >&2
      echo "belongs to another operator or workflow." >&2
      echo "If this is the same validated stand controller, set:" >&2
      echo "G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED" >&2
      return 5
    }
    nx_action="logs"
  else
    local nx_status_rc=$?
    if [[ "$nx_status_rc" != 1 ]]; then
      echo "NX SONIC ownership precheck failed (rc=$nx_status_rc)." >&2
      echo "Refusing to alter any local navigation process while NX state is unknown." >&2
      return 5
    fi
    if [[ "$sequential_vla_handoff" == 1 ]]; then
      echo "Sequential VLA mode requires an already-running NX SONIC " >&2
      echo "whose fixed action endpoint is the external action arbiter; refusing to start " >&2
      echo "a second SONIC instance from DREAM." >&2
      return 5
    fi
  fi
  if [[ "$sequential_vla_handoff" == 1 ]]; then
    local vla_host="$G1_VLA_HOST"
    local vla_user="${G1_VLA_USER:-lgj_4090}"
    local vla_identity="${G1_VLA_SSH_IDENTITY:-/home/fq/.ssh/id_ed25519}"
    ssh -o BatchMode=yes -o ConnectTimeout=6 "$NX_USER@$NX_HOST" \
      "ss -tnH | awk '{print \$5}' | grep -Fq '$vla_host:5556'" || {
        echo "NX SONIC is not currently connected to $vla_host:5556; " >&2
        echo "refusing sequential ownership handoff." >&2
        return 5
      }
    ssh -o BatchMode=yes -o ConnectTimeout=6 -i "$vla_identity" \
      "$vla_user@$vla_host" \
      "pgrep -af 'sequential_navigation_action_relay.py' >/dev/null && \
       pgrep -af 'vla_keyboard_task_adapter.py' >/dev/null && \
       pgrep -af 'vla_topic_bridge.py' >/dev/null && \
       ! ps -eo args= | grep -Eq '[/]g1_groot_n17_inference/rtc_inference.py'" || {
        echo "VLA sequential relay/adapter/bridge readiness check failed, " >&2
        echo "or a standalone VLA action client is still active on $vla_host." >&2
        return 5
      }
    echo "Sequential VLA ownership precheck PASS: NX->$vla_host:5556, relay/adapter/bridge present."
  fi
  if [[ "$agent_enabled" == 1 ]]; then
    echo "Agent navigation-only mode will use the externally prepared action arbiter at $action_arbiter_host:5556."
    echo "DREAM will not start, stop, or reconfigure the Agent/VLA side."
  fi
  lock_web_if_present
  stop_diagnostic_processes

  local mission_stamp mission_out mission_assets live_map_contract reviewed_mesh
  local active_map_image
  local operational_robot_camera_config
  local fine_dir fine_goal fine_history fine_hold fine_status fine_decisions
  mission_stamp="$(date +%Y%m%d_%H%M%S)"
  mission_out="$ROOT/debug/g1_prebuilt_relocalize_reviewed_queue_$mission_stamp"
  mission_assets="$mission_out/prebuilt_assets"
  fine_dir="$mission_out/fine_inspection"
  fine_goal="$fine_dir/navigation_goal_latest.json"
  fine_history="$fine_dir/fine_grained_inspection_history.jsonl"
  fine_hold="$fine_dir/inspection_hold_latest.json"
  fine_status="$fine_dir/fine_grained_inspection_status.json"
  fine_decisions="$fine_dir/operator_queue_decisions.jsonl"
  live_map_contract="$mission_out/live_map_session.json"
  mkdir -p "$mission_out" "$fine_dir"
  /home/fq/miniforge3/envs/dream/bin/python \
    "$ROOT/tools/export_g1_reviewed_scene_preview.py" \
    --bundle "$REVIEWED_BUNDLE" \
    --output-dir "$mission_assets" \
    --maximum-points 250000 \
    > "$mission_out/prebuilt_asset_export.log"
  operational_robot_camera_config="$mission_assets/g1_d435i_navigation_base_camera.yaml"
  /home/fq/miniforge3/envs/dream/bin/python \
    "$ROOT/tools/derive_g1_navigation_camera_config.py" \
    --input "$ROBOT_CAMERA_CONFIG" \
    --output "$operational_robot_camera_config" \
    --yaw-offset-deg 180 \
    --navigation-pose-topic /lidar_odometry/pose_fixed \
    > "$mission_out/navigation_camera_config.log"
  /home/fq/miniforge3/envs/dream/bin/python \
    "$ROOT/tools/create_g1_live_map_session.py" \
    --output "$live_map_contract" \
    --session-id "fixed-map-reviewed-queue-$mission_stamp" \
    --map-frame map \
    --base-frame base_footprint \
    --articulation-root-frame pelvis \
    --base-to-articulation-root-matrix \
      1 0 0 0 0 1 0 0 0 0 1 0.8 0 0 0 1 \
    --navigation-pose-topic /lidar_odometry/pose_fixed \
    --timestamp-policy nearest_host_receive_time_fail_closed \
    --maximum-rgb-pose-delta-ms 350 \
    --source fixed_map_hybrid_localization_reviewed_queue \
    > "$mission_out/live_map_session_create.log"
  reviewed_mesh="$(/home/fq/miniforge3/envs/dream/bin/python - "$REVIEWED_BUNDLE" <<'PY'
import json,sys
print(json.load(open(sys.argv[1],encoding="utf-8"))["artifacts"]["reviewed_nvblox_mesh"]["path"])
PY
)"
  active_map_image="$(/usr/bin/python3 - "$ROOT/configs/navigation/active_fixed_map/active_map.yaml" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1]).resolve()
for line in p.read_text(encoding="utf-8").splitlines():
    if line.strip().startswith("image:"):
        raw = line.split(":", 1)[1].strip().strip("'\"")
        image = Path(raw).expanduser()
        print((image if image.is_absolute() else p.parent / image).resolve())
        break
else:
    raise SystemExit("active map yaml has no image")
PY
)"
  printf '%s\n' "$mission_out" > /tmp/g1_prebuilt_relocalize_reviewed_queue_current

  # Cold cleanup occurs only after an existing NX controller has either been
  # ruled out or explicitly claimed by this operator. It must not disrupt an
  # unowned controller's current workstation adapter while ownership is unknown.
  bash "$G1PILOT/scripts/cleanup_navigation_runtime.sh" --execute
  if [[ "$sequential_vla_handoff" == 1 ]]; then
    local peripheral_tmux_socket="${G1_VLA_PERIPHERAL_TMUX_SOCKET:-g1_vla_peripherals}"
    local peripheral_session
    for peripheral_session in g1_vla_camera_transport g1_vla_hand_transport; do
      tmux -L "$peripheral_tmux_socket" has-session -t "$peripheral_session" 2>/dev/null || {
        echo "Managed VLA peripheral session disappeared during DREAM cleanup: $peripheral_session" >&2
        echo "Refusing to continue to adapter/POSE; restart through tools/g1_demo_cycle.sh." >&2
        return 5
      }
      [[ "$(tmux -L "$peripheral_tmux_socket" display-message -p -t "$peripheral_session" '#{pane_dead}' 2>/dev/null || echo 1)" == 0 ]] || {
        echo "Managed VLA peripheral session is dead after DREAM cleanup: $peripheral_session" >&2
        return 5
      }
    done
    local vla_host_post="$G1_VLA_HOST"
    local vla_user_post="${G1_VLA_USER:-lgj_4090}"
    local vla_identity_post="${G1_VLA_SSH_IDENTITY:-/home/fq/.ssh/id_ed25519}"
    ssh -o BatchMode=yes -o ConnectTimeout=6 -i "$vla_identity_post" \
      "$vla_user_post@$vla_host_post" \
      "cd '/home/$vla_user_post/文档/sonic_wbc/g1_groot_n17_inference' && \
       NX_HOST='$NX_HOST' NX_USER='$NX_USER' ./run_nx_top_camera.sh status | grep -Fq 'nx_top_camera_server.py' && \
       NX_HOST='$NX_HOST' NX_USER='$NX_USER' WORKSTATION_HOST='$vla_host_post' ./run_nx_vla_linkerhand.sh status | grep -Fq 'vla_linkerhand_o7.py'" || {
        echo "VLA camera/LinkerHand failed the post-cleanup liveness gate." >&2
        echo "Navigation remains unstarted; do not proceed to table2." >&2
        return 5
      }
    echo "VLA peripheral post-cleanup gate PASS: isolated tmux, camera and LinkerHand are alive."
  fi
  rm -f "$STRAPS_FILE"

  tmux new-session -d -s "$SESSION" -n adapter -c "$ROOT" \
    "env G1_SOURCE_TIMING_REQUIRED=1 SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY NX_HOST=$NX_HOST NX_USER=$NX_USER WORKSTATION_HOST=$WORKSTATION_HOST TOKEN_NAV_ODOM_TOPIC=/lidar_odometry/pose_fixed FASTRTPS_DEFAULT_PROFILES_FILE=$FASTRTPS_DEFAULT_PROFILES_FILE bash $ROOT/tools/g1_local_navigation_runtime.sh token-adapter"
  tmux set-option -t "$SESSION" remain-on-exit on
  if [[ "$nx_action" == "logs" ]]; then
    new_window nx "env NX_HOST=$NX_HOST NX_USER=$NX_USER WORKSTATION_HOST=$WORKSTATION_HOST bash $G1PILOT/scripts/run_nx_sonic_navigation.sh logs"
  else
    new_window nx "env SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY NX_HOST=$NX_HOST NX_USER=$NX_USER WORKSTATION_HOST=$sonic_action_host bash $ROOT/tools/g1_local_navigation_runtime.sh nx-sonic"
  fi
  tmux select-window -t "$SESSION:nx"

  if command -v gnome-terminal >/dev/null; then
    nohup gnome-terminal --title='G1 Fixed Map Relocalize + Navigation' -- \
      bash -lc "tmux attach-session -t '$SESSION'; exec bash" \
      >/tmp/g1_fixed_map_navigation_terminal.log 2>&1 &
  else
    echo "Attach from another terminal: tmux attach-session -t $SESSION"
  fi

  if [[ "$nx_action" == "logs" ]]; then
    echo "Existing NX SONIC is already running and was status-verified; no NX password is required."
  else
    echo "Enter the NX password in the opened nx window and wait for Init Done."
    wait_for_text "$SESSION:nx" "Init Done" 360 || {
      echo "NX SONIC did not reach Init Done." >&2
      return 5
    }
    printf '%s\n' "started_by_g1_fixed_map_relocalize_navigation_workflow" \
      > "$NX_OWNERSHIP_FILE"
  fi
  if [[ "$agent_enabled" == 1 ]]; then
    echo "NX SONIC target configured as external arbiter $action_arbiter_host:5556."
    echo "The 8001 motion_ready gate will remain false until that arbiter opens the navigation relay back to DREAM."
  fi
  local adapter_listening=0
  for _ in $(seq 1 50); do
    if ss -ltn | awk '{print $4}' | grep -Fq "${WORKSTATION_HOST}:5556"; then
      adapter_listening=1
      break
    fi
    [[ "$(tmux display-message -p -t "$SESSION:adapter" '#{pane_dead}' 2>/dev/null || echo 1)" == 1 ]] && break
    sleep 0.2
  done
  [[ "$adapter_listening" == 1 ]] || {
    echo "Token adapter did not bind ${WORKSTATION_HOST}:5556." >&2
    return 5
  }
  bash "$G1PILOT/scripts/run_token_navigation_adapter.sh" arm
  tmux select-window -t "$SESSION:adapter"
  echo "Use the opened adapter window:"
  echo "  First Enter -> wait for stage 1 stable."
  echo "  KEEP both shoulder straps attached."
  echo "  Second Enter -> enter POSE stand transition."

  local deadline=$((SECONDS + 600))
  while [[ ! -f "$READY_FILE" && $SECONDS -lt $deadline ]]; do
    if [[ "$(tmux display-message -p -t "$SESSION:adapter" '#{pane_dead}' 2>/dev/null || echo 1)" == 1 ]]; then
      echo "Token adapter exited before fresh POSE feedback; keep straps attached and inspect the adapter window." >&2
      return 6
    fi
    sleep 1
  done
  [[ -f "$READY_FILE" ]] || {
    echo "POSE ready file was not created; navigation remains locked." >&2
    return 6
  }
  echo "POSE transition and fresh NX feedback confirmed."
  new_window strap-check "echo 'KEEP STRAPS ATTACHED until the physical check below.'; echo 'Confirm the G1 is bearing its own weight and standing stably in POSE.'; echo 'Only then remove both shoulder straps and clear the MID-360 field.'; read -r -p 'After straps are fully removed and the robot remains stable, press Enter to continue: '; touch $STRAPS_FILE; echo 'Strap-removal acknowledgement recorded.'; sleep 2"
  tmux select-window -t "$SESSION:strap-check"
  local strap_deadline=$((SECONDS + 600))
  while [[ ! -f "$STRAPS_FILE" && $SECONDS -lt $strap_deadline ]]; do
    sleep 1
  done
  [[ -f "$STRAPS_FILE" ]] || {
    echo "Shoulder-strap removal was not confirmed; perception/navigation remain unstarted." >&2
    return 7
  }
  echo "Stable unsupported stand and clear LiDAR field acknowledged. Starting perception without stopping SONIC."

  # Keep the frozen reviewed scene available to the fine worker without
  # rebuilding or mutating its coarse semantic graph.
  new_window coarse "exec /home/fq/miniforge3/envs/dream/bin/python $ROOT/tools/run_g1_frozen_coarse_provider.py --bundle $REVIEWED_BUNDLE --output-dir $fine_dir --duration-sec 7500"
  new_window map-rerun "exec /home/fq/miniforge3/envs/dream/bin/python $ROOT/tools/run_g1_reviewed_relation_rerun.py --semantic-preview $mission_assets/reviewed_semantic_preview.npz --base-graph $fine_dir/scene_graph/scene_graph.json --fine-graph $fine_dir/total_scene_graph_latest.json --agent-graph $mission_out/agent_interface/agent_scene_graph_latest.json --live-support-surface $fine_dir/live_table_support.json --navigation-status $mission_out/web/latest_status.json --rgb-image $mission_out/full_twin/active_object/rgbd_frames/rgb_latest.png --semantic-map-image $mission_out/web/latest.png --lidar-map-image $active_map_image --output-dir $mission_out/reviewed_relation_rerun --grpc-port 9877 --web-port 9876 --advertised-host $WORKSTATION_HOST --duration-sec 7200"
  local map_rerun_ready=0
  for _ in $(seq 1 120); do
    if /usr/bin/python3 - <<'PY' >/dev/null 2>&1
import socket
with socket.create_connection(("127.0.0.1", 9877), timeout=0.2):
    pass
PY
    then
      map_rerun_ready=1
      break
    fi
    [[ "$(tmux display-message -p -t "$SESSION:map-rerun" '#{pane_dead}' 2>/dev/null || echo 1)" == 1 ]] && break
    sleep 0.5
  done
  [[ "$map_rerun_ready" == 1 ]] || {
    echo "Reviewed relation-map browser Rerun did not become ready." >&2
    return 9
  }
  if [[ "$vla_camera_pipeline" == enabled ]]; then
    new_window support "exec /home/fq/miniforge3/envs/dream/bin/python $ROOT/tools/run_g1_visual_support_surface_service.py --scene-graph-root $fine_dir/scene_graph --fine-inspection-root $fine_dir --target-goal $fine_goal --no-coarse-fallback --output $fine_dir/live_table_support.json --shape auto --poll-sec 0.25 --duration-sec 7500"

  # Open the frozen semantic Rerun and reviewed OmniGibson mesh before global
  # localization commits. The object twin starts only read-only RGB-D,
  # FoundationPose and the deferred fine-inspection target directory. The
  # reviewed static Mesh remains the environment authority; no live nvblox
  # reconstruction or incremental Mesh stream is launched. Omni holds G1 samples
  # until the first fresh /lidar_odometry/pose_fixed arrives.
  local object_sync_gate_env="FOUNDATIONPOSE_SUPPORT_CONTACT_CONFIRMATION_FRAMES=5"
  if [[ "$agent_enabled" == 1 ]]; then
    object_sync_gate_env="FOUNDATIONPOSE_SUPPORT_CONTACT_CONFIRMATION_FRAMES=5 OBJECT_SYNC_GATE_FILE=$mission_out/agent_interface/six_d_sync_control.json OBJECT_SYNC_GATE_ENDPOINT=tcp://127.0.0.1:26129"
  fi
  new_window twin "env -u NVBLOX_MESH_ENDPOINT -u NVBLOX_MESH_BIND_ENDPOINT $object_sync_gate_env DREAM_HOST_IP=$WORKSTATION_HOST G1_IP=$NX_HOST G1_SSH=$NX_USER@$NX_HOST ROBOT_CAMERA_CONFIG=$operational_robot_camera_config LIVE_MAP_SESSION_CONTRACT=$live_map_contract SIM_MAP_CALIBRATION=$live_map_contract G1_ODOM_UDP_PORT=26032 MAP_POINTCLOUD=$mission_assets/reviewed_semantic_preview.npz USE_POINTCLOUD_FALLBACK=1 OMNIGIBSON_SHOW_MAP_POINTCLOUD=0 REVIEWED_MAP_MESH=$reviewed_mesh REVIEWED_SCENE_OBJECTS=$mission_assets/scene_objects.json LIVE_SUPPORT_SURFACE=$fine_dir/live_table_support.json EXCLUDE_REVIEWED_TABLE_MESH=1 ADD_TABLE=0 REQUIRE_LIVE_G1=1 ENABLE_RGBD_POSE_TF_BRIDGE=1 ENABLE_TWIN_RERUN_VIEWER=0 TWIN_RERUN_CONNECT_URL=rerun+http://127.0.0.1:9877/proxy VIEWER_RENDER_HZ=24 FOUNDATIONPOSE_DYNAMIC_TARGET_DIR=$fine_dir/foundationpose_target_updates DEPTH_RECOVERY_SUPPORT_SURFACE=$fine_dir/live_table_support.json ALLOW_PENDING_ONLINE_SUPPORT_SURFACE=1 ALLOW_ONLINE_SUPPORT_SURFACE=1 ENABLE_FOUNDATIONPOSE_DEPTH_RECOVERY=0 FOUNDATIONPOSE_SUPPORT_CONTACT_FROM_ONLINE_SURFACE=1 FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_HEIGHT_M=0.02 FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_RISE_M=0.004 HUMAN_HAND_OBJECT_MOTION=0 CLAMP_BOTTOM_ORIGIN_TO_SUPPORT=0 SNAP_BOTTOM_ORIGIN_TO_SUPPORT=0 STATIC_SUPPORTED_OBJECTS=0 ENABLE_RED_COKE_MASK_RECOVERY=1 FOUNDATIONPOSE_CURRENT_RED_BOOTSTRAP=1 FOUNDATIONPOSE_BOOTSTRAP_LEVEL_CAMERA_FROM_RED_AXES=1 MINIMUM_RED_MASK_AXIS_RATIO=2.0 MINIMUM_RED_MASK_PIXELS=1500 COLOR_TRACKING_MAXIMUM_ASSOCIATION_PX=100 COLOR_RECOVERY_MAXIMUM_ASSOCIATION_PX=90 COLOR_RECOVERY_CONFIRMATION_FRAMES=3 CURRENT_RED_BOOTSTRAP_CONFIRMATION_FRAMES=3 CURRENT_RED_BOOTSTRAP_MINIMUM_SEPARATION_PX=100 CURRENT_RED_BOOTSTRAP_MAXIMUM_CENTROID_JITTER_PX=20 FOUNDATIONPOSE_REGISTRATION_ITERATIONS=6 FOUNDATIONPOSE_TRACKING_ITERATIONS=2 FOUNDATIONPOSE_TRACKING_OVERLAY_EVERY_FRAMES=5 FOUNDATIONPOSE_STATE_SYMMETRY_EQUIVALENCE=axial_z FOUNDATIONPOSE_STATE_MINIMUM_DISTINCT_OBJECT_SEPARATION_M=0.055 FOUNDATIONPOSE_STATE_MAXIMUM_UPRIGHT_TILT_DEG=0 FOUNDATIONPOSE_STATE_MAXIMUM_LINEAR_SPEED_MPS=2.0 FOUNDATIONPOSE_STATE_MAXIMUM_ANGULAR_SPEED_DEG_S=720 FOUNDATIONPOSE_STATE_DISABLE_DISCONTINUOUS_REACQUISITION=0 FOUNDATIONPOSE_STATE_TRANSLATION_SLACK_M=0.025 FOUNDATIONPOSE_STATE_ANGULAR_SLACK_DEG=10 FOUNDATIONPOSE_STATE_JUMP_CONFIRMATION_FRAMES=5 FOUNDATIONPOSE_STATE_REACQUIRE_TRANSLATION_M=0.06 FOUNDATIONPOSE_STATE_REACQUIRE_ANGULAR_DEG=30 FOUNDATIONPOSE_MAXIMUM_CAMERA_DEPTH_RESIDUAL_M=0.08 ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1 ALLOW_EMPTY_OBJECT_STREAM=0 RGBD_OPERATION_FPS=15 RGBD_OPERATION_JPEG_QUALITY=92 SAVE_RGBD_FRAMES=1 RGBD_RECENT_FRAME_COUNT=120 ENABLE_GROUND_CONSISTENCY_GATE=0 POSE_TF_READY_ATTEMPTS=1200 RGBD_RELAY_PORT=26120 RGBD_CONTROL_PORT=26121 RGBD_FANOUT_ENDPOINT=tcp://127.0.0.1:26122 FOUNDATIONPOSE_STATE_ENDPOINT=tcp://127.0.0.1:26123 FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT=tcp://127.0.0.1:26124 TRACKED_STATE_ENDPOINT=tcp://127.0.0.1:26125 MANIPULATION_BIND_ENDPOINT=tcp://0.0.0.0:26126 ATTACHMENT_EVENT_ENDPOINT=tcp://0.0.0.0:26127 FOUNDATIONPOSE_HEALTH_ENDPOINT=tcp://127.0.0.1:26128 DURATION_SEC=7200 RERUN_DURATION_SEC=7200 OUT=$mission_out/full_twin/active_object bash $ROOT/tools/run_g1_active_object_twin.sh"
  new_window_with_dashscope fine "env OUT=$fine_dir REL=$fine_dir/scene_graph G1_ROBOT_IP=$NX_HOST G1_ROBOT_CONFIG=$operational_robot_camera_config G1_RELAY_FRAME_DIR=$mission_out/full_twin/active_object/rgbd_frames G1_CAPTURE_CONTROL_PORT=26121 G1_CAPTURE_WIDTH=640 G1_CAPTURE_HEIGHT=360 G1_FINE_TRIGGER_MODE=arrival G1_NAVIGATION_GOAL_FILE=navigation_goal_latest.json G1_INSPECTION_OPERATOR_DECISION_FILE=$fine_decisions FOUNDATIONPOSE_DYNAMIC_TARGET_DIR=$fine_dir/foundationpose_target_updates FOUNDATIONPOSE_HEALTH_ENDPOINT=tcp://127.0.0.1:26128 FOUNDATIONPOSE_REQUIRE_INITIAL_STATE=1 FOUNDATIONPOSE_INITIAL_MINIMUM_STATES=10 FOUNDATIONPOSE_INITIAL_CONSECUTIVE_TRACKING_STATES=5 G1_POST_INSPECTION_HOLD_SEC=10 bash $ROOT/tools/run_g1_fine_inspection_demo.sh"
  local fine_ready=0
  for _ in $(seq 1 600); do
    if /usr/bin/python3 - "$fine_status" <<'PY' >/dev/null 2>&1
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
raise SystemExit(0 if payload.get("worker_ready") is True else 1)
PY
    then
      fine_ready=1
      break
    fi
    [[ "$(tmux display-message -p -t "$SESSION:fine" '#{pane_dead}' 2>/dev/null || echo 1)" == 1 ]] && break
    sleep 0.5
  done
  [[ "$fine_ready" == 1 ]] || {
    echo "Fine-inspection worker did not become ready; navigation remains unstarted." >&2
    return 8
  }
  else
    /usr/bin/python3 - "$fine_status" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
path.write_text(json.dumps({
    "state": "disabled_external_camera_owner",
    "worker_ready": False,
    "camera_pipeline_enabled": False,
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
    if [[ "$agent_enabled" == 1 ]]; then
      echo "Agent navigation-only mode: DREAM OmniGibson/D435i/fine inspection/FoundationPose/6D disabled; VLA is external camera owner."
    else
      # Camera-free sequential VLA visualization retains the immutable reviewed
      # scene in OmniGibson without starting any RGB-D or object-sync process.
      new_window twin "env -u NVBLOX_MESH_ENDPOINT -u NVBLOX_MESH_BIND_ENDPOINT G1_IP=$NX_HOST G1_SSH=$NX_USER@$NX_HOST G1_ODOM_UDP_PORT=26032 SIM_MAP_CALIBRATION=$live_map_contract LIVE_MAP_SESSION_CONTRACT=$live_map_contract MAP_POINTCLOUD=$mission_assets/reviewed_semantic_preview.npz USE_POINTCLOUD_FALLBACK=1 OMNIGIBSON_SHOW_MAP_POINTCLOUD=0 REVIEWED_MAP_MESH=$reviewed_mesh REVIEWED_SCENE_OBJECTS=$mission_assets/scene_objects.json EXCLUDE_REVIEWED_TABLE_MESH=1 ADD_TABLE=0 REQUIRE_LIVE_G1=1 ENABLE_TWIN_RERUN_VIEWER=0 TWIN_RERUN_CONNECT_URL=rerun+http://127.0.0.1:9877/proxy VIEWER_RENDER_HZ=20 DURATION_SEC=7200 RERUN_DURATION_SEC=7200 OUT=$mission_out/full_twin/active_object/twin bash $ROOT/tools/run_g1_active_scene_twin.sh"
      echo "Sequential VLA camera mode: D435i/fine inspection/FoundationPose/6D disabled."
    fi
  fi

  local ros_prefix="source /opt/ros/humble/setup.bash; export PYTHONPATH=$ROOT/tools:\${PYTHONPATH:-} G1_SOURCE_TIMING_REQUIRED=1; export ROS_DOMAIN_ID=$ROS_DOMAIN_ID RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION ROS_DISABLE_DAEMON=1 FASTRTPS_DEFAULT_PROFILES_FILE=$FASTRTPS_DEFAULT_PROFILES_FILE"
  # Exactly one source for each perception topic: NX native DDS. Starting a
  # same-topic UDP mirror as well creates a feedback loop when DDS is reachable.
  # Autonomous navigation needs compact odometry/cloud/map relays, not the
  # mapping-only 3-D support refresh. The latter can saturate the robot Wi-Fi
  # and make pose feedback appear frozen while the feet are still moving.
  new_window source-timing "$ros_prefix; exec /usr/bin/python3 $ROOT/tools/g1_source_timing.py --output-dir $mission_out/source_timing"
  new_window perception "env NX_PERCEPTION_MODE=navigation NX_PERCEPTION_PRESERVE_CONTROL=NAVIGATION_POSE_STABLE NX_HOST=$NX_HOST NX_USER=$NX_USER WORKSTATION_HOST=$WORKSTATION_HOST bash $G1PILOT/scripts/run_nx_perception.sh"
  tmux select-window -t "$SESSION:perception"
  echo "NX perception starts through the scoped passwordless LiDAR lifecycle rule; no password is required."
  wait_for_world_inputs

  new_window map "$ros_prefix; exec /usr/bin/python3 $ROOT/tools/g1_fixed_map_contract_publisher.py --frame-id map"
  new_window localizer "$ros_prefix; source $HYBRID/install/setup.bash; exec ros2 run g1_hybrid_localization hybrid_2d_localizer --ros-args --params-file $HYBRID/src/g1_hybrid_localization/config/hybrid_2d_localization.yaml --params-file $HYBRID/src/g1_hybrid_localization/config/fixed_map_human_reviewed_navigation_20260817.yaml -r __node:=g1_fixed_map_global_localizer -p map_frame:=map -p odom_frame:=fastlio_local -p map_topic:=/codex_fixed_map/static_map -p odom_topic:=/localization/odom_nav -p cloud_topic:=/cloud_registered_world_nav -p cloud_coordinates:=odom_world -p initial_pose_topic:=/codex_fixed_map/initialpose -p output_pose_topic:=/localization/global_pose -p output_confidence_topic:=/localization/confidence -p status_topic:=/codex_fixed_map/status -p matching_cloud_topic:=/codex_fixed_map/matching_cloud -p candidate_cloud_topic:=/codex_fixed_map/candidate_cloud -p prior_cloud_topic:=/codex_fixed_map/prior_cloud -p use_pointcloud:=true -p publish_tf:=false -p publish_matching_cloud_in_map:=true -p assume_identity_initial_pose:=false"
  new_window scan "$ros_prefix; exec /usr/bin/python3 $ROOT/tools/g1_world_cloud_scan_bridge.py"
  new_window gateway "$ros_prefix; source $EXTERNAL/install-humble/setup.bash; exec ros2 run g1_external_navigation map_localization_gateway --ros-args --params-file $ROOT/configs/navigation/g1_fixed_map_navigation_gateway.yaml"
  new_window navigator "$ros_prefix; source $G1PILOT/install-humble/setup.bash; exec ros2 launch g1pilot navigation_sonic.launch.py use_sensor_bridge:=false use_slam:=false use_rviz:=false use_operator_console:=false enable_navigation:=true planning_map_topic:=/g1pilot/navigation_map require_operator:=true"
  local vla_web_args=""
  # The real NX stream is nominally 10 Hz, while three reviewed runs recorded
  # isolated workstation delivery gaps of 0.641, 0.678 and 0.690 seconds.
  # Keep the 0.50-second nav2point/Token odometry timeout as the immediate
  # motion stop, but do not destroy the reviewed transaction unless the input
  # outage lasts beyond this separate bounded persistence window.
  local inspection_web_args="--localization-input-freshness-sec 0.85"
  local queue_start_web_args=""
  local queue_web_args=""
  local reviewed_queue_order="table_2,relay_1,relay_2,relay_3,table_1"
  case "${G1_ENABLE_VLA_HANDOFF:-0}" in
    0) ;;
    1)
      vla_web_args="--enable-vla-handoff --vla-nav-done-topic ${G1_VLA_NAV_DONE_TOPIC:-/nav_done} --vla-grasp-done-topic ${G1_VLA_GRASP_DONE_TOPIC:-/grasp_done} --vla-navigation-port-ready-topic ${G1_VLA_NAVIGATION_PORT_READY_TOPIC:-/vla/navigation_port_ready} --vla-subscriber-wait-timeout-sec ${G1_VLA_SUBSCRIBER_WAIT_TIMEOUT_SEC:-30} --vla-grasp-timeout-sec ${G1_VLA_GRASP_TIMEOUT_SEC:-600} --vla-port-ready-timeout-sec ${G1_VLA_PORT_READY_TIMEOUT_SEC:-30}"
      if [[ "$vla_camera_pipeline" == disabled ]]; then
        vla_web_args="$vla_web_args --vla-handoff-after-navigation-only"
      fi
      ;;
    *)
      echo "G1_ENABLE_VLA_HANDOFF must be 0 or 1" >&2
      return 2
      ;;
  esac
  if [[ "$vla_camera_pipeline" == enabled ]]; then
    inspection_web_args="$inspection_web_args --require-inspection-completion --inspection-goal-output $fine_goal --inspection-history $fine_history --inspection-hold-status $fine_hold --inspection-status $fine_status --inspection-operator-decisions $fine_decisions"
  fi
  if [[ "${G1_ENABLE_VLA_HANDOFF:-0}" == 1 && "$sequential_vla_handoff" == 1 ]]; then
    reviewed_queue_order="table_2,relay_1,relay_2,relay_3,relay_4"
  fi
  if [[ "$agent_enabled" == 0 ]]; then
    queue_web_args="--enable-reviewed-queue --reviewed-queue-order $reviewed_queue_order --auto-dispatch-relay-transitions --relay-transition-settle-sec 1.5 --relay-transition-ready-timeout-sec 45"
  fi
  if [[ "$agent_enabled" == 0 && -n "${G1_REVIEWED_QUEUE_START_AT:-}" ]]; then
    case "$G1_REVIEWED_QUEUE_START_AT" in
      table_2|relay_1|relay_2|relay_3|relay_4|table_1)
        queue_start_web_args="--reviewed-queue-start-at $G1_REVIEWED_QUEUE_START_AT"
        ;;
      *)
        echo "G1_REVIEWED_QUEUE_START_AT is not a reviewed queue ID" >&2
        return 2
        ;;
    esac
  fi
  new_window web "$ros_prefix; exec /usr/bin/python3 $ROOT/tools/g1_hybrid_localization_web_view.py --map-frame map --map-topic /codex_fixed_map/static_map --candidate-cloud-topic /codex_fixed_map/candidate_cloud --matching-cloud-topic /codex_fixed_map/matching_cloud --prior-cloud-topic /codex_fixed_map/prior_cloud --pose-topic /localization/global_pose --status-topic /codex_fixed_map/status --initial-pose-topic /codex_fixed_map/initialpose --viewpoints $REVIEWED_VIEWPOINTS --reviewed-relays $REVIEWED_RELAYS --port 9882 --view-label 'world-cloud fixed-map navigation' --robot-radius-m 0.15 --clearance-cost-radius-m 0.50 --clearance-cost-weight 6.0 --goal-yaw-tolerance-deg 15.0 --table2-goal-yaw-tolerance-deg 8.0 --navigation-arrival-profile-topic /g1pilot/navigation_arrival_profile --no-progress-timeout-sec 18 --lateral-goal-progress-min-m 0.02 --lateral-no-progress-timeout-sec 45 --terminal-adjustment-no-progress-timeout-sec 35 --terminal-adjustment-radius-m 0.40 --operator-control $queue_web_args $queue_start_web_args $vla_web_args --allow-viewpoint-recording --auto-relocalization-recovery --recovery-seed-delay-sec 1.0 --recovery-retry-sec 12.0 --recovery-maximum-attempts 3 --recovery-stable-sec 2.0 $inspection_web_args --output-dir $mission_out/web"
  tmux select-window -t "$SESSION:web"

  for _ in $(seq 1 60); do
    curl --max-time 1 -fsS http://127.0.0.1:9882/status.json >/dev/null 2>&1 && break
    sleep 0.5
  done
  if [[ "${G1_ENABLE_VLA_HANDOFF:-0}" == 1 && "$sequential_vla_handoff" == 1 ]]; then
    new_window place-watch "exec /usr/bin/python3 $ROOT/tools/g1_vla_place_replay_handoff.py --status-url http://127.0.0.1:9882/status.json --output-dir $mission_out/vla_place --task-id fixed-map-vla-demo-$mission_stamp --vla-host $G1_VLA_HOST --vla-user ${G1_VLA_USER:-lgj_4090} --identity ${G1_VLA_SSH_IDENTITY:-/home/fq/.ssh/id_ed25519} --nx-host $NX_HOST --nx-user $NX_USER --duration-sec 7200 --real-motion-authorized"
  fi
  if [[ "$agent_enabled" == 1 ]]; then
    new_window agent-api "exec /usr/bin/python3 $ROOT/tools/g1_agent_navigation_service.py --bind ${G1_AGENT_BIND:-0.0.0.0} --port ${G1_AGENT_PORT:-8001} --web-url http://127.0.0.1:9882 --map-yaml $ROOT/configs/navigation/active_fixed_map/active_map.yaml --reviewed-viewpoints $REVIEWED_VIEWPOINTS --reviewed-relays $REVIEWED_RELAYS --base-graph $fine_dir/scene_graph/scene_graph.json --fine-graph $fine_dir/total_scene_graph_latest.json --camera-rgb $mission_out/full_twin/active_object/rgbd_frames/rgb_latest.png --camera-depth $mission_out/full_twin/active_object/rgbd_frames/depth_latest.png --camera-intrinsics $mission_out/full_twin/active_object/rgbd_frames/intrinsics_latest.npy --six-d-control-file $mission_out/agent_interface/six_d_sync_control.json --output-dir $mission_out/agent_interface --navigation-only --navigation-relay-host $action_arbiter_host --retain-command-result-sec 3600 --motion-authorized"
    for _ in $(seq 1 60); do
      curl --max-time 1 -fsS "http://127.0.0.1:${G1_AGENT_PORT:-8001}/health" >/dev/null 2>&1 && break
      sleep 0.5
    done
  fi
  if command -v xdg-open >/dev/null; then
    xdg-open http://127.0.0.1:9882 >/dev/null 2>&1 || true
  fi
  echo "Integrated UI: http://127.0.0.1:9882"
  echo "Demo recovery: use '安全恢复当前段（保持SONIC站立）' on 9882 after a safe navigation lock; it rebuilds only the first unfinished reviewed leg and never restarts NX SONIC."
  echo "Reviewed semantic/relation Rerun: http://127.0.0.1:9876"
  echo "Mission output: $mission_out"
  if [[ "$agent_enabled" == 1 ]]; then
    echo "Agent HTTP: http://${WORKSTATION_HOST}:${G1_AGENT_PORT:-8001}"
    echo "Master/Agent is the sole task orchestrator; DREAM fixed queue and VLA handoff are disabled."
    echo "DREAM is navigation-only: it does not open RealSense, run fine inspection/6D, publish /nav_done, or control VLA."
  else
    echo "Reviewed queue: ${reviewed_queue_order//,/ -> }; relay2 aligns sideways, relay2->relay3 uses lateral A/D Token motion, and all relay transitions remain automatic."
  fi
  if [[ "$agent_enabled" == 0 && -n "${G1_REVIEWED_QUEUE_START_AT:-}" ]]; then
    echo "Explicit test queue start: $G1_REVIEWED_QUEUE_START_AT (earlier legs are audit-marked as test-start overrides, not claimed as newly completed)."
  fi
  if [[ "$agent_enabled" == 1 ]]; then
    echo "No local continuation is enabled: every one of table2, relay2, relay3 and table1 requires a distinct Agent command_id."
  elif [[ "${G1_ENABLE_VLA_HANDOFF:-0}" == 1 ]]; then
    if [[ "$vla_camera_pipeline" == disabled ]]; then
      echo "Sequential VLA handoff enabled: table2 navigation arrival publishes /nav_done with camera/fine/6D disabled."
      echo "A matching /grasp_done is accepted only after a fresh /vla/navigation_port_ready=true."
      echo "relay4 arrival starts VLA contract g1/navigation-place-coke/v1 automatically; no placement Enter is required."
    else
      echo "VLA handoff enabled: table2 inspection/6D ready publishes /nav_done; matching /grasp_done plus navigation-port-ready releases the automatic relay chain."
    fi
  else
    echo "VLA handoff disabled: table2 requires one Operator continue confirmation; both relay transitions remain automatic."
  fi
  if [[ "$vla_camera_pipeline" == enabled ]]; then
    echo "Fine-inspection handoff: $fine_goal"
    echo "table_1 remains locked until a new matching inspection_completed event appears in $fine_history."
  else
    if [[ "$agent_enabled" == 1 ]]; then
      echo "Fine inspection and object 6D are outside DREAM; Master calls the external VLA/camera services directly."
    else
      echo "Fine inspection and object 6D are disabled for this sequential VLA integration run."
    fi
  fi
  echo "Navigation remains software-locked until localization approval and ARM are clicked."
}

status_workflow() {
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux list-windows -t "$SESSION" -F '#{window_name}: dead=#{pane_dead} command=#{pane_current_command}'
  else
    echo "Workflow tmux session is not running."
  fi
  curl --max-time 2 -fsS http://127.0.0.1:9882/status.json 2>/dev/null || true
  echo
  ss -ltnp | awk '$4 ~ /:5556$/ || $4 ~ /:5557$/ {print}' || true
}

stop_workflow() {
  lock_web_if_present
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    for window in agent-api place-watch web navigator gateway scan localizer map fine support map-rerun coarse perception perception-udp source-timing twin odom-relay strap-check adapter; do
      tmux send-keys -t "$SESSION:$window" C-c 2>/dev/null || true
    done
    sleep 2
    tmux kill-session -t "$SESSION" 2>/dev/null || true
  fi
  rm -f "$STRAPS_FILE"
  rm -f /tmp/g1_prebuilt_relocalize_reviewed_queue_current
  echo "Navigation locked and Token stream closed. NX SONIC is left in its validated stand watchdog."
  echo "After physically confirming stable stand, run '$0 shutdown-sonic' if the controller should exit."
}

case "${1:-}" in
  preflight) preflight ;;
  start) start_workflow ;;
  status) status_workflow ;;
  attach) exec tmux attach-session -t "$SESSION" ;;
  stop) stop_workflow ;;
  estop)
    lock_web_if_present
    exec bash "$G1PILOT/scripts/run_token_navigation_adapter.sh" estop
    ;;
  shutdown-sonic)
    if [[ ! -f "$NX_OWNERSHIP_FILE" && \
          "${G1_SHUTDOWN_EXISTING_NX_SONIC_ACK:-}" != \
          "STOP_THIS_VALIDATED_CONTROLLER" ]]; then
      echo "Refusing to stop NX SONIC: this workflow did not record ownership." >&2
      echo "For an explicitly verified controller, set" >&2
      echo "G1_SHUTDOWN_EXISTING_NX_SONIC_ACK=STOP_THIS_VALIDATED_CONTROLLER" >&2
      exit 3
    fi
    if env NX_HOST="$NX_HOST" NX_USER="$NX_USER" \
      bash "$G1PILOT/scripts/run_nx_sonic_navigation.sh" stop; then
      rm -f "$NX_OWNERSHIP_FILE"
    else
      exit $?
    fi
    ;;
  *) usage; exit 2 ;;
esac
