#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
G1_RECEPTION_NETWORK_CONFIG="${G1_RECEPTION_NETWORK_CONFIG:-$ROOT/configs/network/g1_reception_network.env}"
[[ -r "$G1_RECEPTION_NETWORK_CONFIG" ]] || {
  echo "Missing reception network config: $G1_RECEPTION_NETWORK_CONFIG" >&2
  exit 2
}
source "$G1_RECEPTION_NETWORK_CONFIG"
WORKFLOW="$ROOT/tools/g1_fixed_map_relocalize_navigation_workflow.sh"
LOCAL_DEPS="/home/fq/BJHYZJ_FQ/navigation_handoff_packages/local_runtime_deps_20260813"
export PATH="$LOCAL_DEPS/usr/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
export LD_LIBRARY_PATH="$LOCAL_DEPS/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

VLA_HOST="$G1_VLA_HOST"
VLA_USER="${G1_VLA_USER:-lgj_4090}"
VLA_IDENTITY="${G1_VLA_SSH_IDENTITY:-/home/fq/.ssh/id_ed25519}"
NX_HOST="${NX_HOST:-$G1_NX_HOST}"
NX_USER="${NX_USER:-dev}"
VLA_TARGET="$VLA_USER@$VLA_HOST"
VLA_ROOT="/home/$VLA_USER/文档/sonic_wbc"
VLA_INFERENCE="$VLA_ROOT/g1_groot_n17_inference"
VLA_BRIDGE="$VLA_ROOT/g1_navigation_vla_bridge"
VLA_SONIC="$VLA_ROOT/GR00T-WholeBodyControl"

PROXY_SOCKET="${G1_VLA_PROXY_SOCKET:-/tmp/g1_vla_hf_proxy_${UID}.sock}"
CAMERA_SESSION="g1_vla_camera_transport"
HAND_SESSION="g1_vla_hand_transport"
SONIC_SESSION="g1_nx_sonic_bootstrap"
PERIPHERAL_TMUX_SOCKET="g1_vla_peripherals"
SAFETY_ACK="ROBOT_SUPPORTED_STRAPS_ATTACHED_PHYSICAL_ESTOP_READY"
COLD_ACK="START_NEW_NX_SONIC_AFTER_POWER_CYCLE"

log() { printf '[g1-demo-cycle] %s\n' "$*"; }
die() { printf '[g1-demo-cycle] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
usage: tools/g1_demo_cycle.sh {restart|cold-restart|stop|stop-all|status}

restart
  Typical post-demo reset. Reuses a healthy NX SONIC, but always rebuilds the
  camera and LinkerHand transports under managed tmux, resets staged VLA and
  the four handoff services, verifies live RGB streams and ownership gates,
  then starts DREAM at the two-Enter safety gate.

cold-restart
  Use after G1/NX power loss. Performs stop-all, starts a new NX SONIC, then
  prepares VLA and starts DREAM.

stop
  Locks and stops the current DREAM/VLA transaction while preserving NX SONIC,
  healthy camera, healthy hand bridge and the proxy for a fast next restart.

stop-all
  Stops DREAM and all VLA workstation/NX peripheral processes, plus the proxy.
  NX SONIC is deliberately preserved.

status
  Read-only summary of DREAM, SONIC, camera, hand, staged VLA and bridge state.

Required before restart:
  export G1_DEMO_RESTART_ACK=ROBOT_SUPPORTED_STRAPS_ATTACHED_PHYSICAL_ESTOP_READY

Additional requirement before cold-restart:
  export G1_DEMO_COLD_START_ACK=START_NEW_NX_SONIC_AFTER_POWER_CYCLE
EOF
}

ssh_vla() {
  ssh -o BatchMode=yes -o ConnectTimeout=6 -i "$VLA_IDENTITY" \
    "$VLA_TARGET" "$@"
}

require_local_tools() {
  [[ -f "$WORKFLOW" ]] || die "workflow is missing: $WORKFLOW"
  [[ -r "$VLA_IDENTITY" ]] || die "VLA SSH identity is missing: $VLA_IDENTITY"
  command -v ssh >/dev/null || die "ssh is unavailable"
  command -v tmux >/dev/null || die "tmux is unavailable"
  ssh_vla "true" >/dev/null || die "cannot reach VLA host $VLA_TARGET"
}

require_restart_safety() {
  [[ "${G1_DEMO_RESTART_ACK:-}" == "$SAFETY_ACK" ]] || die \
    "attach both shoulder straps, provide physical E-stop coverage, then set G1_DEMO_RESTART_ACK=$SAFETY_ACK"
}

sonic_status() {
  ssh_vla "cd '$VLA_SONIC' && NX_HOST='$NX_HOST' NX_USER='$NX_USER' bash G1-Nav-master/scripts/run_nx_sonic_navigation.sh status"
}

sonic_running() {
  sonic_status >/dev/null 2>&1
}

sonic_persistent_contract_ready() {
  local output
  output="$(sonic_status 2>&1)" || return 1
  grep -Fq 'SONIC controller RUNNING' <<<"$output" &&
    grep -Fq 'Safety ownership: NX persistent controller ENABLED.' <<<"$output"
}

camera_status() {
  ssh_vla "cd '$VLA_INFERENCE' && INFERENCE_PROFILE=dual NX_HOST='$NX_HOST' NX_USER='$NX_USER' ./run_nx_top_camera.sh status" 2>/dev/null || true
}

camera_healthy() {
  local output
  output="$(camera_status)"
  grep -Fq 'nx_top_camera_server.py' <<<"$output" && grep -Fq ':5555' <<<"$output"
}

hand_status() {
  ssh_vla "cd '$VLA_INFERENCE' && NX_HOST='$NX_HOST' NX_USER='$NX_USER' WORKSTATION_HOST='$VLA_HOST' ./run_nx_vla_linkerhand.sh status" 2>/dev/null || true
}

hand_healthy() {
  grep -Fq 'vla_linkerhand_o7.py' <<<"$(hand_status)"
}

open_tmux_terminal() {
  local session="$1" title="$2"
  local -a tmux_attach=(tmux attach-session -t "$session")
  if [[ "$session" == "$CAMERA_SESSION" || "$session" == "$HAND_SESSION" ]]; then
    tmux_attach=(tmux -L "$PERIPHERAL_TMUX_SOCKET" attach-session -t "$session")
  fi
  if command -v gnome-terminal >/dev/null && [[ -n "${DISPLAY:-}" ]]; then
    nohup gnome-terminal --title="$title" -- \
      bash -lc "export PATH=$(printf %q "$PATH"); export LD_LIBRARY_PATH=$(printf %q "$LD_LIBRARY_PATH"); $(printf '%q ' "${tmux_attach[@]}"); exec bash" \
      >/tmp/${session}_terminal.log 2>&1 &
  else
    log "attach from another terminal: tmux attach-session -t $session"
  fi
}

kill_local_tmux_if_present() {
  local session="$1"
  if [[ "$session" == "$CAMERA_SESSION" || "$session" == "$HAND_SESSION" ]]; then
    tmux -L "$PERIPHERAL_TMUX_SOCKET" has-session -t "$session" 2>/dev/null && \
      tmux -L "$PERIPHERAL_TMUX_SOCKET" kill-session -t "$session" || true
  else
    tmux has-session -t "$session" 2>/dev/null && tmux kill-session -t "$session" || true
  fi
}

proxy_http_code() {
  ssh_vla "HTTPS_PROXY=http://127.0.0.1:17890 curl -I -L --max-time 15 -sS -o /dev/null -w '%{http_code}' https://huggingface.co/api/models/nvidia/Cosmos-Reason2-2B" 2>/dev/null || true
}

proxy_http_ready_bounded() {
  local attempts="${1:-3}"
  local delay_sec="${2:-2}"
  local attempt code
  for attempt in $(seq 1 "$attempts"); do
    code="$(proxy_http_code)"
    if [[ "$code" == 200 ]]; then
      return 0
    fi
    log "VLA model proxy probe $attempt/$attempts returned HTTP ${code:-none}"
    (( attempt < attempts )) && sleep "$delay_sec"
  done
  return 1
}

remote_proxy_listening() {
  ssh_vla "ss -ltnH | grep -q '127.0.0.1:17890'"
}

stop_precisely_matched_unmanaged_proxy() {
  local proc pid executable arguments
  for proc in /proc/[0-9]*; do
    pid="${proc##*/}"
    executable="$(readlink -f "$proc/exe" 2>/dev/null || true)"
    [[ "${executable##*/}" == ssh ]] || continue
    arguments="$(tr '\0' ' ' <"$proc/cmdline" 2>/dev/null || true)"
    [[ "$arguments" == *"127.0.0.1:17890:127.0.0.1:7890"* ]] || continue
    [[ "$arguments" == *"$VLA_TARGET"* ]] || continue
    log "stopping precisely matched unmanaged VLA proxy pid=$pid"
    kill -TERM "$pid" 2>/dev/null || true
  done
}

start_proxy() {
  local code
  if ssh -S "$PROXY_SOCKET" -O check "$VLA_TARGET" >/dev/null 2>&1; then
    if proxy_http_ready_bounded 3 2; then
      log "reusing healthy ControlSocket VLA model proxy"
      return
    fi
    ssh -S "$PROXY_SOCKET" -O exit "$VLA_TARGET" >/dev/null 2>&1 || true
    rm -f "$PROXY_SOCKET"
  fi
  # Older/manual launches may own the dedicated remote port without using the
  # current ControlSocket. Reuse them only after an end-to-end HTTP check.
  if remote_proxy_listening; then
    if proxy_http_ready_bounded 3 2; then
      log "reusing healthy existing VLA model proxy on remote port 17890"
      return
    fi
    stop_precisely_matched_unmanaged_proxy
    sleep 1
    remote_proxy_listening && die \
      "remote port 17890 is occupied by an unhealthy/unowned tunnel; refusing to replace it"
  fi
  rm -f "$PROXY_SOCKET"
  timeout 2 bash -c '</dev/tcp/127.0.0.1/7890' 2>/dev/null || die \
    "local HTTP proxy 127.0.0.1:7890 is unavailable; start it before VLA model preparation"
  ssh -M -S "$PROXY_SOCKET" -fN \
    -o BatchMode=yes -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=20 -o ServerAliveCountMax=3 \
    -i "$VLA_IDENTITY" \
    -R 127.0.0.1:17890:127.0.0.1:7890 "$VLA_TARGET"
  proxy_http_ready_bounded 3 2 || die \
    "VLA model proxy validation failed after bounded retries"
  log "VLA model proxy ready"
}

stop_proxy() {
  ssh -S "$PROXY_SOCKET" -O exit "$VLA_TARGET" >/dev/null 2>&1 || true
  rm -f "$PROXY_SOCKET"
  stop_precisely_matched_unmanaged_proxy
}

lock_dream_if_present() {
  curl --max-time 2 -fsS -X POST -H 'Content-Type: application/json' \
    -d '{}' http://127.0.0.1:9882/lock-navigation >/dev/null 2>&1 || true
}

vla_client_active() {
  ssh_vla "ps -eo args= | grep -Eq '[/]g1_groot_n17_inference/rtc_inference.py'"
}

place_replay_active() {
  ssh_vla "ps -eo args= | grep -Eq '[/](groot_vla_tokens/replay_place_coke_sequence|g1_navigation_vla_bridge/navigation_place_coke_adapter).py.*--execute'"
}

request_active_place_replay_stop() {
  place_replay_active || return 0
  log "active place-coke replay detected; interrupting only its workstation Token stream"
  ssh_vla "pids=\$(pgrep -f '[/](groot_vla_tokens/replay_place_coke_sequence|g1_navigation_vla_bridge/navigation_place_coke_adapter).py.*--execute' || true); [[ -n \"\$pids\" ]] && kill -INT \$pids"
  local deadline=$((SECONDS + 15))
  while place_replay_active && (( SECONDS < deadline )); do sleep 1; done
  place_replay_active && die \
    "place replay did not close its workstation stream; keep physical E-stop coverage"
  log "place replay stream closed; NX SONIC stand watchdog was preserved"
}

request_active_vla_stop() {
  vla_client_active || return 0
  log "active VLA client detected; requesting policy pause and port release"
  ssh_vla "pgrep -af '$VLA_BRIDGE/vla_topic_bridge.py' >/dev/null && pgrep -af '$VLA_BRIDGE/vla_keyboard_task_adapter.py' >/dev/null" || die \
    "VLA client is active without the validated stop bridge; use the physical E-stop and VLA operator recovery"
  ssh_vla "set +u; source /opt/ros/humble/setup.bash; set -u; export ROS_DOMAIN_ID=50 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=0; timeout 12 ros2 topic pub --once /vla/task_stop_requested std_msgs/msg/Bool '{data: true}'" >/dev/null || die \
    "VLA stop request was not acknowledged"
  local deadline=$((SECONDS + 25))
  while vla_client_active && (( SECONDS < deadline )); do sleep 1; done
  vla_client_active && die \
    "VLA client did not release the action port; do not kill it blindly"
  log "VLA client stopped and action port released"
}

reset_transaction_processes() {
  lock_dream_if_present
  request_active_place_replay_stop
  request_active_vla_stop
  bash "$WORKFLOW" stop
  ssh_vla "cd '$VLA_BRIDGE' && ./run_handoff_services.sh stop && ./run_staged_vla_stack.sh stop"
  kill_local_tmux_if_present g1_vla_place_replay
}

stop_all_peripherals() {
  if ! ssh_vla "set +e; cd '$VLA_INFERENCE'; NX_HOST='$NX_HOST' NX_USER='$NX_USER' ./run_nx_top_camera.sh stop; NX_HOST='$NX_HOST' NX_USER='$NX_USER' WORKSTATION_HOST='$VLA_HOST' ./run_nx_vla_linkerhand.sh stop"; then
    # Expected after a G1/NX power cycle: there is no remote peripheral
    # process to stop, and cleanup must continue to the new SONIC bootstrap.
    log "NX peripheral stop could not connect; continuing cold cleanup"
  fi
  kill_local_tmux_if_present "$CAMERA_SESSION"
  kill_local_tmux_if_present "$HAND_SESSION"
}

start_camera_if_needed() {
  local force_restart="${1:-0}"
  if [[ "$force_restart" != 1 ]] && camera_healthy; then
    log "reusing healthy VLA dual-camera server"
    return
  fi
  log "restarting VLA dual-camera server under managed tmux"
  ssh_vla "cd '$VLA_INFERENCE' && NX_HOST='$NX_HOST' NX_USER='$NX_USER' ./run_nx_top_camera.sh stop" >/dev/null || true
  kill_local_tmux_if_present "$CAMERA_SESSION"
  local remote identity target command
  remote="cd '$VLA_INFERENCE' && INFERENCE_PROFILE=dual NX_HOST='$NX_HOST' NX_USER='$NX_USER' ./run_nx_top_camera.sh start"
  printf -v identity '%q' "$VLA_IDENTITY"
  printf -v target '%q' "$VLA_TARGET"
  printf -v command '%q' "$remote"
  tmux -L "$PERIPHERAL_TMUX_SOCKET" new-session -d -s "$CAMERA_SESSION" -c "$ROOT" \
    "exec ssh -tt -i $identity $target $command"
  open_tmux_terminal "$CAMERA_SESSION" 'G1 VLA dual camera'
  local deadline=$((SECONDS + 75))
  while ! camera_healthy && (( SECONDS < deadline )); do sleep 1; done
  camera_healthy || die "camera did not reach process+port 5555 readiness"
  local ready_marker=""
  deadline=$((SECONDS + 30))
  while (( SECONDS < deadline )); do
    ready_marker="$(tmux -L "$PERIPHERAL_TMUX_SOCKET" capture-pane -p -J -t "$CAMERA_SESSION" -S -300 2>/dev/null || true)"
    grep -Fq 'CAMERA_READY mode=dual' <<<"$ready_marker" && break
    sleep 1
  done
  grep -Fq 'CAMERA_READY mode=dual' <<<"$ready_marker" || die \
    "managed camera session did not confirm CAMERA_READY mode=dual"
  # A process that dies immediately after binding 5555 is not reusable.
  sleep 3
  camera_healthy || die "camera lost process/port readiness during stabilization"
  [[ "$(tmux -L "$PERIPHERAL_TMUX_SOCKET" display-message -p -t "$CAMERA_SESSION" '#{pane_dead}' 2>/dev/null || echo 1)" == 0 ]] || die \
    "managed camera transport exited during stabilization"
  probe_camera_frames || die \
    "camera process/port is present but fresh ego_view+left_wrist frames were not received"
  log "VLA dual-camera server ready"
}

probe_camera_frames() {
  ssh -o BatchMode=yes -o ConnectTimeout=6 -i "$VLA_IDENTITY" \
    "$VLA_TARGET" \
    "cd '$VLA_SONIC' && NX_HOST='$NX_HOST' G1_CAMERA_PORT='$G1_CAMERA_PORT' PYTHONPATH='$VLA_SONIC' timeout 15 '$VLA_INFERENCE/.venv/bin/python' -" \
    <"$ROOT/tools/probe_g1_vla_camera_stream.py"
}

start_hand_if_needed() {
  local force_restart="${1:-0}"
  if [[ "$force_restart" != 1 ]] && hand_healthy; then
    log "reusing healthy VLA LinkerHand bridge"
    return
  fi
  log "restarting LinkerHand under managed tmux (enter NX sudo password in the opened hand terminal if prompted)"
  ssh_vla "cd '$VLA_INFERENCE' && NX_HOST='$NX_HOST' NX_USER='$NX_USER' WORKSTATION_HOST='$VLA_HOST' ./run_nx_vla_linkerhand.sh stop" >/dev/null || true
  kill_local_tmux_if_present "$HAND_SESSION"
  local remote identity target command
  remote="cd '$VLA_INFERENCE' && NX_HOST='$NX_HOST' NX_USER='$NX_USER' WORKSTATION_HOST='$VLA_HOST' ./run_nx_vla_linkerhand.sh start"
  printf -v identity '%q' "$VLA_IDENTITY"
  printf -v target '%q' "$VLA_TARGET"
  printf -v command '%q' "$remote"
  tmux -L "$PERIPHERAL_TMUX_SOCKET" new-session -d -s "$HAND_SESSION" -c "$ROOT" \
    "exec ssh -tt -i $identity $target $command"
  open_tmux_terminal "$HAND_SESSION" 'G1 VLA LinkerHand'
  local deadline=$((SECONDS + 120))
  while ! hand_healthy && (( SECONDS < deadline )); do sleep 1; done
  hand_healthy || die \
    "LinkerHand did not become ready; inspect/attach tmux session $HAND_SESSION"
  local ready_marker=""
  deadline=$((SECONDS + 30))
  while (( SECONDS < deadline )); do
    ready_marker="$(tmux -L "$PERIPHERAL_TMUX_SOCKET" capture-pane -p -J -t "$HAND_SESSION" -S -300 2>/dev/null || true)"
    grep -Fq 'VLA_LINKERHAND_READY' <<<"$ready_marker" && break
    sleep 1
  done
  grep -Fq 'VLA_LINKERHAND_READY' <<<"$ready_marker" || die \
    "managed LinkerHand session did not confirm VLA_LINKERHAND_READY"
  [[ "$(tmux -L "$PERIPHERAL_TMUX_SOCKET" display-message -p -t "$HAND_SESSION" '#{pane_dead}' 2>/dev/null || echo 1)" == 0 ]] || die \
    "managed LinkerHand transport exited during startup"
  log "VLA LinkerHand bridge ready"
}

prepare_vla_stack() {
  local force_peripherals="${1:-0}"
  start_proxy
  start_camera_if_needed "$force_peripherals"
  start_hand_if_needed "$force_peripherals"
  log "preparing VLA PolicyServer"
  ssh_vla "cd '$VLA_BRIDGE'; ./run_handoff_services.sh stop; ./run_staged_vla_stack.sh stop; export INFERENCE_MODE=rtc INFERENCE_PROFILE=dual MODEL_PATH='$VLA_ROOT/ckpt/checkpoint-15000' PROMPT='Pick up the Coke can from the table.' HTTPS_PROXY=http://127.0.0.1:17890 HTTP_PROXY=http://127.0.0.1:17890 https_proxy=http://127.0.0.1:17890 http_proxy=http://127.0.0.1:17890 NO_ALBUMENTATIONS_UPDATE=1; ./run_staged_vla_stack.sh prepare"
  local deadline=$((SECONDS + 180))
  while ! ssh_vla "ss -ltnH | grep -q '127.0.0.1:5551'" && (( SECONDS < deadline )); do
    sleep 2
  done
  ssh_vla "ss -ltnH | grep -q '127.0.0.1:5551'" || die \
    "PolicyServer did not bind 127.0.0.1:5551"
  log "PolicyServer ready; starting four handoff services"
  ssh_vla "cd '$VLA_BRIDGE'; timeout 4 ./run_handoff_services.sh start >/tmp/g1_demo_cycle_handoff_start.log 2>&1 || true"
  deadline=$((SECONDS + 30))
  while ! ssh_vla "pgrep -af '$VLA_BRIDGE/sequential_navigation_action_relay.py' >/dev/null && pgrep -af '$VLA_BRIDGE/vla_completion_evidence_adapter.py' >/dev/null && pgrep -af '$VLA_BRIDGE/vla_keyboard_task_adapter.py' >/dev/null && pgrep -af '$VLA_BRIDGE/vla_topic_bridge.py' >/dev/null" && (( SECONDS < deadline )); do
    sleep 1
  done
}

cold_cleanup_transaction_processes() {
  # In a real cold restart the NX action consumer is gone. Do not require the
  # live VLA Topic stop handshake from the previous boot; instead use the
  # VLA-provided graceful workstation session stop commands only.
  lock_dream_if_present
  request_active_place_replay_stop
  bash "$WORKFLOW" stop
  ssh_vla "cd '$VLA_BRIDGE' && ./run_handoff_services.sh stop && ./run_staged_vla_stack.sh stop"
  kill_local_tmux_if_present g1_vla_place_replay
}

verify_vla_ready() {
  sonic_running || die "NX SONIC is not running"
  camera_healthy || die "VLA camera is not healthy"
  hand_healthy || die "VLA LinkerHand bridge is not healthy"
  probe_camera_frames || die \
    "camera frame stream failed immediately before DREAM startup"
  ssh_vla "ss -ltnH | grep -q '127.0.0.1:5551'" || die "PolicyServer 5551 is not ready"
  ssh_vla "pgrep -af '$VLA_BRIDGE/sequential_navigation_action_relay.py' >/dev/null && pgrep -af '$VLA_BRIDGE/vla_completion_evidence_adapter.py' >/dev/null && pgrep -af '$VLA_BRIDGE/vla_keyboard_task_adapter.py' >/dev/null && pgrep -af '$VLA_BRIDGE/vla_topic_bridge.py' >/dev/null" || die \
    "one or more VLA handoff services are missing"
  vla_client_active && die "VLA action client started before /nav_done"
  ssh_vla "owner=\$(ss -ltnp | grep '$VLA_HOST:5556' || true); grep -Fq 'sequential_navigation_action_relay.py' <<<\"\$owner\" || pgrep -af '$VLA_BRIDGE/sequential_navigation_action_relay.py' >/dev/null" || die \
    "navigation action relay does not own/serve $VLA_HOST:5556"
  ssh_vla "log=\$(readlink -f '$VLA_ROOT/project_logs/navigation_vla_services/latest'); grep -Fq 'navigation_relay_opened' \"\$log/action_relay.log\"" || die \
    "navigation_relay_opened was not confirmed"
  ssh_vla "ssh -o BatchMode=yes -o ConnectTimeout=5 '$NX_USER@$NX_HOST' \"ss -tnH | grep -Fq '$VLA_HOST:5556'\"" || die \
    "NX SONIC is not connected to $VLA_HOST:5556"
  log "VLA/NX sequential ownership validation PASS"
}

start_sonic_if_needed() {
  if sonic_running; then
    if sonic_persistent_contract_ready; then
      log "reusing healthy persistent NX SONIC"
      return
    fi
    [[ "${G1_DEMO_COLD_START_ACK:-}" == "$COLD_ACK" ]] || die \
      "running NX SONIC lacks persistent-controller safety ownership; keep straps attached and rerun with G1_DEMO_COLD_START_ACK=$COLD_ACK"
    log "replacing incompatible legacy NX SONIC under explicit cold-start + strap/E-stop authorization"
    ssh_vla "cd '$VLA_SONIC' && NX_HOST='$NX_HOST' NX_USER='$NX_USER' bash G1-Nav-master/scripts/run_nx_sonic_navigation.sh stop"
    local stop_deadline=$((SECONDS + 15))
    while sonic_running && (( SECONDS < stop_deadline )); do sleep 1; done
    sonic_running && die \
      "legacy NX SONIC did not stop cleanly; refusing to start another controller"
  fi
  [[ "${G1_DEMO_COLD_START_ACK:-}" == "$COLD_ACK" ]] || die \
    "NX SONIC is absent; for a supported cold boot set G1_DEMO_COLD_START_ACK=$COLD_ACK"
  kill_local_tmux_if_present "$SONIC_SESSION"
  local remote identity target command
  remote="cd '$VLA_SONIC' && NX_HOST='$NX_HOST' NX_USER='$NX_USER' WORKSTATION_HOST='$VLA_HOST' SONIC_CHECKPOINT=sonic_v1_1 bash G1-Nav-master/scripts/run_nx_sonic_navigation.sh start"
  printf -v identity '%q' "$VLA_IDENTITY"
  printf -v target '%q' "$VLA_TARGET"
  printf -v command '%q' "$remote"
  tmux new-session -d -s "$SONIC_SESSION" -c "$ROOT" \
    "exec ssh -tt -i $identity $target $command"
  open_tmux_terminal "$SONIC_SESSION" 'G1 NX SONIC cold start'
  local deadline=$((SECONDS + 420))
  while ! sonic_running && (( SECONDS < deadline )); do sleep 2; done
  sonic_running || die "NX SONIC did not reach RUNNING; inspect $SONIC_SESSION"
  log "NX SONIC process is running; waiting for Init Done"
  local status=""
  while (( SECONDS < deadline )); do
    status="$(sonic_status || true)"
    grep -Fq 'Init Done' <<<"$status" && break
    sleep 2
  done
  grep -Fq 'Init Done' <<<"$status" || die \
    "SONIC process exists but Init Done was not confirmed; inspect $SONIC_SESSION"
  log "NX SONIC Init Done confirmed"
}

start_dream() {
  log "starting DREAM; complete the two adapter Enters within ten minutes"
  cd "$ROOT"
  exec env \
    -u G1_REVIEWED_QUEUE_START_AT -u DASHSCOPE_API_KEY \
    SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY \
    G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED \
    G1_ENABLE_VLA_HANDOFF=1 \
    G1_VLA_SEQUENTIAL_ACTION_HANDOFF=1 \
    G1_VLA_CAMERA_PIPELINE=disabled \
    G1_VLA_HOST="$VLA_HOST" \
    G1_VLA_USER="$VLA_USER" \
    G1_VLA_SSH_IDENTITY="$VLA_IDENTITY" \
    G1_VLA_PERIPHERAL_TMUX_SOCKET="$PERIPHERAL_TMUX_SOCKET" \
    G1_ENABLE_AGENT_HTTP=0 \
    G1_ENABLE_AGENT_HANDOFF=0 \
    bash "$WORKFLOW" start
}

show_status() {
  log "DREAM"
  bash "$WORKFLOW" status || true
  log "NX SONIC"
  sonic_status || true
  log "VLA camera"
  camera_status
  log "VLA hand"
  hand_status
  log "VLA staged stack / bridge"
  ssh_vla "cd '$VLA_BRIDGE'; ./run_staged_vla_stack.sh status; ./run_handoff_services.sh status; ss -ltnp | grep -E ':5551|:5556' || true" || true
  log "relay4 place replay"
  local mission_out=""
  mission_out="$(cat /tmp/g1_prebuilt_relocalize_reviewed_queue_current 2>/dev/null || true)"
  if [[ -n "$mission_out" && -f "$mission_out/vla_place/place_handoff_status.json" ]]; then
    cat "$mission_out/vla_place/place_handoff_status.json"
  else
    echo "Automatic place watcher has no status file for the current mission."
  fi
}

main() {
  local action="${1:-}"
  case "$action" in
    -h|--help|help|'') usage; exit 0 ;;
    restart|cold-restart|stop|stop-all|status) ;;
    *) usage >&2; exit 2 ;;
  esac
  require_local_tools
  if [[ "$action" == status ]]; then show_status; exit 0; fi
  if [[ "$action" == stop ]]; then
    reset_transaction_processes
    log "DREAM/VLA transaction stopped; SONIC/camera/hand/proxy preserved"
    exit 0
  fi
  if [[ "$action" == stop-all ]]; then
    reset_transaction_processes
    stop_all_peripherals
    stop_proxy
    log "all workstation/VLA peripheral processes stopped; NX SONIC preserved"
    exit 0
  fi
  require_restart_safety
  # Both normal and cold restarts own fresh camera/hand SSH transports. A
  # process inherited from an old foreground terminal is not demo-reusable.
  local force_peripherals=1
  if [[ "$action" == cold-restart ]]; then
    [[ "${G1_DEMO_COLD_START_ACK:-}" == "$COLD_ACK" ]] || die \
      "cold-restart requires G1_DEMO_COLD_START_ACK=$COLD_ACK"
    if sonic_running; then
      # A caller may select cold-restart before actually power-cycling. Keep
      # the live controller and use the normal safe stop handshake.
      log "cold-restart requested while SONIC is running; preserving it and safely stopping the live transaction"
      reset_transaction_processes
    else
      cold_cleanup_transaction_processes
    fi
    stop_all_peripherals
    stop_proxy
    force_peripherals=1
  else
    reset_transaction_processes
  fi
  start_sonic_if_needed
  prepare_vla_stack "$force_peripherals"
  verify_vla_ready
  start_dream
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
