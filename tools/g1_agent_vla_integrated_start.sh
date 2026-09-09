#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Source only the validated SSH/NX/camera/hand helpers. g1_demo_cycle.sh keeps
# its original CLI behavior when executed directly.
source "$ROOT/tools/g1_demo_cycle.sh"

BRAIN_VLA_ROOT="$VLA_ROOT/g1_brain_vla_bridge"
BRAIN_VLA_RUNTIME="$BRAIN_VLA_ROOT/run_agent_vla_runtime.sh"
WORKFLOW_SESSION="g1_fixed_map_relocalize_navigation"
NETWORK_SYNC="$ROOT/tools/g1_sync_reception_network.sh"

sync_reception_network() {
  [[ -x "$NETWORK_SYNC" ]] || die "network sync is missing or not executable: $NETWORK_SYNC"
  # The local navigation/VLA preparation must remain usable while the Windows
  # Agent is temporarily offline. The Agent-side one-click still performs its
  # own strict DREAM/VLA preflight before it can submit a task.
  bash "$NETWORK_SYNC" runtime-sync
}

usage_agent_vla() {
  cat <<'EOF'
usage: tools/g1_agent_vla_integrated_start.sh {preflight|start|resume|status|vla-console|stop}

preflight
  Offline/local and remote --check only. Starts no controller or robot action.

start
  From the DREAM workstation, safely prepares the VLA-host relay/HTTP service,
  starts or reuses NX SONIC, restarts the managed camera and coke LinkerHand,
  verifies ownership, then enters the DREAM two-Enter/strap/localization flow.

resume
  Does not restart SONIC, relay, camera or hand. It verifies the already-live
  components and starts only DREAM. Use after preparation succeeded but the
  orchestrator exited before the DREAM adapter window was created.

status
  Read-only status for DREAM, NX, VLA relay/HTTP, camera and hand.

vla-console
  Opens the remote VLA HTTP tmux in a local terminal. Use its single Enter only
  when place is waiting_operator_approval and the physical scene is safe.

stop
  Stops DREAM and the managed VLA HTTP/relay only after action inactivity is
  confirmed. NX SONIC, camera and LinkerHand are preserved.

Required for start:
  export G1_DEMO_RESTART_ACK=ROBOT_SUPPORTED_STRAPS_ATTACHED_PHYSICAL_ESTOP_READY

Additionally when NX SONIC is absent after a G1 power cycle:
  export G1_DEMO_COLD_START_ACK=START_NEW_NX_SONIC_AFTER_POWER_CYCLE
EOF
}

open_brain_vla_console() {
  local identity target remote
  printf -v identity '%q' "$VLA_IDENTITY"
  printf -v target '%q' "$VLA_TARGET"
  remote="tmux attach-session -t g1_brain_vla_bridge"
  if command -v gnome-terminal >/dev/null && [[ -n "${DISPLAY:-}" ]]; then
    nohup gnome-terminal --title='G1 Agent VLA status + place approval' -- \
      bash -lc "exec ssh -tt -i $identity $target $(printf '%q' "$remote")" \
      >/tmp/g1_agent_vla_console_terminal.log 2>&1 &
    log "opened the VLA status/place-approval console on this workstation"
  else
    exec ssh -tt -i "$VLA_IDENTITY" "$VLA_TARGET" "$remote"
  fi
}

brain_vla_runtime_healthy() {
  ssh_vla "set -eu; \
    test \"\$(pgrep -af '[s]equential_navigation_action_relay.py' | wc -l)\" -eq 1; \
    ss -ltnH | awk '{print \$4}' | grep -Eq '(^|:)5556$'; \
    curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:8091/health >/dev/null"
}

refuse_active_vla_action() {
  vla_client_active && die \
    "a pick action client is active; wait for its terminal handoff before restart"
  place_replay_active && die \
    "a place action client is active; wait for its terminal handoff before restart"
  ssh_vla "! pgrep -af '[p]ick_action_hook.py|[p]lace_action_hook.py' >/dev/null" || die \
    "a brain-VLA hook is active; refusing to change action ownership"
}

stop_legacy_vla_services() {
  # Old direct-navigation handoff processes and the Agent relay must never
  # coexist. These launchers stop workstation services only, not NX SONIC.
  ssh_vla "cd '$VLA_BRIDGE'; ./run_handoff_services.sh stop; ./run_staged_vla_stack.sh stop"
}

clear_verified_cold_start_pico_manager() {
  local listener
  listener="$(ssh_vla "ss -ltnH 'sport = :5556' 2>/dev/null || true")"
  [[ -n "$listener" ]] || return 0

  # A previous idle Agent run may already own 5556 through the one validated
  # sequential navigation relay.  It is not a stale pico manager and must not
  # be rejected merely because the persistent NX controller is connected.
  if ssh_vla "test \"\$(pgrep -af '[s]equential_navigation_action_relay.py' | wc -l)\" -eq 1; \
      ! pgrep -af '[p]ick_action_hook.py|[p]lace_action_hook.py|[r]un_vla_inference.py|[n]avigation_place_coke_adapter.py' >/dev/null"; then
    log "preserving the existing managed sequential navigation relay on port 5556"
    return 0
  fi

  [[ "${G1_DEMO_COLD_START_ACK:-}" == "$COLD_ACK" ]] || die \
    "VLA port 5556 is occupied outside the managed relay; automatic cleanup is allowed only for an explicitly acknowledged cold start"
  sonic_running && die \
    "VLA port 5556 is occupied while NX SONIC is running; refusing to replace a potentially live action source"

  log "checking whether port 5556 is the known stale pico manager from an earlier manual session"
  ssh -T -o BatchMode=yes -o ConnectTimeout=6 -i "$VLA_IDENTITY" \
    "$VLA_TARGET" bash -s -- "$VLA_SONIC" <<'REMOTE_PICO_CLEANUP'
set -Eeuo pipefail
expected_cwd="$1"
mapfile -t candidates < <(
  for proc in /proc/[0-9]*; do
    [[ -r "$proc/cmdline" ]] || continue
    command="$(tr '\0' ' ' <"$proc/cmdline" | sed 's/ $//')"
    [[ "$command" == *"gear_sonic/scripts/pico_manager_thread_server.py --manager --port 5556"* ]] || continue
    printf '%s\n' "${proc##*/}"
  done
)
[[ "${#candidates[@]}" -eq 1 ]] || {
  echo "ERROR: port 5556 is not owned by exactly one recognized pico manager." >&2
  ss -ltnp 'sport = :5556' >&2 || true
  exit 3
}
pid="${candidates[0]}"
[[ "$(readlink -f "/proc/$pid/cwd")" == "$expected_cwd" ]] || {
  echo "ERROR: recognized pico manager has an unexpected working directory." >&2
  exit 3
}
if pgrep -af '[r]tc_inference.py|[r]un_vla_inference.py|[n]avigation_place_coke_adapter.py|[p]ick_action_hook.py|[p]lace_action_hook.py' >/dev/null; then
  echo "ERROR: a VLA action is active; refusing stale-manager cleanup." >&2
  exit 4
fi
kill -INT "$pid"
for _ in $(seq 1 50); do
  kill -0 "$pid" 2>/dev/null || break
  sleep 0.1
done
if kill -0 "$pid" 2>/dev/null; then
  kill -TERM "$pid"
fi
for _ in $(seq 1 50); do
  kill -0 "$pid" 2>/dev/null || break
  sleep 0.1
done
! kill -0 "$pid" 2>/dev/null || {
  echo "ERROR: stale pico manager did not exit; refusing force-kill." >&2
  exit 5
}
! ss -ltnH 'sport = :5556' | grep -q . || {
  echo "ERROR: port 5556 is still occupied after verified cleanup." >&2
  exit 5
}
echo "STALE_PICO_MANAGER_STOPPED sonic_untouched=true parent_terminal_untouched=true port_5556=free"
REMOTE_PICO_CLEANUP
}

start_brain_vla_runtime() {
  if brain_vla_runtime_healthy; then
    log "reusing healthy Agent VLA HTTP + sequential action relay"
    return
  fi
  # The manager itself refuses an active action. It can remove an unresponsive
  # HTTP-only tmux after confirming no hook/action process, and rolls the relay
  # back if HTTP startup fails.
  ssh_vla "cd '$BRAIN_VLA_ROOT'; ./run_agent_vla_runtime.sh stop" >/dev/null || true
  ssh_vla "cd '$BRAIN_VLA_ROOT'; \
    BRAIN_VLA_REAL_ACTION_ACK=PHYSICAL_ESTOP_READY \
    ./run_agent_vla_runtime.sh start"
  local deadline=$((SECONDS + 20))
  while ! brain_vla_runtime_healthy && (( SECONDS < deadline )); do
    sleep 1
  done
  brain_vla_runtime_healthy || die \
    "VLA Agent runtime did not reach relay:5556 + HTTP:8091 readiness"
  log "VLA Agent runtime ready"
}

verify_agent_vla_ready() {
  sonic_running || die "NX SONIC is not running"
  camera_healthy || die "VLA dual-camera transport is not healthy"
  hand_healthy || die "VLA LinkerHand bridge is not healthy"
  if ! proxy_http_ready_bounded 3 2; then
    log "VLA model proxy became unhealthy during peripheral startup; rebuilding it"
    start_proxy
    proxy_http_ready_bounded 3 2 || die \
      "VLA model reverse proxy 127.0.0.1:17890 cannot reach Hugging Face after rebuild"
  fi
  probe_camera_frames || die \
    "VLA camera exists but fresh ego_view + left_wrist frames were not received"
  brain_vla_runtime_healthy || die "VLA Agent runtime lost readiness"
  ssh_vla "ssh -o BatchMode=yes -o ConnectTimeout=5 '$NX_USER@$NX_HOST' \
    \"ss -tnH | grep -Fq '$VLA_HOST:5556'\"" || die \
    "NX SONIC is not connected to the VLA arbiter $VLA_HOST:5556"
  log "Agent/VLA/NX ownership validation PASS"
}

start_dream_agent_mode() {
  log "starting DREAM Agent navigation-only mode"
  cd "$ROOT"
  exec env \
    -u G1_ENABLE_AGENT_HANDOFF \
    -u G1_ENABLE_VLA_HANDOFF \
    -u G1_REVIEWED_QUEUE_START_AT \
    -u G1_VLA_HOST \
    -u G1_VLA_USER \
    -u G1_VLA_SSH_IDENTITY \
    -u DASHSCOPE_API_KEY \
    SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY \
    G1_REUSE_EXISTING_NX_SONIC_ACK=EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED \
    G1_ENABLE_AGENT_HTTP=1 \
    G1_AGENT_NAVIGATION_ONLY=1 \
    G1_AGENT_REAL_CONTROL_ACK=AGENT_HTTP_NAVIGATION_AUTHORIZED \
    G1_ACTION_ARBITER_HOST="$VLA_HOST" \
    G1_ENABLE_AGENT_HANDOFF=0 \
    G1_ENABLE_VLA_HANDOFF=0 \
    G1_VLA_SEQUENTIAL_ACTION_HANDOFF=0 \
    G1_VLA_CAMERA_PIPELINE=disabled \
    bash "$WORKFLOW" start
}

agent_vla_status() {
  log "DREAM"
  bash "$WORKFLOW" status || true
  log "NX SONIC"
  sonic_status || true
  log "VLA Agent HTTP/relay"
  ssh_vla "cd '$BRAIN_VLA_ROOT'; ./run_agent_vla_runtime.sh status" || true
  log "VLA camera"
  camera_status
  log "VLA hand"
  hand_status
}

agent_vla_preflight() {
  require_local_tools
  bash "$NETWORK_SYNC" check
  bash -n "$ROOT/tools/g1_demo_cycle.sh" "$0" "$WORKFLOW"
  ssh_vla "cd '$BRAIN_VLA_ROOT'; ./run_agent_vla_runtime.sh check"
  bash "$WORKFLOW" preflight
  echo "G1_AGENT_VLA_INTEGRATED_PREFLIGHT_PASS robot_actions_started=false"
}

main_agent_vla() {
  local action="${1:-}"
  case "$action" in
    preflight) agent_vla_preflight ;;
    status)
      require_local_tools
      agent_vla_status
      ;;
    stop)
      require_local_tools
      refuse_active_vla_action
      bash "$WORKFLOW" stop
      ssh_vla "cd '$BRAIN_VLA_ROOT'; ./run_agent_vla_runtime.sh stop"
      log "DREAM and VLA HTTP/relay stopped; NX SONIC/camera/hand preserved"
      ;;
    start)
      sync_reception_network
      require_local_tools
      require_restart_safety
      refuse_active_vla_action
      if tmux has-session -t "$WORKFLOW_SESSION" 2>/dev/null; then
        log "stopping the previous idle DREAM workstation session"
        bash "$WORKFLOW" stop
      fi
      stop_legacy_vla_services
      start_proxy
      clear_verified_cold_start_pico_manager
      start_brain_vla_runtime
      start_sonic_if_needed
      # Always rebuild camera/hand transports for a new full reception run.
      start_camera_if_needed 1
      start_hand_if_needed 1
      verify_agent_vla_ready
      open_brain_vla_console
      start_dream_agent_mode
      ;;
    resume)
      sync_reception_network
      require_local_tools
      require_restart_safety
      refuse_active_vla_action
      tmux has-session -t "$WORKFLOW_SESSION" 2>/dev/null && die \
        "DREAM workflow already exists; inspect status instead of duplicating it"
      start_proxy
      verify_agent_vla_ready
      open_brain_vla_console
      start_dream_agent_mode
      ;;
    vla-console)
      require_local_tools
      brain_vla_runtime_healthy || die "VLA Agent runtime is not healthy"
      open_brain_vla_console
      ;;
    -h|--help|help|'') usage_agent_vla ;;
    *) usage_agent_vla >&2; exit 2 ;;
  esac
}

main_agent_vla "$@"
