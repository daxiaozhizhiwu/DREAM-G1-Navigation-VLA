#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SONIC_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(dirname "$SONIC_ROOT")"
PROJECT_LOG_ROOT="${PROJECT_LOG_ROOT:-$WORKSPACE_ROOT/project_logs}"
TOKEN_LOG_DIR="$PROJECT_LOG_ROOT/token_remote"
TOKEN_LOG="$TOKEN_LOG_DIR/token_remote_$(date +%Y%m%d_%H%M%S).log"
PYTHON="${NAV_PYTHON:-/usr/bin/python3}"
REMOTE="$SONIC_ROOT/gear_sonic/scripts/token_clip_remote.py"
DATASET="${SONIC_TOKEN_DATASET:-$SONIC_ROOT/gear_sonic/data/pose_primitives/derived/sonic_v1_1_motion_control_v3}"
SESSION="sonic_v11_token_real"
NX_HOST="${NX_HOST:-192.168.5.240}"
NX_USER="${NX_USER:-dev}"
WORKSTATION_HOST="${WORKSTATION_HOST:-192.168.5.194}"
ACTION="${1:-start}"

mkdir -p "$TOKEN_LOG_DIR"

[[ -x "$PYTHON" ]] || {
  echo "Python interpreter is not executable: $PYTHON" >&2
  echo "Set NAV_PYTHON to a Python with numpy, pyzmq and tkinter." >&2
  exit 1
}

session_exists() { tmux has-session -t "$SESSION" 2>/dev/null; }

remote_process_pid() {
  local pane_pid candidate
  pane_pid="$(tmux display-message -p -t "$SESSION:remote" '#{pane_pid}')"
  if [[ -r "/proc/$pane_pid/cmdline" ]] &&
      tr '\0' '\n' <"/proc/$pane_pid/cmdline" | grep -Fqx "$REMOTE"; then
    printf '%s\n' "$pane_pid"
    return 0
  fi
  while IFS= read -r candidate; do
    if [[ -r "/proc/$candidate/cmdline" ]] &&
        tr '\0' '\n' <"/proc/$candidate/cmdline" | grep -Fqx "$REMOTE"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done < <(pgrep -P "$pane_pid" 2>/dev/null || true)
  return 1
}

estop_session() {
  if session_exists; then
    # SIGUSR1 is reserved for an explicit low-level STOP. Ordinary Ctrl+C,
    # publisher failure, or network loss must close only the Token stream so
    # the NX-local watchdog can blend to validated stand and remain enabled.
    remote_pid="$(remote_process_pid)" || {
      echo "Token publisher PID not found; use the physical emergency stop." >&2
      return 1
    }
    if ! kill -USR1 "$remote_pid" 2>/dev/null; then
      echo "Unable to signal the Token publisher; use the physical emergency stop." >&2
      return 1
    fi
    sleep 0.5
    tmux send-keys -t "$SESSION:nx" C-c 2>/dev/null || true
  fi
}

disconnect_session() {
  if session_exists; then
    # SIGINT now closes the workstation Token stream without sending the NX
    # low-level STOP. A lost workstation/terminal follows the same path.
    tmux send-keys -t "$SESSION:remote" C-c 2>/dev/null || true
    sleep 0.5
    tmux send-keys -t "$SESSION:nx" C-c 2>/dev/null || true
  fi
  sleep 1
  if session_exists; then
    tmux kill-session -t "$SESSION"
  fi
}

case "$ACTION" in
  estop)
    estop_session
    echo "REAL TOKEN ESTOP sent; verify the physical G1 emergency stop."
    exit 0
    ;;
  stop)
    disconnect_session
    echo "Stopped the real Token stream; NX SONIC remains enabled at stand."
    echo "After stand is confirmed, stop NX SONIC with run_nx_sonic_navigation.sh stop."
    exit 0
    ;;
  status)
    session_exists || { echo "Real token session is not running."; exit 1; }
    tmux list-windows -t "$SESSION" -F '#{window_name}: dead=#{pane_dead}, command=#{pane_current_command}'
    ss -lntp | awk '$4 ~ /:5556$/ || $4 ~ /:5557$/ {print}'
    exit 0
    ;;
  attach)
    exec tmux attach-session -t "$SESSION"
    ;;
  start) ;;
  *) echo "Usage: $0 {start|status|attach|estop|stop}" >&2; exit 2 ;;
esac

if [[ "${SONIC_REAL_CONTROL_ACK:-}" != "PHYSICAL_ESTOP_READY" ]]; then
  echo "Refusing real control: physical safety acknowledgement is missing." >&2
  echo "After support rig, clear area, and physical E-stop operator are ready:" >&2
  echo "  SONIC_REAL_CONTROL_ACK=PHYSICAL_ESTOP_READY $0 start" >&2
  exit 2
fi

if tmux has-session -t sonic_v11_token_remote 2>/dev/null; then
  echo "MuJoCo token remote is still running; stop it first." >&2
  exit 1
fi

NX_HOST="$NX_HOST" NX_USER="$NX_USER" WORKSTATION_HOST="$WORKSTATION_HOST" \
  "$SCRIPT_DIR/real_navigation_preflight.sh" online

disconnect_session
tmux new-session -d -s "$SESSION" -n remote -c "$SONIC_ROOT" \
  "$PYTHON" -u "$REMOTE" \
    --dataset "$DATASET" --real \
    --bind-host "$WORKSTATION_HOST" --port 5556 --rate 50 \
    --feedback-host "$NX_HOST" --feedback-port 5557
tmux set-option -t "$SESSION" remain-on-exit on
printf -v token_log_pipe 'exec cat >>%q' "$TOKEN_LOG"
tmux pipe-pane -o -t "$SESSION:remote" "$token_log_pipe"

for _ in $(seq 1 20); do
  if ss -ltn | awk '{print $4}' | grep -q "${WORKSTATION_HOST}:5556"; then
    break
  fi
  if [[ "$(tmux display-message -p -t "$SESSION:remote" '#{pane_dead}')" == "1" ]]; then
    echo "Real token publisher exited before binding port 5556." >&2
    disconnect_session
    exit 1
  fi
  sleep 0.2
done

tmux new-window -t "$SESSION" -n nx -c "$SONIC_ROOT/G1-Nav-master" \
  env NX_HOST="$NX_HOST" NX_USER="$NX_USER" \
    WORKSTATION_HOST="$WORKSTATION_HOST" SONIC_CHECKPOINT=sonic_v1_1 \
    "$SCRIPT_DIR/run_nx_sonic_navigation.sh"
tmux select-window -t "$SESSION:nx"

nohup gnome-terminal --title='G1 SONIC Real Robot Controller' -- \
  bash -lc "tmux attach-session -t '$SESSION'; exec bash" \
  >/tmp/g1_sonic_token_real_terminal.log 2>&1 &

echo "Real token stack staged; it is NOT armed yet."
echo "Enter the NX SSH password and wait for Init Done."
ready=0
for _ in $(seq 1 240); do
  if tmux capture-pane -pt "$SESSION:nx" -S -300 | grep -Fq "Init Done"; then
    ready=1
    break
  fi
  if [[ "$(tmux display-message -p -t "$SESSION:nx" '#{pane_dead}')" == "1" ]]; then
    echo "NX SONIC controller exited before Init Done." >&2
    disconnect_session
    exit 1
  fi
  sleep 1
done
if [[ "$ready" != "1" ]]; then
  echo "Timed out waiting for NX Init Done; real control remains unarmed." >&2
  disconnect_session
  exit 1
fi

# The attached terminal follows the session's selected window.  Switch it from
# the NX log to the operator prompt only after the controller is initialized.
tmux select-window -t "$SESSION:remote"
echo "NX Init Done detected. The terminal now shows the two-stage Enter gate."
echo "1st Enter: A+X+B+Y equivalent; 2nd Enter: A+X equivalent."
echo "After the stand transition, use the focused keyboard window."
echo "Token operator log: $TOKEN_LOG"
echo "Emergency: $0 estop"
