#!/usr/bin/env bash
set -Eeuo pipefail

ACTION="${1:-start}"
NX_HOST="${NX_HOST:-}"
NX_USER="${NX_USER:-dev}"
WORKSTATION_HOST="${WORKSTATION_HOST:-}"
SONIC_CHECKPOINT="${SONIC_CHECKPOINT:-sonic_v1_1}"

usage() {
  cat <<'EOF'
Usage: run_nx_sonic_navigation.sh {start|status|logs|stop}

  start   Start SONIC detached from SSH, then follow its persistent log.
          Ctrl+C or an SSH/Wi-Fi outage closes only the log viewer.
  status  Check the detached controller PID and show its current log.
  logs    Follow the current controller log without owning the controller.
  stop    Request controller termination. Use only after motion is stopped.
EOF
}

case "$ACTION" in
  start|status|logs|stop) ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

if [[ -z "$NX_HOST" ]]; then
  echo "NX_HOST is required; refusing to use a stale robot address." >&2
  echo "Example: NX_HOST=192.168.5.240 $0 $ACTION" >&2
  exit 2
fi

case "$SONIC_CHECKPOINT" in
  sonic_v1_1|v1.1|v1_1) SONIC_CHECKPOINT=sonic_v1_1 ;;
  *)
    echo "Real navigation watchdog is validated only for sonic_v1_1." >&2
    echo "Invalid SONIC_CHECKPOINT: $SONIC_CHECKPOINT" >&2
    exit 2
    ;;
esac

if [[ "$ACTION" == "start" && -z "$WORKSTATION_HOST" ]]; then
  WORKSTATION_HOST="$(
    ip -4 route get "$NX_HOST" 2>/dev/null |
      awk '{for (i = 1; i <= NF; i++) if ($i == "src") {print $(i + 1); exit}}'
  )"
fi
if [[ "$ACTION" == "start" && -z "$WORKSTATION_HOST" ]]; then
  echo "Cannot determine the workstation address used to reach $NX_HOST." >&2
  echo "Set WORKSTATION_HOST explicitly." >&2
  exit 2
fi
# OpenSSH joins command arguments into one remote shell command. An empty
# middle argument is not preserved by that serialization, so status/logs/stop
# used to shift the checkpoint into $2 and fail on an unbound $3. These actions
# do not consume the endpoint, but still pass a non-empty positional placeholder.
REMOTE_WORKSTATION_HOST="${WORKSTATION_HOST:-__unused_for_${ACTION}__}"

REMOTE="${NX_USER}@${NX_HOST}"
# No remote pseudo-TTY is needed: SONIC has no stdin and the management
# actions communicate through ordinary stdout. -T also prevents the complete
# heredoc from being echoed by the NX terminal line discipline.
ssh_opts=(-T -o ServerAliveInterval=5 -o ServerAliveCountMax=2)

echo "NX controller host: $REMOTE"
if [[ "$ACTION" == "start" ]]; then
  echo "SONIC checkpoint: $SONIC_CHECKPOINT"
  echo "ZMQ workstation endpoint: ${WORKSTATION_HOST}:5556"
  echo "SONIC will run in an NX-local detached session."
  echo "Ctrl+C or SSH loss stops only this log viewer; it does NOT stop SONIC."
fi

ssh "${ssh_opts[@]}" "$REMOTE" bash -s -- \
  "$ACTION" "$REMOTE_WORKSTATION_HOST" "$SONIC_CHECKPOINT" <<'REMOTE_SCRIPT'
set -Eeuo pipefail

action="$1"
workstation_host="$2"
checkpoint="$3"

export DEPLOY_DIR="$HOME/sonic/gear_sonic_deploy"
export PATH="$HOME/.local/bin:$PATH"
export TensorRT_ROOT=/usr
export onnxruntime_ROOT=/opt/onnxruntime
export CUDAToolkit_ROOT=/usr/local/cuda
export CUDA_HOME=/usr/local/cuda
export HAS_ROS2=0
export ROS_DOMAIN_ID=50
export SONIC_ORT_INTRA_OP_THREADS=6
export LD_LIBRARY_PATH="$DEPLOY_DIR/thirdparty/unitree_sdk2/thirdparty/lib/aarch64:/opt/onnxruntime/lib:/usr/local/cuda/targets/aarch64-linux/lib:/usr/lib/aarch64-linux-gnu/nvidia:${LD_LIBRARY_PATH:-}"

runtime_dir="$DEPLOY_DIR/run/navigation"
pid_file="$runtime_dir/sonic.pid"
log_pointer="$runtime_dir/current_log"
mkdir -p "$runtime_dir"

pid_is_sonic() {
  local candidate="$1"
  [[ "$candidate" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$candidate" 2>/dev/null || return 1
  [[ -L "/proc/$candidate/exe" ]] || return 1
  [[ "$(readlink -f "/proc/$candidate/exe" 2>/dev/null || true)" == \
     "$DEPLOY_DIR/target/release/g1_deploy_onnx_ref" ]]
}

scan_live_pids() {
  local process_path candidate
  for process_path in /proc/[0-9]*; do
    candidate="${process_path##*/}"
    pid_is_sonic "$candidate" && printf '%s\n' "$candidate"
  done
}

recover_log_pointer() {
  local candidate="$1" argument previous="" logs_dir="" recovered=""
  [[ -r "/proc/$candidate/cmdline" ]] || return 1
  while IFS= read -r -d '' argument; do
    if [[ "$previous" == "--logs-dir" ]]; then
      logs_dir="$argument"
      break
    fi
    previous="$argument"
  done <"/proc/$candidate/cmdline"
  [[ -n "$logs_dir" ]] || return 1
  recovered="$(dirname "$logs_dir")/sonic_navigation_real.log"
  [[ -f "$recovered" ]] || return 1
  printf '%s\n' "$recovered" >"$log_pointer"
}

read_live_pid() {
  local candidate
  local -a discovered=()
  if [[ -s "$pid_file" ]]; then
    candidate="$(<"$pid_file")"
    if pid_is_sonic "$candidate"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  fi
  mapfile -t discovered < <(scan_live_pids)
  if (( ${#discovered[@]} != 1 )); then
    (( ${#discovered[@]} > 1 )) && {
      echo "ERROR: multiple SONIC controllers found: ${discovered[*]}" >&2
    }
    return 1
  fi
  candidate="${discovered[0]}"
  printf '%s\n' "$candidate" >"$pid_file"
  recover_log_pointer "$candidate" || true
  printf '%s\n' "$candidate"
}

current_log() {
  [[ -s "$log_pointer" ]] || return 1
  local candidate
  candidate="$(<"$log_pointer")"
  [[ -f "$candidate" ]] || return 1
  printf '%s\n' "$candidate"
}

case "$action" in
  status)
    if pid="$(read_live_pid)"; then
      echo "SONIC controller RUNNING (NX PID $pid)."
      if log_file="$(current_log)"; then
        echo "Log: $log_file"
        tail -n 20 "$log_file"
      fi
      exit 0
    fi
    echo "SONIC controller is not running." >&2
    exit 1
    ;;

  logs)
    pid="$(read_live_pid)" || {
      echo "SONIC controller is not running." >&2
      exit 1
    }
    log_file="$(current_log)" || {
      echo "No current SONIC log is registered." >&2
      exit 1
    }
    echo "Following $log_file"
    echo "Ctrl+C detaches this viewer; SONIC keeps running on NX PID $pid."
    exec tail --pid="$pid" -n 100 -F "$log_file"
    ;;

  stop)
    pid="$(read_live_pid)" || {
      echo "SONIC controller is not running."
      rm -f "$pid_file"
      exit 0
    }
    echo "Requesting SONIC controller stop (NX PID $pid)."
    echo "This command must only be used after the robot has stopped moving."
    kill -TERM "$pid"
    for _ in $(seq 1 50); do
      kill -0 "$pid" 2>/dev/null || {
        rm -f "$pid_file"
        echo "SONIC controller stopped."
        exit 0
      }
      sleep 0.1
    done
    echo "Controller did not exit after SIGTERM; refusing to force-kill it." >&2
    exit 1
    ;;

  start)
    ;;
esac

mapfile -t existing_pids < <(scan_live_pids)
if (( ${#existing_pids[@]} > 0 )); then
  if (( ${#existing_pids[@]} == 1 )); then
    pid="${existing_pids[0]}"
    printf '%s\n' "$pid" >"$pid_file"
    recover_log_pointer "$pid" || true
    echo "Refusing duplicate controller: SONIC is already running (NX PID $pid)." >&2
  else
    echo "Refusing start: multiple SONIC controllers are already running: ${existing_pids[*]}" >&2
  fi
  echo "Use run_nx_sonic_navigation.sh status/logs; do not start a second LowCmd publisher." >&2
  exit 20
fi
rm -f "$pid_file"

cd "$DEPLOY_DIR"
test -x ./target/release/g1_deploy_onnx_ref
if ! ./target/release/g1_deploy_onnx_ref 2>&1 |
    grep -Fq -- '--safe-stand-token-file'; then
  echo "NX binary does not contain the network-loss watchdog." >&2
  echo "Run G1-Nav-master/scripts/deploy_sonic_network_safety_to_nx.sh first." >&2
  exit 21
fi
if ! ./target/release/g1_deploy_onnx_ref 2>&1 |
    grep -Fq -- '--persistent-controller'; then
  echo "NX binary does not contain persistent-controller support." >&2
  echo "Deploy the validated SONIC network-safety build before continuing." >&2
  exit 21
fi

export SONIC_CHECKPOINT="$checkpoint"
source scripts/select_sonic_checkpoint.sh
safe_token="$DEPLOY_DIR/policy/sonic_v1_1/safe_stand_token.txt"
test -s "$safe_token" || {
  echo "Missing validated NX-local stand token: $safe_token" >&2
  exit 22
}

run_tag="${SONIC_CHECKPOINT}_$(date +%Y%m%d_%H%M%S)"
log_dir="$DEPLOY_DIR/logs/$run_tag"
log_file="$log_dir/sonic_navigation_real.log"
mkdir -p "$log_dir/state"

command=(
  "$DEPLOY_DIR/target/release/g1_deploy_onnx_ref"
  eth10
  "$SONIC_DECODER"
  "$DEPLOY_DIR/reference/example/"
  --obs-config "$SONIC_OBS_CONFIG"
  --encoder-file "$SONIC_ENCODER"
  --planner-file "$SONIC_PLANNER"
  --planner-backend onnx
  --policy-precision 32
  --input-type zmq_manager
  --output-type zmq
  --zmq-host "$workstation_host"
  --zmq-port 5556
  --zmq-topic pose
  --zmq-out-port 5557
  --zmq-out-topic g1_debug
  --logs-dir "$log_dir/state"
  --stream-entry-blend-seconds 2.0
  --persistent-controller
  --safe-stand-token-file "$safe_token"
  --token-timeout-seconds 0.20
  --token-failsafe-blend-seconds 0.30
  --hand-max-joint-speed 0.3
  --max-close-ratio 0.2
)

# Always fork inside setsid. Under ssh -tt, a background command is normally a
# process-group leader, so plain `setsid command &` forks internally and `$!`
# identifies the short-lived setsid parent rather than SONIC. Discover and
# record the real executable PID after the detached child has exec'd.
nohup setsid --fork "${command[@]}" </dev/null >"$log_file" 2>&1 &
launcher_pid=$!
wait "$launcher_pid" || true
printf '%s\n' "$log_file" >"$log_pointer"
pid=""
for _ in $(seq 1 100); do
  mapfile -t started_pids < <(scan_live_pids)
  if (( ${#started_pids[@]} == 1 )); then
    pid="${started_pids[0]}"
    break
  fi
  if (( ${#started_pids[@]} > 1 )); then
    echo "Multiple SONIC controllers appeared during startup: ${started_pids[*]}" >&2
    break
  fi
  sleep 0.1
done
if [[ -z "$pid" ]]; then
  echo "SONIC controller exited during detached startup." >&2
  tail -n 100 "$log_file" >&2 || true
  rm -f "$pid_file"
  exit 23
fi
printf '%s\n' "$pid" >"$pid_file"

echo "SONIC controller started independently (NX PID $pid)."
echo "Persistent log: $log_file"
echo "Waiting for Init Done. Ctrl+C only detaches the viewer."
exec tail --pid="$pid" -n +1 -F "$log_file"
REMOTE_SCRIPT
