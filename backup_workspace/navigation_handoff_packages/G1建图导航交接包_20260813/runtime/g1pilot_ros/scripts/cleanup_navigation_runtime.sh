#!/usr/bin/env bash
set -Eeuo pipefail

ACTION="${1:---execute}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
ROS_DOMAIN="${ROS_DOMAIN_ID:-50}"

case "$ACTION" in
  --execute|--dry-run) ;;
  *)
    echo "Usage: $0 [--execute|--dry-run]" >&2
    exit 2
    ;;
esac

if [[ ! -f "$ROS_SETUP" ]]; then
  echo "ROS2 Humble setup not found: $ROS_SETUP" >&2
  exit 2
fi

echo "[navigation cold-start] scanning for stale project processes..."

# Select only processes whose command line belongs to this navigation stack,
# then include their descendants.  Protect this cleanup process and every
# ancestor so invoking it from a new run_nx_perception.sh cannot terminate the
# new terminal that is performing the cleanup.
mapfile -t TARGET_PIDS < <(python3 - <<'PY'
import os
from pathlib import Path

patterns = (
    "run_nx_perception.sh",
    "g1_lidar_mapping_docker.sh",
    "navigation_sonic.launch.py",
    "/g1pilot/lib/g1pilot/g1_sensor_bridge",
    "/g1pilot/lib/g1pilot/dijkstra_planner",
    "/g1pilot/lib/g1pilot/nav2point",
    "/g1pilot/lib/g1pilot/operator_console",
    "sonic_token_navigation_controller.py",
    "run_token_navigation_adapter.sh",
    "run_nx_sonic_navigation.sh",
    "g1_deploy_onnx_ref",
)


def process_table():
    table = {}
    for item in Path("/proc").iterdir():
        if not item.name.isdigit():
            continue
        pid = int(item.name)
        try:
            stat = (item / "stat").read_text()
            # The command name is parenthesized and may contain spaces.  The
            # first field after its final ')' is state; the next is PPID.
            suffix = stat.rsplit(")", 1)[1].strip().split()
            ppid = int(suffix[1])
            raw = (item / "cmdline").read_bytes()
            command = raw.replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            ).strip()
        except (FileNotFoundError, PermissionError, ProcessLookupError,
                ValueError, IndexError):
            continue
        table[pid] = (ppid, command)
    return table


table = process_table()
protected = set()
cursor = os.getpid()
while cursor > 1 and cursor not in protected:
    protected.add(cursor)
    entry = table.get(cursor)
    if entry is None:
        break
    cursor = entry[0]

selected = {
    pid for pid, (_ppid, command) in table.items()
    if pid not in protected and command
    and any(pattern in command for pattern in patterns)
}

# A ROS launch child such as robot_state_publisher need not repeat the launch
# filename in its own argv.  Expand the exact descendant tree of matched
# launch/wrapper processes without touching unrelated workstation programs.
changed = True
while changed:
    changed = False
    for pid, (ppid, _command) in table.items():
        if pid in protected or pid in selected:
            continue
        if ppid in selected:
            selected.add(pid)
            changed = True

for pid in sorted(selected):
    print(pid)
PY
)

if (( ${#TARGET_PIDS[@]} == 0 )); then
  echo "[navigation cold-start] no stale local project process found."
else
  echo "[navigation cold-start] stale local processes:"
  pid_csv="$(IFS=,; echo "${TARGET_PIDS[*]}")"
  ps -o pid=,ppid=,stat=,etime=,comm= -p "$pid_csv" || true
fi

if [[ "$ACTION" == "--dry-run" ]]; then
  exit 0
fi

remaining_pids() {
  local pid state
  for pid in "$@"; do
    if kill -0 "$pid" 2>/dev/null; then
      state="$(ps -o stat= -p "$pid" 2>/dev/null | xargs || true)"
      [[ "$state" == Z* ]] || echo "$pid"
    fi
  done
}

wait_for_exit() {
  local attempts="$1"
  shift
  local -a remaining=("$@")
  local _
  for _ in $(seq 1 "$attempts"); do
    mapfile -t remaining < <(remaining_pids "${remaining[@]}")
    (( ${#remaining[@]} == 0 )) && return 0
    sleep 0.25
  done
  printf '%s\n' "${remaining[@]}"
  return 1
}

if (( ${#TARGET_PIDS[@]} > 0 )); then
  # INT lets ROS launch, SSH and the Token adapter publish/enter their normal
  # fail-closed shutdown paths.  TERM and finally KILL are limited to the
  # already-resolved project PIDs so a wedged legacy process cannot survive a
  # nominal cold start and publish a second cmd_vel/scan stream.
  kill -INT "${TARGET_PIDS[@]}" 2>/dev/null || true
  mapfile -t STILL_RUNNING < <(
    wait_for_exit 20 "${TARGET_PIDS[@]}" || true
  )
  if (( ${#STILL_RUNNING[@]} > 0 )); then
    kill -TERM "${STILL_RUNNING[@]}" 2>/dev/null || true
    mapfile -t STILL_RUNNING < <(
      wait_for_exit 12 "${STILL_RUNNING[@]}" || true
    )
  fi
  if (( ${#STILL_RUNNING[@]} > 0 )); then
    kill -KILL "${STILL_RUNNING[@]}" 2>/dev/null || true
    mapfile -t STILL_RUNNING < <(
      wait_for_exit 8 "${STILL_RUNNING[@]}" || true
    )
  fi
  if (( ${#STILL_RUNNING[@]} > 0 )); then
    echo "[navigation cold-start] ERROR: stale processes survived cleanup:" >&2
    printf '  PID %s\n' "${STILL_RUNNING[@]}" >&2
    exit 3
  fi
fi

# These files only release/record one Token-adapter session.  Reusing a stale
# file could arm a newly started adapter before the new NX controller is ready.
rm -f \
  "/tmp/sonic_token_navigation_real_start_${UID}" \
  "/tmp/sonic_token_navigation_real_release_${UID}" \
  "/tmp/sonic_token_navigation_real_ready_${UID}"

# Wait for DDS discovery to forget the stopped core nodes.  This also catches
# another workstation publishing the same navigation stack: local PID cleanup
# cannot stop that host, so fail instead of starting a conflicting controller.
CORE_NODE_PATTERN='^/(g1_sensor_bridge|dijkstra_planner|nav2point_sonic|operator_console|sonic_token_navigation_adapter)$'
GRAPH_NODES=""
for _ in $(seq 1 10); do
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
        ros2 node list --no-daemon --spin-time 1 2>/dev/null || true
      ' bash "$ROS_SETUP"
  } 2>/dev/null)"
  if ! grep -Eq "$CORE_NODE_PATTERN" <<<"$GRAPH_NODES"; then
    break
  fi
  sleep 0.5
done

if grep -Eq "$CORE_NODE_PATTERN" <<<"$GRAPH_NODES"; then
  echo "[navigation cold-start] ERROR: navigation nodes still exist in ROS domain $ROS_DOMAIN:" >&2
  grep -E "$CORE_NODE_PATTERN" <<<"$GRAPH_NODES" | sort -u | sed 's/^/  /' >&2
  echo "They may be running on another host; refusing to start a conflicting stack." >&2
  exit 4
fi

if ss -ltnp | awk '$4 ~ /:5556$/ || $4 ~ /:5557$/ {found=1} END {exit !found}'; then
  echo "[navigation cold-start] ERROR: ZMQ navigation port 5556/5557 is still occupied." >&2
  ss -ltnp | awk '$4 ~ /:5556$/ || $4 ~ /:5557$/ {print}' >&2
  exit 5
fi

echo "[navigation cold-start] local navigation runtime is clean."
