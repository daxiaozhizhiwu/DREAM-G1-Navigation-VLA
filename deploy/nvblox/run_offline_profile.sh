#!/usr/bin/env bash
set -eo pipefail

# Run inside the pinned Isaac ROS 3.2 container.

source /opt/ros/humble/setup.bash
set +u
source /workspaces/isaac_ros-dev/install/setup.bash
set -u

MODE="${1:?usage: run_offline_profile.sh MODE BAG INPUT_AUDIT OUTPUT_DIR}"
BAG="${2:?usage: run_offline_profile.sh MODE BAG INPUT_AUDIT OUTPUT_DIR}"
INPUT_AUDIT="${3:?usage: run_offline_profile.sh MODE BAG INPUT_AUDIT OUTPUT_DIR}"
OUT="${4:?usage: run_offline_profile.sh MODE BAG INPUT_AUDIT OUTPUT_DIR}"
ROOT="${DREAM_ROOT:-/workspaces/isaac_ros-dev/DREAM}"

if [[ -e "$OUT" ]]; then
  echo "refusing existing output: $OUT" >&2
  exit 2
fi
if [[ ! -e "$BAG" ]]; then
  echo "rosbag input does not exist: $BAG" >&2
  exit 2
fi
if [[ ! -f "$INPUT_AUDIT" ]]; then
  echo "input audit does not exist: $INPUT_AUDIT" >&2
  exit 2
fi
mkdir -p "$OUT/mesh_stream"

node_pid=""
stream_pid=""
cleanup() {
  trap - EXIT INT TERM
  if [[ -n "$stream_pid" ]]; then kill -INT "$stream_pid" 2>/dev/null || true; fi
  # The ros2 CLI starts the actual nvblox executable as a child. nvblox is
  # launched in its own session below so the whole process group is stopped.
  if [[ -n "$node_pid" ]]; then kill -INT -- "-$node_pid" 2>/dev/null || true; fi
  if [[ -n "$stream_pid" ]]; then wait "$stream_pid" 2>/dev/null || true; fi
  if [[ -n "$node_pid" ]]; then wait "$node_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM

setsid bash "$ROOT/deploy/nvblox/run_g1_nvblox_node.sh" "$MODE" \
  >"$OUT/nvblox.log" 2>&1 &
node_pid=$!

service_ready=0
for _attempt in $(seq 1 60); do
  if ros2 service type /nvblox_node/save_ply >/dev/null 2>&1; then
    service_ready=1
    break
  fi
  if ! kill -0 "$node_pid" 2>/dev/null; then
    echo "nvblox exited during startup" >&2
    tail -n 80 "$OUT/nvblox.log" >&2 || true
    exit 4
  fi
  sleep 0.5
done
if [[ "$service_ready" != 1 ]]; then
  echo "nvblox save_ply service did not become ready within 30 seconds" >&2
  tail -n 80 "$OUT/nvblox.log" >&2 || true
  exit 4
fi

python3 "$ROOT/tools/run_nvblox_mesh_stream.py" \
  --source recorded_rosbag \
  --mesh-topic /nvblox_node/mesh \
  --bind-endpoint "${NVBLOX_MESH_BIND_ENDPOINT:-tcp://0.0.0.0:56050}" \
  --output-dir "$OUT/mesh_stream" >"$OUT/mesh_stream.log" 2>&1 &
stream_pid=$!
sleep "${NVBLOX_SUBSCRIBER_WARMUP_SEC:-1}"

ros2 bag play "$BAG" >"$OUT/rosbag_play.log" 2>&1
sleep 3
if ! kill -0 "$node_pid" 2>/dev/null; then
  echo "nvblox exited while processing the rosbag" >&2
  tail -n 80 "$OUT/nvblox.log" >&2 || true
  exit 4
fi
timeout 30s ros2 service call /nvblox_node/save_ply nvblox_msgs/srv/FilePath \
  "{file_path: '$OUT/reconstruction_mesh.ply'}" >"$OUT/save_ply.log" 2>&1
timeout 30s ros2 service call /nvblox_node/save_timings nvblox_msgs/srv/FilePath \
  "{file_path: '$OUT/timings.txt'}" >"$OUT/save_timings.log" 2>&1
timeout 30s ros2 service call /nvblox_node/save_rates nvblox_msgs/srv/FilePath \
  "{file_path: '$OUT/rates.txt'}" >"$OUT/save_rates.log" 2>&1
for service_log in save_ply.log save_timings.log save_rates.log; do
  if ! grep -q 'success=True' "$OUT/$service_log"; then
    echo "nvblox service reported failure: $service_log" >&2
    cat "$OUT/$service_log" >&2
    exit 4
  fi
done

kill -INT "$stream_pid" 2>/dev/null || true
wait "$stream_pid" || true
stream_pid=""
kill -INT -- "-$node_pid" 2>/dev/null || true
wait "$node_pid" || true
node_pid=""

ply_path="$(find "$OUT" -maxdepth 1 -type f -name '*mesh*.ply' | head -1)"
python3 "$ROOT/tools/finalize_nvblox_profile_run.py" \
  --mode "$MODE" \
  --input-audit "$INPUT_AUDIT" \
  --mesh-stream-report "$OUT/mesh_stream/report.json" \
  --ply "${ply_path:-$OUT/reconstruction_mesh.ply}" \
  --timings "$OUT/timings.txt" \
  --rates "$OUT/rates.txt" \
  --output "$OUT/report.json"
