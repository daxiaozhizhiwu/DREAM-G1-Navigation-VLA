#!/usr/bin/env bash
# Foreground supervisor for the GPU-side, read-only S2 relay and Rerun chain.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_HOST="${S2_GPU_HOST:-10.11.32.63}"
LAPTOP_HOST="${S2_LAPTOP_HOST:-10.11.32.179}"
GRPC_PORT="${S2_RERUN_GRPC_PORT:-9877}"
WEB_PORT="${S2_RERUN_WEB_PORT:-9876}"
RUN_DIR="${S2_GPU_LIVE_RUN_DIR:-${ROOT}/audits/s2_live_$(date +%Y%m%d_%H%M%S)}"
SAVE_RRD="${S2_SAVE_RRD:-false}"

for value_name in GRPC_PORT WEB_PORT; do
  value="${!value_name}"
  if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]] || (( value > 65535 )); then
    echo "[s2-gpu-live] ${value_name} 必须是 1-65535 的端口" >&2
    exit 2
  fi
done
if [[ "${GRPC_PORT}" == "${WEB_PORT}" ]]; then
  echo "[s2-gpu-live] gRPC 与 Web 端口不能相同" >&2
  exit 2
fi
declare -A seen_ports=()
for port in 56010 56012 56020 "${GRPC_PORT}" "${WEB_PORT}"; do
  if [[ -n "${seen_ports[${port}]:-}" ]]; then
    echo "[s2-gpu-live] 端口冲突: ${port}" >&2
    exit 2
  fi
  seen_ports["${port}"]=1
done

tcp_listening() {
  local port="$1"
  ss -H -lnt | awk -v suffix=":${port}" \
    '$4 ~ suffix "$" { found=1 } END { exit !found }'
}
udp_listening() {
  local port="$1"
  ss -H -lnu | awk -v suffix=":${port}" \
    '$4 ~ suffix "$" { found=1 } END { exit !found }'
}
wait_for_listener() {
  local kind="$1"
  local port="$2"
  local pid="$3"
  local deadline=$((SECONDS + 15))
  while true; do
    if [[ "${kind}" == "tcp" ]] && tcp_listening "${port}"; then
      return
    fi
    if [[ "${kind}" == "udp" ]] && udp_listening "${port}"; then
      return
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      return 1
    fi
    if (( SECONDS >= deadline )); then
      return 1
    fi
    sleep 0.2
  done
}

if ! ip -4 -o addr show | grep -Fq " ${GPU_HOST}/"; then
  echo "[s2-gpu-live] 本机没有冻结的 GPU 地址 ${GPU_HOST}，拒绝启动" >&2
  exit 1
fi
if tcp_listening 56012 || tcp_listening 56020 \
  || tcp_listening "${GRPC_PORT}" || tcp_listening "${WEB_PORT}" \
  || udp_listening 56010; then
  echo "[s2-gpu-live] 必需端口已被占用；请先退出旧 relay/Rerun 会话" >&2
  ss -lntup >&2 || true
  exit 1
fi
if pgrep -f \
  '[s]2_nav_state_relay_receiver.py|[s]2_camera_tcp_receiver.py|[s]2_shadow_live_rerun.py' \
  >/dev/null; then
  echo "[s2-gpu-live] 检测到旧 S2 接收器或 Rerun，请先在原终端 Ctrl+C" >&2
  exit 1
fi

mkdir -p "${RUN_DIR}"
exec 9>/tmp/s2_gpu_readonly_rerun.lock
if ! flock -n 9; then
  echo "[s2-gpu-live] 已有 GPU 只读链路持有进程锁" >&2
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=44
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DISABLE_DAEMON=1
export CYCLONEDDS_URI="file://${ROOT}/configs/robots/s2_gpu_wifi_cyclonedds.xml"

PIDS=()
NAMES=()
start_logged() {
  local name="$1"
  shift
  setsid "$@" >"${RUN_DIR}/${name}.log" 2>&1 &
  PIDS+=("$!")
  NAMES+=("${name}")
}
stop_group() {
  local pid="$1"
  kill -INT -- "-${pid}" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      wait "${pid}" 2>/dev/null || true
      return
    fi
    sleep 0.1
  done
  kill -TERM -- "-${pid}" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      wait "${pid}" 2>/dev/null || true
      return
    fi
    sleep 0.1
  done
  kill -KILL -- "-${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
}
cleanup() {
  trap - EXIT INT TERM HUP
  for (( index=${#PIDS[@]}-1; index>=0; index-- )); do
    stop_group "${PIDS[index]}"
  done
  rm -f /tmp/s2_gpu_live_current_run
  echo "[s2-gpu-live] 只读链路已停止；审计目录: ${RUN_DIR}"
}
trap cleanup EXIT INT TERM HUP

echo "[s2-gpu-live] 启动 nav 接收器（只发布 /s2_relay 地图、位姿、会话）"
start_logged nav_receiver \
  /usr/bin/python3 "${ROOT}/tools/s2_nav_state_relay_receiver.py" \
    --bind "${GPU_HOST}" \
    --allowed-peer "${LAPTOP_HOST}" \
    --map-port 56012 \
    --pose-port 56010 \
    --expected-map-source-topic /s2_lidar_slam/map \
    --expected-global-odom-source-topic /s2_lidar_slam/odom \
    --timestamp-mode receipt

if ! wait_for_listener tcp 56012 "${PIDS[-1]}" \
  || ! wait_for_listener udp 56010 "${PIDS[-1]}"; then
  echo "[s2-gpu-live] nav_receiver 未建立 TCP 56012/UDP 56010 监听" >&2
  tail -n 80 "${RUN_DIR}/nav_receiver.log" >&2 || true
  exit 1
fi

echo "[s2-gpu-live] 启动相机接收器（严格地图会话绑定）"
start_logged camera_receiver \
  /usr/bin/python3 "${ROOT}/tools/s2_camera_tcp_receiver.py" \
    --config "${ROOT}/configs/robots/s2_real_stage1.yaml" \
    --audit-jsonl "${RUN_DIR}/camera_receiver.jsonl"

if ! wait_for_listener tcp 56020 "${PIDS[-1]}"; then
  echo "[s2-gpu-live] camera_receiver 未建立 TCP 56020 监听" >&2
  tail -n 80 "${RUN_DIR}/camera_receiver.log" >&2 || true
  exit 1
fi

rerun_args=(
  "${ROOT}/tools/s2_shadow_live_rerun.py"
  --config "${ROOT}/configs/robots/s2_real_stage1.yaml"
  --extrinsic "${ROOT}/configs/robots/s2_base_camera_extrinsic.yaml"
  --allow-unvalidated-display-extrinsic
  --viewer browser
  --grpc-port "${GRPC_PORT}"
  --web-port "${WEB_PORT}"
  --audit-jsonl "${RUN_DIR}/rerun_frames.jsonl"
)
if [[ "${SAVE_RRD}" == "true" ]]; then
  rerun_args+=(--save-rrd "${RUN_DIR}/s2_live.rrd")
fi

echo "[s2-gpu-live] 启动 Rerun（订阅显示，不含运动权限）"
start_logged rerun \
  /home/dream/miniforge3/envs/dream/bin/python "${rerun_args[@]}"

if ! wait_for_listener tcp "${GRPC_PORT}" "${PIDS[-1]}" \
  || ! wait_for_listener tcp "${WEB_PORT}" "${PIDS[-1]}"; then
  echo "[s2-gpu-live] Rerun 未建立 gRPC/Web 监听" >&2
  tail -n 80 "${RUN_DIR}/rerun.log" >&2 || true
  exit 1
fi

for index in "${!PIDS[@]}"; do
  if ! kill -0 "${PIDS[index]}" 2>/dev/null; then
    echo "[s2-gpu-live] ${NAMES[index]} 启动失败：" >&2
    tail -n 80 "${RUN_DIR}/${NAMES[index]}.log" >&2 || true
    exit 1
  fi
done

echo "[s2-gpu-live] 五个传输/显示端口已验收；尚未声称收到机器人数据"
printf '%s\n' "${RUN_DIR}" >/tmp/s2_gpu_live_current_run
RERUN_URL="http://127.0.0.1:${WEB_PORT}/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A${GRPC_PORT}%2Fproxy"
echo "[s2-gpu-live] Rerun: ${RERUN_URL}"
echo "[s2-gpu-live] 审计目录: ${RUN_DIR}"
echo "[s2-gpu-live] 当前关系图会诚实显示为空；尚未接入 S2 在线语义适配器"
echo "[s2-gpu-live] Ctrl+C 仅停止接收/显示，不会向 S2 发布任何控制"
if [[ "${S2_RERUN_AUTO_OPEN:-true}" == "true" ]] \
  && command -v xdg-open >/dev/null 2>&1; then
  (
    xdg-open "${RERUN_URL}" >/dev/null 2>&1 || true
  ) &
fi

while true; do
  sleep 2
  for index in "${!PIDS[@]}"; do
    if ! kill -0 "${PIDS[index]}" 2>/dev/null; then
      echo "[s2-gpu-live] ${NAMES[index]} 意外退出：" >&2
      tail -n 80 "${RUN_DIR}/${NAMES[index]}.log" >&2 || true
      exit 1
    fi
  done
done
