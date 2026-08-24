#!/usr/bin/env bash
#
# Collect a read-only snapshot of an S2 laptop/ROS 2 integration environment.
#
# This script intentionally does NOT use sudo, change an interface/address/route,
# restart a service, or ask NetworkManager for saved Wi-Fi credentials.

set -uo pipefail

SCRIPT_NAME="$(basename "$0")"
CONTROLLER_IP="${S2_CONTROLLER_IP:-192.168.127.10}"
PEER_IP="${DREAM_GPU_IP:-}"
REPORT_PATH=""
ROS_SETUP="${S2_ROS_SETUP:-}"

usage() {
  cat <<EOF
Usage:
  ${SCRIPT_NAME} [-o REPORT.txt] [--controller-ip IPv4] [--peer-ip IPv4]
                 [--ros-setup FILE]
  ${SCRIPT_NAME} [REPORT.txt]

Collect a read-only host, network, camera, GPU, and ROS 2 snapshot for DREAM's
S2 real-robot integration. Missing tools, an inactive ROS graph, and timed-out
probes are recorded in the report instead of aborting the script.

Options:
  -o, --output FILE        Report path. The default is
                           ./s2_integration_report_YYYYmmdd_HHMMSS.txt
      --controller-ip IP   S2 controller address used by the reachability probe
                           (default: ${CONTROLLER_IP})
      --peer-ip IP         Remote DREAM/GPU host used by Wi-Fi route and ping
                           probes (default: DREAM_GPU_IP, when set)
      --ros-setup FILE     ROS setup.bash to source before ROS probes. If omitted,
                           the current environment or /opt/ros is inspected.
  -h, --help               Show this help.

Recommended use:
  1. Connect the laptop to the S2 by Ethernet and to the lab LAN by Wi-Fi.
  2. Start the camera driver and the navigation colleague's ROS 2 stack.
  3. Run:
       bash DREAM/tools/${SCRIPT_NAME} -o s2_integration_report.txt

Safety/privacy:
  The script never runs sudo or a network-changing command. It does not print
  saved Wi-Fi passwords, connection secrets, environment dumps, image payloads,
  or camera serial numbers. Review the generated report before sharing it.
EOF
}

while (($# > 0)); do
  case "$1" in
    -o|--output)
      if (($# < 2)); then
        echo "[error] $1 requires a file path" >&2
        exit 2
      fi
      REPORT_PATH="$2"
      shift 2
      ;;
    --controller-ip)
      if (($# < 2)); then
        echo "[error] $1 requires an IPv4 address" >&2
        exit 2
      fi
      CONTROLLER_IP="$2"
      shift 2
      ;;
    --peer-ip)
      if (($# < 2)); then
        echo "[error] $1 requires an IPv4 address" >&2
        exit 2
      fi
      PEER_IP="$2"
      shift 2
      ;;
    --ros-setup)
      if (($# < 2)); then
        echo "[error] $1 requires a setup.bash path" >&2
        exit 2
      fi
      ROS_SETUP="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "[error] unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -n "$REPORT_PATH" ]]; then
        echo "[error] more than one report path was provided" >&2
        exit 2
      fi
      REPORT_PATH="$1"
      shift
      ;;
  esac
done

if [[ -z "$REPORT_PATH" ]]; then
  REPORT_PATH="${PWD}/s2_integration_report_$(date +%Y%m%d_%H%M%S).txt"
fi

REPORT_DIR="$(dirname "$REPORT_PATH")"
if ! mkdir -p "$REPORT_DIR"; then
  echo "[error] cannot create report directory: $REPORT_DIR" >&2
  exit 1
fi
if ! : >"$REPORT_PATH"; then
  echo "[error] cannot write report: $REPORT_PATH" >&2
  exit 1
fi

exec > >(tee -a "$REPORT_PATH") 2>&1

section() {
  printf '\n========================================================================\n'
  printf '%s\n' "$1"
  printf '========================================================================\n'
}

note() {
  printf '[note] %s\n' "$*"
}

has_cmd() {
  command -v "$1" >/dev/null 2>&1
}

run_readonly() {
  local label="$1"
  shift
  printf '\n--- %s ---\n' "$label"
  printf '$'
  printf ' %q' "$@"
  printf '\n'
  if ! has_cmd "$1"; then
    printf '[unavailable] command not found: %s\n' "$1"
    return 0
  fi

  "$@"
  local rc=$?
  if ((rc != 0)); then
    printf '[probe returned rc=%d]\n' "$rc"
  fi
  return 0
}

run_bounded() {
  local duration="$1"
  local label="$2"
  shift 2
  printf '\n--- %s (sample window: %ss) ---\n' "$label" "$duration"
  printf '$'
  printf ' %q' "$@"
  printf '\n'
  if ! has_cmd "$1"; then
    printf '[unavailable] command not found: %s\n' "$1"
    return 0
  fi
  if ! has_cmd timeout; then
    printf '[skipped] timeout is unavailable; refusing to run an unbounded probe\n'
    return 0
  fi

  timeout --signal=INT --kill-after=2s "${duration}s" "$@"
  local rc=$?
  case "$rc" in
    0) ;;
    124|130|137)
      printf '[sample window closed; this is expected for streaming probes]\n'
      ;;
    *)
      printf '[probe returned rc=%d]\n' "$rc"
      ;;
  esac
  return 0
}

source_ros_environment() {
  local setup_file=""

  if [[ -n "$ROS_SETUP" ]]; then
    setup_file="$ROS_SETUP"
  elif has_cmd ros2; then
    note "Using the ROS 2 environment already present in this shell."
    return 0
  elif [[ -n "${ROS_DISTRO:-}" && -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
    setup_file="/opt/ros/${ROS_DISTRO}/setup.bash"
  else
    local candidate
    for candidate in \
      /opt/ros/jazzy/setup.bash \
      /opt/ros/humble/setup.bash \
      /opt/ros/iron/setup.bash \
      /opt/ros/foxy/setup.bash; do
      if [[ -f "$candidate" ]]; then
        setup_file="$candidate"
        break
      fi
    done
  fi

  if [[ -z "$setup_file" ]]; then
    note "No ROS 2 setup.bash or ros2 command was found; ROS probes will be skipped."
    return 0
  fi
  if [[ ! -r "$setup_file" ]]; then
    note "Requested ROS setup is not readable: $setup_file"
    return 0
  fi

  # ROS setup files may reference unset variables.
  set +u
  # shellcheck disable=SC1090
  source "$setup_file"
  local rc=$?
  set -u
  if ((rc == 0)); then
    note "Sourced ROS 2 environment: $setup_file"
  else
    note "Failed to source ROS 2 environment (rc=$rc): $setup_file"
  fi
  return 0
}

print_selected_ros_environment() {
  local name value
  for name in \
    ROS_DISTRO ROS_VERSION ROS_DOMAIN_ID ROS_LOCALHOST_ONLY \
    RMW_IMPLEMENTATION ROS_AUTOMATIC_DISCOVERY_RANGE; do
    value="${!name:-<unset>}"
    printf '%s=%s\n' "$name" "$value"
  done

  if [[ -z "${CYCLONEDDS_URI:-}" ]]; then
    printf 'CYCLONEDDS_URI=<unset>\n'
  elif [[ "$CYCLONEDDS_URI" == file://* ]]; then
    printf 'CYCLONEDDS_URI=%s\n' "$CYCLONEDDS_URI"
  else
    printf 'CYCLONEDDS_URI=<set; inline value omitted>\n'
  fi
}

list_interface_state() {
  local netdev devname
  for netdev in /sys/class/net/*; do
    [[ -e "$netdev" ]] || continue
    devname="$(basename "$netdev")"
    printf '%-16s operstate=%-10s carrier=%-3s speed_mbps=%s\n' \
      "$devname" \
      "$(cat "$netdev/operstate" 2>/dev/null || printf '?')" \
      "$(cat "$netdev/carrier" 2>/dev/null || printf '?')" \
      "$(cat "$netdev/speed" 2>/dev/null || printf '?')"
  done
}

camera_device_properties() {
  local video_device
  if ! compgen -G '/dev/video*' >/dev/null; then
    note "No /dev/video* device is currently present."
    return 0
  fi

  ls -l /dev/video* 2>/dev/null || true
  if ! has_cmd udevadm; then
    note "udevadm is unavailable; USB/V4L2 model properties were not expanded."
    return 0
  fi

  for video_device in /dev/video*; do
    printf '\n[%s]\n' "$video_device"
    # Deliberately exclude ID_SERIAL and ID_SERIAL_SHORT.
    udevadm info --query=property --name="$video_device" 2>/dev/null \
      | grep -E '^(DEVNAME|ID_BUS|ID_VENDOR=|ID_VENDOR_ID=|ID_MODEL=|ID_MODEL_ID=|ID_V4L_CAPABILITIES=|ID_PATH=)' \
      || note "No non-serial udev camera properties available."
  done
}

ros_topic_exists() {
  local topic="$1"
  grep -Fq "${topic} [" <<<"$ROS_TOPIC_TYPES"
}

probe_ros_topic_info() {
  local topic="$1"
  if ros_topic_exists "$topic"; then
    run_bounded 6 "ROS topic details: $topic" ros2 topic info -v "$topic"
  else
    printf '\n--- ROS topic details: %s ---\n' "$topic"
    printf '[not advertised]\n'
  fi
}

probe_ros_topic_rate() {
  local topic="$1"
  if ros_topic_exists "$topic"; then
    run_bounded 4 "ROS topic frequency: $topic" ros2 topic hz "$topic" --window 10
  fi
}

section "S2 DREAM REAL-ROBOT INTEGRATION SNAPSHOT"
printf 'generated_at=%s\n' "$(date --iso-8601=seconds 2>/dev/null || date)"
printf 'report_path=%s\n' "$REPORT_PATH"
printf 'controller_probe_ip=%s\n' "$CONTROLLER_IP"
printf 'remote_peer_probe_ip=%s\n' "${PEER_IP:-<not provided>}"
note "This is a read-only snapshot. No network or ROS state was modified."
note "Wi-Fi passwords, saved secrets, full environment variables, image payloads, and camera serials are omitted."

section "1. HOST AND COMPUTE"
run_readonly "Kernel and architecture" uname -a
run_readonly "Operating system release" sh -c 'test -r /etc/os-release && cat /etc/os-release'
run_readonly "Hostname" hostname
run_readonly "Current login and groups" id
if has_cmd systemctl; then
  run_readonly "OpenSSH server service state" systemctl is-active ssh
fi
if has_cmd ss; then
  run_readonly "SSH TCP listener" sh -c \
    "ss -lnt 2>/dev/null | grep -E '(^State|:22[[:space:]])' || true"
fi
if has_cmd lscpu; then
  run_readonly "CPU summary" sh -c \
    "LC_ALL=C lscpu | grep -E '^(Architecture|CPU\\(s\\)|Model name|Thread|Core|Socket|Virtualization):'"
fi
run_readonly "Memory summary" free -h
if has_cmd nvidia-smi; then
  run_bounded 8 "NVIDIA GPU summary (serial/UUID omitted)" \
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
elif has_cmd lspci; then
  run_readonly "Display/GPU PCI devices" sh -c "lspci | grep -Ei 'VGA|3D controller|Display controller'"
else
  note "Neither nvidia-smi nor lspci is available."
fi

section "2. NETWORK TOPOLOGY (READ ONLY)"
run_readonly "Network links" ip -br link
run_readonly "IPv4 addresses" ip -br -4 address
run_readonly "IPv4 routes" ip -4 route
printf '\n--- Interface carrier/state/speed ---\n'
list_interface_state
if has_cmd nmcli; then
  run_readonly "NetworkManager device state (no secrets requested)" \
    nmcli --terse --fields DEVICE,TYPE,STATE,CONNECTION device status
fi
if has_cmd iw; then
  run_readonly "Wireless interface state (no saved credentials requested)" iw dev
fi
run_bounded 4 "S2 controller ICMP reachability" ping -c 2 -W 1 "$CONTROLLER_IP"
if has_cmd ip; then
  run_readonly "Route selected for S2 controller" ip route get "$CONTROLLER_IP"
  run_readonly "Known neighbor entry for S2 controller" ip neigh show "$CONTROLLER_IP"
fi
if [[ -n "$PEER_IP" ]]; then
  run_bounded 6 "Remote DREAM/GPU host ICMP reachability" \
    ping -c 4 -W 1 "$PEER_IP"
  if has_cmd ip; then
    run_readonly "Route selected for remote DREAM/GPU host" \
      ip route get "$PEER_IP"
  fi
else
  note "No --peer-ip/DREAM_GPU_IP was provided; the laptop-to-GPU Wi-Fi path was not probed."
fi

section "3. USB AND VIDEO DEVICES"
run_readonly "USB devices" lsusb
if has_cmd lsusb; then
  run_readonly "USB topology" lsusb -t
fi
if has_cmd v4l2-ctl; then
  run_readonly "V4L2 device inventory" v4l2-ctl --list-devices
else
  note "v4l2-ctl is not installed; lsusb and udev properties are still collected."
fi
printf '\n--- Video-device permissions and non-serial model properties ---\n'
camera_device_properties

section "4. ROS 2 ENVIRONMENT"
source_ros_environment
print_selected_ros_environment

if ! has_cmd ros2; then
  note "ros2 is unavailable. Sections 5-8 cannot be queried on this host."
else
  section "5. ROS 2 GRAPH"
  run_bounded 15 "ROS 2 doctor" ros2 doctor --report
  run_bounded 8 "ROS 2 nodes" ros2 node list
  run_bounded 8 "ROS 2 topics and types" ros2 topic list -t
  run_bounded 8 "ROS 2 actions and types" ros2 action list -t
  run_bounded 8 "ROS 2 services and types" ros2 service list -t

  ROS_TOPIC_TYPES="$(timeout 8s ros2 topic list -t 2>/dev/null || true)"

  section "6. KNOWN S2 LIDAR, ODOMETRY, MAP, AND TF CONTRACTS"
  for topic in \
    /driver/lidar/lidar_front/point_cloud/Data \
    /driver/lidar/lidar_back/point_cloud/Data \
    /driver/lidar/point_cloud/Data \
    /driver/imu/Data \
    /controller/odom \
    /cloudRegistered \
    /odomAftUpdate \
    /s2_lidar_slam/map \
    /s2_lidar_slam/point_cloud \
    /s2_lidar_slam/odom \
    /map \
    /tf \
    /tf_static; do
    probe_ros_topic_info "$topic"
  done

  for topic in \
    /driver/lidar/point_cloud/Data \
    /driver/imu/Data \
    /controller/odom \
    /s2_lidar_slam/map \
    /s2_lidar_slam/point_cloud \
    /s2_lidar_slam/odom; do
    probe_ros_topic_rate "$topic"
  done

  if ros_topic_exists /tf_static; then
    run_bounded 6 "One /tf_static sample (frame names and static transforms)" \
      ros2 topic echo /tf_static --once
  fi
  if ros_topic_exists /tf; then
    run_bounded 6 "One /tf sample (frame names and live transforms)" \
      ros2 topic echo /tf --once
  fi
  if has_cmd ros2; then
    run_bounded 5 "Likely transform: odom -> base_link" \
      ros2 run tf2_ros tf2_echo odom base_link
    run_bounded 5 "Likely transform: map -> base_link" \
      ros2 run tf2_ros tf2_echo map base_link
  fi

  section "7. DISCOVERED RGB-D CAMERA TOPICS"
  CAMERA_TOPIC_TYPES="$(
    grep -E 'sensor_msgs/msg/(Image|CompressedImage|CameraInfo)' <<<"$ROS_TOPIC_TYPES" \
      || true
  )"
  if [[ -z "$CAMERA_TOPIC_TYPES" ]]; then
    note "No sensor_msgs Image/CompressedImage/CameraInfo topic is advertised."
    note "Start the RGB-D driver and rerun this collector."
  else
    printf '%s\n' "$CAMERA_TOPIC_TYPES"
    while IFS= read -r camera_line; do
      [[ -n "$camera_line" ]] || continue
      camera_topic="${camera_line%% *}"
      run_bounded 6 "Camera topic details: $camera_topic" \
        ros2 topic info -v "$camera_topic"
      if grep -Fq 'sensor_msgs/msg/CameraInfo' <<<"$camera_line"; then
        run_bounded 6 "One CameraInfo sample: $camera_topic" \
          ros2 topic echo "$camera_topic" --once
      fi
    done <<<"$CAMERA_TOPIC_TYPES"
    note "Image/depth payloads are intentionally not echoed into the report."
  fi

  section "8. NAVIGATION INTERFACES"
  NAV_ACTIONS="$(timeout 8s ros2 action list -t 2>/dev/null || true)"
  if [[ -z "$NAV_ACTIONS" ]]; then
    note "No ROS 2 action is currently advertised."
  else
    printf '%s\n' "$NAV_ACTIONS"
    while IFS= read -r action_line; do
      [[ -n "$action_line" ]] || continue
      action_name="${action_line%% *}"
      if grep -Eq '(navigate|follow|compute|spin|backup|wait)' <<<"$action_line"; then
        run_bounded 6 "Navigation action details: $action_name" \
          ros2 action info "$action_name"
      fi
    done <<<"$NAV_ACTIONS"
  fi
fi

section "9. ITEMS TO RETURN WITH THIS REPORT"
cat <<'EOF'
Please also provide the following facts if they are not visible above:
  1. Laptop Wi-Fi IPv4 address and the remote GPU workstation IPv4 address.
  2. Whether ping and SSH work in both directions between those two machines.
  3. Exact RGB, aligned-depth, CameraInfo, odometry, map, and point-cloud topics.
  4. RGB/depth encodings and depth unit (e.g. 16UC1 millimetres or 32FC1 metres).
  5. Camera optical frame, base frame, global frame, and a calibrated base-to-camera transform.
  6. The navigation colleague's NavigateToPose action or other goal interface,
     plus goal/result/cancel conventions and map/odom/base frame names.
  7. Whether the laptop or the remote workstation should run the GPU perception stack.

Do not send saved Wi-Fi passwords, private SSH keys, API keys, or ROS bag files
containing unrelated personal data.
EOF

section "COLLECTION COMPLETE"
printf 'report=%s\n' "$REPORT_PATH"
note "Review the report before sharing it."
