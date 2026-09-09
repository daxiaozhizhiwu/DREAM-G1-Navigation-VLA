#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEANUP_SCRIPT="$SCRIPT_DIR/cleanup_navigation_runtime.sh"
DYNAMIC_MAPPING_MODULE="$SCRIPT_DIR/../g1pilot/navigation/dynamic_occupancy.py"
NX_HOST="${NX_HOST:-}"
NX_USER="${NX_USER:-dev}"
NX_PERCEPTION_MODE="${NX_PERCEPTION_MODE:-navigation}"
NX_PERCEPTION_PRESERVE_CONTROL="${NX_PERCEPTION_PRESERVE_CONTROL:-}"
NX_PERCEPTION_SENSOR_ONLY="${NX_PERCEPTION_SENSOR_ONLY:-}"

if [[ -z "$NX_HOST" ]]; then
  echo "NX_HOST is required; refusing to use a stale robot address." >&2
  echo "Example: NX_HOST=192.168.5.240 $0" >&2
  exit 2
fi

if [[ "$NX_PERCEPTION_MODE" != "navigation" && "$NX_PERCEPTION_MODE" != "mapping" ]]; then
  echo "NX_PERCEPTION_MODE must be navigation or mapping." >&2
  exit 2
fi
if [[ ! -f "$CLEANUP_SCRIPT" ]]; then
  echo "Navigation cold-start cleanup is missing: $CLEANUP_SCRIPT" >&2
  exit 2
fi
if [[ ! -r "$DYNAMIC_MAPPING_MODULE" ]]; then
  echo "Dynamic mapping algorithm is missing: $DYNAMIC_MAPPING_MODULE" >&2
  exit 2
fi
# The remote perception process executes exactly the same dependency-free
# algorithm covered by workstation tests. Base64 avoids a second SCP/password
# prompt and keeps NX deployment atomic with this launcher version.
DYNAMIC_MAPPING_MODULE_B64="$(base64 -w0 "$DYNAMIC_MAPPING_MODULE")"

if [[ "$NX_PERCEPTION_MODE" == "mapping" ]]; then
  MAPPING_CONFLICT_PATTERN='navigation_sonic.launch.py|/g1pilot/lib/g1pilot/(g1_sensor_bridge|dijkstra_planner|nav2point|operator_console)'
  if [[ "$NX_PERCEPTION_PRESERVE_CONTROL" != "NAVIGATION_POSE_STABLE" ]]; then
    MAPPING_CONFLICT_PATTERN="${MAPPING_CONFLICT_PATTERN}|sonic_token_navigation_controller.py|run_token_navigation_adapter.sh"
  fi
  if [[ "$NX_PERCEPTION_SENSOR_ONLY" == "NO_ACTUATION" ]]; then
    if [[ -n "$NX_PERCEPTION_PRESERVE_CONTROL" ]]; then
      echo "[sensor-only mapping] Preserve-control and sensor-only modes are mutually exclusive." >&2
      exit 2
    fi
    if pgrep -af '[t]oken_clip_remote.py.*--real|[p]ico_manager.py|[r]un_vla_inference.py' >/dev/null; then
      echo "[sensor-only mapping] ERROR: a workstation actuator publisher is running." >&2
      echo "Stop it normally before requesting a no-actuation sensor test." >&2
      exit 3
    fi
    if ss -ltnp | awk '$4 ~ /:5556$/ {found=1} END {exit !found}'; then
      echo "[sensor-only mapping] ERROR: real action port 5556 is listening." >&2
      echo "No process was stopped automatically." >&2
      exit 3
    fi
    echo "[sensor-only mapping] no workstation actuator publisher or port 5556 listener."
    echo "[sensor-only mapping] NX SONIC must also be absent; the remote gate will verify it."
  elif [[ -n "$NX_PERCEPTION_SENSOR_ONLY" ]]; then
    echo "NX_PERCEPTION_SENSOR_ONLY must be empty or NO_ACTUATION." >&2
    exit 2
  elif [[ "$NX_PERCEPTION_PRESERVE_CONTROL" != "SONIC_POSE_STABLE" &&
          "$NX_PERCEPTION_PRESERVE_CONTROL" != "NAVIGATION_POSE_STABLE" ]]; then
    echo "[mapping preserve-control] Refusing to start without a stable-POSE acknowledgement." >&2
    echo "Start the real Token remote, complete both Enter stages, then set:" >&2
    echo "  NX_PERCEPTION_PRESERVE_CONTROL=SONIC_POSE_STABLE" >&2
    exit 2
  fi
  if [[ "$NX_PERCEPTION_SENSOR_ONLY" != "NO_ACTUATION" ]]; then
    if [[ "$NX_PERCEPTION_PRESERVE_CONTROL" == "NAVIGATION_POSE_STABLE" ]]; then
      if ! pgrep -af '[s]onic_token_navigation_controller.py.*--real' >/dev/null; then
        echo "[navigation preserve-control] Token navigation adapter is not running." >&2
        exit 3
      fi
    elif ! pgrep -af '[t]oken_clip_remote.py.*--real' >/dev/null; then
      echo "[mapping preserve-control] Real Token publisher is not running." >&2
      echo "Start section 5 and reach stable POSE before mapping." >&2
      exit 3
    fi
    if ! ss -ltnp | awk '$4 ~ /:5556$/ {found=1} END {exit !found}'; then
      echo "[mapping preserve-control] Expected real Token port 5556 is not listening." >&2
      exit 3
    fi
  fi
  if pgrep -af "$MAPPING_CONFLICT_PATTERN" >/tmp/g1_mapping_conflicts_${UID}.txt; then
    echo "[mapping preserve-control] Conflicting navigation processes exist:" >&2
    sed 's/^/  /' /tmp/g1_mapping_conflicts_${UID}.txt >&2
    rm -f /tmp/g1_mapping_conflicts_${UID}.txt
    echo "Stop the old navigation session before starting mapping." >&2
    exit 4
  fi
  rm -f /tmp/g1_mapping_conflicts_${UID}.txt
  if [[ "$NX_PERCEPTION_SENSOR_ONLY" == "NO_ACTUATION" ]]; then
    echo "[sensor-only mapping] workstation no-actuation gate passed."
  else
    echo "[mapping preserve-control] stable Token/POSE control acknowledged (${NX_PERCEPTION_PRESERVE_CONTROL})."
    echo "[mapping preserve-control] preserving port 5556, Token remote, NX log viewer, and SONIC."
  fi
else
  if [[ -n "$NX_PERCEPTION_SENSOR_ONLY" ]]; then
    echo "NX_PERCEPTION_SENSOR_ONLY is valid only in mapping mode." >&2
    exit 2
  fi
  if [[ -z "$NX_PERCEPTION_PRESERVE_CONTROL" ]]; then
    echo "[navigation cold-start] Terminal 1 stops stale workstation navigation processes."
    echo "[navigation cold-start] Never run this command while robot motion should continue."
    bash "$CLEANUP_SCRIPT" --execute
  elif [[ "$NX_PERCEPTION_PRESERVE_CONTROL" == "NAVIGATION_POSE_STABLE" ]]; then
    if ! pgrep -af '[s]onic_token_navigation_controller.py.*--real' >/dev/null; then
      echo "[navigation preserve-control] Token navigation adapter is not running." >&2
      exit 3
    fi
    if ! ss -ltnp | awk '$4 ~ /:5556$/ {found=1} END {exit !found}'; then
      echo "[navigation preserve-control] Expected real Token port 5556 is not listening." >&2
      exit 3
    fi
    echo "[navigation preserve-control] stable Token/POSE control acknowledged."
    echo "[navigation preserve-control] preserving port 5556, Token remote, NX log viewer, and SONIC."
  else
    echo "Navigation preserve-control requires NX_PERCEPTION_PRESERVE_CONTROL=NAVIGATION_POSE_STABLE." >&2
    exit 2
  fi
fi

echo "Connecting to ${NX_USER}@${NX_HOST}."
echo "Perception mode: ${NX_PERCEPTION_MODE}."
echo "Keep this terminal open. Ctrl+C stops the NX perception stack."

ssh -tt "${NX_USER}@${NX_HOST}" \
  'export NX_PERCEPTION_MODE='"${NX_PERCEPTION_MODE}"'; export NX_PERCEPTION_PRESERVE_CONTROL='"${NX_PERCEPTION_PRESERVE_CONTROL}"'; export NX_PERCEPTION_SENSOR_ONLY='"${NX_PERCEPTION_SENSOR_ONLY}"'; export G1_DYNAMIC_MAPPING_MODULE_B64='"${DYNAMIC_MAPPING_MODULE_B64}"'
set -Eeo pipefail

SUDO_KEEPALIVE_PID=""
MAPPING_STARTED=0
PASSWORDLESS_MAPPING_SUDO=0

# Navigation and mapping share the same lidar containers and relay topic names.
# Hold one NX-local lock for the complete SSH session so a second terminal can
# neither restart those containers nor publish a competing perception stream.
if ! command -v flock >/dev/null 2>&1; then
  echo "[NX perception] ERROR: required singleton guard is missing: flock" >&2
  exit 2
fi
PERCEPTION_LOCK_FILE=/tmp/g1_nx_perception.lock
touch "$PERCEPTION_LOCK_FILE"
exec 8<>"$PERCEPTION_LOCK_FILE"
if ! flock -n 8; then
  echo "[NX perception] ERROR: another navigation/mapping perception session is active." >&2
  echo "[NX perception] Stop its terminal cleanly before changing perception mode." >&2
  exit 4
fi
echo "[NX perception] exclusive NX perception lock acquired (${NX_PERCEPTION_MODE})."

cleanup() {
  trap - EXIT INT TERM HUP
  echo
  echo "[NX perception] stopping..."
  if [[ -n "${SUDO_KEEPALIVE_PID:-}" ]]; then
    kill "${SUDO_KEEPALIVE_PID}" 2>/dev/null || true
    wait "${SUDO_KEEPALIVE_PID}" 2>/dev/null || true
  fi
  if [[ -n "${BODY_RELAY_PID:-}" ]]; then
    kill -INT "${BODY_RELAY_PID}" 2>/dev/null || true
    wait "${BODY_RELAY_PID}" 2>/dev/null || true
  fi
  if [[ -n "${THROTTLE_PID:-}" ]]; then
    kill -INT "${THROTTLE_PID}" 2>/dev/null || true
    wait "${THROTTLE_PID}" 2>/dev/null || true
  fi
  if [[ -n "${ODOM_RELAY_PID:-}" ]]; then
    kill -INT "${ODOM_RELAY_PID}" 2>/dev/null || true
    wait "${ODOM_RELAY_PID}" 2>/dev/null || true
  fi
  if [[ "${MAPPING_STARTED:-0}" == "1" ]] &&
     ! sudo -n bash /home/dev/g1_lidar_mapping_docker.sh stop; then
    echo "[NX perception] sudo ticket expired; manual authentication is required to stop." >&2
    sudo bash /home/dev/g1_lidar_mapping_docker.sh stop || true
  fi
}
trap cleanup EXIT INT TERM HUP

refuse_existing_sonic_controller() {
  local process_path pid executable
  local -a sonic_pids=()
  for process_path in /proc/[0-9]*; do
    [[ -r "$process_path/exe" ]] || continue
    executable="$(readlink -f "$process_path/exe" 2>/dev/null || true)"
    [[ "${executable##*/}" == "g1_deploy_onnx_ref" ]] || continue
    pid="${process_path##*/}"
    [[ "$pid" == "$$" ]] || sonic_pids+=("$pid")
  done
  if (( ${#sonic_pids[@]} == 0 )); then
    if [[ "$NX_PERCEPTION_MODE" == "mapping" &&
          "$NX_PERCEPTION_SENSOR_ONLY" == "NO_ACTUATION" ]]; then
      echo "[NX sensor-only mapping] verified: no SONIC controller is active."
      echo "[NX sensor-only mapping] only LiDAR/IMU perception will be started."
      return 0
    fi
    if [[ "$NX_PERCEPTION_PRESERVE_CONTROL" == "SONIC_POSE_STABLE" ||
          "$NX_PERCEPTION_PRESERVE_CONTROL" == "NAVIGATION_POSE_STABLE" ]]; then
      echo "[NX perception] ERROR: stable SONIC/POSE controller was acknowledged but none is active." >&2
      return 1
    fi
    echo "[NX cold-start] no active SONIC controller found; perception may start."
    return 0
  fi
  if [[ "$NX_PERCEPTION_MODE" == "mapping" &&
        "$NX_PERCEPTION_SENSOR_ONLY" == "NO_ACTUATION" ]]; then
    echo "[NX sensor-only mapping] ERROR: SONIC controller is active: ${sonic_pids[*]}" >&2
    echo "[NX sensor-only mapping] refusing without stopping or signaling it." >&2
    return 1
  fi
  if [[ "$NX_PERCEPTION_PRESERVE_CONTROL" == "SONIC_POSE_STABLE" ||
        "$NX_PERCEPTION_PRESERVE_CONTROL" == "NAVIGATION_POSE_STABLE" ]]; then
    echo "[NX perception] preserving active SONIC controller: ${sonic_pids[*]}"
    echo "[NX perception] perception startup will not signal or restart robot control."
    return 0
  fi
  echo "[NX cold-start] ERROR: SONIC controller is already active: ${sonic_pids[*]}" >&2
  echo "[NX cold-start] It will NOT be stopped by a perception command." >&2
  echo "[NX cold-start] Keep it standing, end the old session explicitly, then restart terminal 1." >&2
  return 1
}

refuse_existing_sonic_controller

echo "[NX perception] starting lidar mapping stack..."
if sudo -n /usr/bin/bash /home/dev/g1_lidar_mapping_docker.sh start; then
  PASSWORDLESS_MAPPING_SUDO=1
else
  sudo /usr/bin/bash /home/dev/g1_lidar_mapping_docker.sh start
fi
MAPPING_STARTED=1

# A 30-minute shadow run is longer than the default sudo timestamp lifetime.
# Refresh only the ticket that was authenticated by the initial, foreground
# start command.  This keeps shutdown unattended without storing a password or
# granting broader passwordless sudo.  Loss of the ticket terminates the
# perception session so it cannot be left running without a managed stop path.
if [[ "$PASSWORDLESS_MAPPING_SUDO" != 1 ]]; then
  NX_SESSION_PID="$BASHPID"
  (
    while sleep "${NX_SUDO_KEEPALIVE_SEC:-60}"; do
      if ! sudo -n -v; then
        echo "[NX perception] ERROR: sudo ticket refresh failed; stopping session." >&2
        kill -TERM "$NX_SESSION_PID" 2>/dev/null || true
        exit 1
      fi
    done
  ) &
  SUDO_KEEPALIVE_PID=$!
fi

set +u
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-50}"
# The G1 login environment pins CycloneDDS to the internal robot network
# (eth10).  Use Fast DDS for the Wi-Fi relay, matching the workstation
# navigation nodes while remaining interoperable with the lidar containers.
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
unset CYCLONEDDS_URI

# The NX has two relevant networks: robot-internal LiDAR traffic arrives on
# eth10, while the navigation workstation is reached through wlan0.  Fast DDS
# otherwise may select only eth10, leaving healthy relay topics invisible to
# the workstation even though they pass local checks.  Load the explicit
# dual-NIC UDP profile installed by the integration package.
G1_FASTDDS_PROFILE="${G1_FASTDDS_PROFILE:-/home/dev/g1_dual_nic_fastrtps.xml}"
if [[ ! -r "$G1_FASTDDS_PROFILE" ]]; then
  echo "[NX perception] missing Fast DDS dual-NIC profile: $G1_FASTDDS_PROFILE" >&2
  exit 2
fi
export FASTRTPS_DEFAULT_PROFILES_FILE="$G1_FASTDDS_PROFILE"

# Keep safety-critical odometry in a separate process. Building and
# serializing the accumulated 3-D RViz preview can hold the Python GIL for more
# than the navigation freshness threshold; it must never starve odometry.
python3 -u - <<'PY' &
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


class OdomRelay(Node):
    def __init__(self):
        super().__init__("g1_navigation_odom_relay")
        import time
        self.source_stamps = {"odom": None, "cloud": None}
        self.last_report = 0.0
        qos = QoSProfile(depth=1)
        qos.reliability = ReliabilityPolicy.BEST_EFFORT
        qos.durability = DurabilityPolicy.VOLATILE
        self.publisher = self.create_publisher(Odometry, "/localization/odom_nav", qos)
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String
        self.status_publisher = self.create_publisher(
            String, "/g1pilot/perception_source_status_raw", qos)
        self.reply_publisher = self.create_publisher(String, "/g1pilot/perception_timing_reply", qos)
        self.probe_subscription = self.create_subscription(
            String, "/g1pilot/perception_timing_probe", self.on_probe, qos)
        self.subscription = self.create_subscription(
            Odometry, "/localization/odom", self.on_odom, qos)
        self.cloud_subscription = self.create_subscription(
            PointCloud2, "/cloud_registered", self.on_cloud, qos)
        self.create_timer(0.05, self.report_source_age)
        self.get_logger().info("Source-time guarded odometry relay: max age 0.50s, newest sample only")

    def source_age(self, message):
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        return self.get_clock().now().nanoseconds * 1e-9 - stamp

    def on_odom(self, message):
        self.source_stamps["odom"] = message.header.stamp
        if -0.10 <= self.source_age(message) <= 0.50:
            self.publisher.publish(message)

    def on_cloud(self, message):
        self.source_stamps["cloud"] = message.header.stamp

    def source_snapshot(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        ages = {name + "_source_age_sec": None if stamp is None else
                now - (stamp.sec + stamp.nanosec * 1e-9)
                for name, stamp in self.source_stamps.items()}
        ok = all(age is not None and -0.10 <= age <= 0.50 for age in ages.values())
        return dict(ages, ok=ok, source_wall_time=now, maximum_age_sec=0.50)

    def on_probe(self, message):
        import json
        from std_msgs.msg import String
        try:
            request = json.loads(message.data)
            nonce = request.get("nonce")
            if (request.get("contract") != "g1/source-timing/v2"
                    or not isinstance(nonce, str) or len(nonce) != 24):
                return
        except (ValueError, TypeError, AttributeError):
            return
        payload = self.source_snapshot()
        payload.update(contract="g1/source-timing/v2", nonce=nonce)
        self.reply_publisher.publish(String(data=json.dumps(payload)))

    def report_source_age(self):
        import json, time
        from std_msgs.msg import String
        payload = self.source_snapshot()
        self.status_publisher.publish(String(data=json.dumps(payload)))
        if time.monotonic() - self.last_report >= 5.0:
            self.get_logger().info("SOURCE_TIMING " + json.dumps(payload))
            self.last_report = time.monotonic()


rclpy.init()
node = OdomRelay()
try:
    rclpy.spin(node)
except (KeyboardInterrupt, ExternalShutdownException):
    pass
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
PY
ODOM_RELAY_PID=$!

# Keep the safety-critical body cloud in its own process.  The accumulated
# world map performs Python voxel bookkeeping and bounded preview generation;
# sharing one executor let that work starve /cloud_registered_body for tens of
# seconds even though Faster-LIO itself remained healthy.
python3 -u - <<'PY' &
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import PointCloud2, PointField


class BodyCloudRelay(Node):
    def __init__(self):
        super().__init__("g1_navigation_body_cloud_relay")
        self._last_publish = 0.0
        # Faster-LIO is nominally 10 Hz, but its frames can bunch slightly.
        # Use a 40-ms de-bounce only for pathological bursts; 75/100 ms gates
        # still skipped valid frames and produced a measured 0.523-s gap.
        self._period = 0.040
        self._stride = 4
        self._invalid_near_range = 0.10
        # Transport enough native MID-360 height range for fixed-map
        # localization to reconstruct the same floor-aligned 0.10--1.60 m
        # obstacle union used by DynamicOccupancyMap.  The workstation sensor
        # bridge still keeps the established -0.45--0.80 m safety LaserScan
        # filter; only the compact corrected-cloud branch sees this broader
        # transport ROI.
        self._scan_min_height = -0.80
        self._scan_max_height = 1.60
        self._scan_min_range = 0.20
        self._scan_max_range = 8.0
        self._published_once = False
        self._last_world_publish = 0.0
        self._world_published_once = False

        source_qos = QoSProfile(depth=1)
        # BEST_EFFORT accepts either the common sensor-data publisher or a
        # reliable publisher.  The Wi-Fi sensor stream is also best effort:
        # navigation consumes only the newest scan, and reliable retransmits
        # caused multi-second stalls on this link.
        source_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        source_qos.durability = DurabilityPolicy.VOLATILE
        output_qos = QoSProfile(depth=1)
        output_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        output_qos.durability = DurabilityPolicy.VOLATILE
        self._publisher = self.create_publisher(
            PointCloud2, "/cloud_registered_body_nav", output_qos
        )
        self._world_publisher = self.create_publisher(
            PointCloud2, "/cloud_registered_world_nav", output_qos
        )
        self._subscription = self.create_subscription(
            PointCloud2,
            "/cloud_registered_body",
            self._on_cloud,
            source_qos,
        )
        self._world_subscription = self.create_subscription(
            PointCloud2,
            "/cloud_registered",
            self._on_world_cloud,
            source_qos,
        )
        self.get_logger().info(
            "Independent body cloud relay: /cloud_registered_body -> "
            "/cloud_registered_body_nav at <=25 Hz, stride=4, compact XYZ, "
            "scan ROI only, best-effort"
        )
        self.get_logger().info(
            "Independent world cloud relay: /cloud_registered -> "
            "/cloud_registered_world_nav, compact XYZ, best-effort"
        )

    @staticmethod
    def _field_offset(message, name):
        for field in message.fields:
            if field.name == name and field.datatype == PointField.FLOAT32:
                return int(field.offset)
        return None

    def _on_cloud(self, source):
        source_age = (self.get_clock().now().nanoseconds * 1e-9
                      - source.header.stamp.sec - source.header.stamp.nanosec * 1e-9)
        if not -0.10 <= source_age <= 0.50:
            return
        now = time.monotonic()
        if now - self._last_publish < self._period:
            return
        self._last_publish = now

        total_points = int(source.width) * int(source.height)
        point_step = int(source.point_step)
        if total_points <= 0 or point_step <= 0:
            return
        offsets = [self._field_offset(source, name) for name in ("x", "y", "z")]
        if any(offset is None for offset in offsets):
            return
        endian = ">f4" if source.is_bigendian else "<f4"
        coordinates = np.column_stack([
            np.ndarray(
                shape=(total_points,), dtype=endian, buffer=source.data,
                offset=offset, strides=(point_step,)
            )
            for offset in offsets
        ])
        valid = np.isfinite(coordinates).all(axis=1)
        valid &= np.einsum("ij,ij->i", coordinates, coordinates) >= (
            self._invalid_near_range * self._invalid_near_range
        )
        selected_indices = np.flatnonzero(valid)[::self._stride]

        # Navigation consumes only XYZ.  Preserving every Livox/Faster-LIO
        # source field made each best-effort DDS sample tens of kilobytes
        # larger and produced occasional multi-fragment losses.  Compacting
        # to native-endian float32 XYZ preserves the exact geometry and point
        # count while substantially reducing both local and Wi-Fi payload.
        selected = coordinates[selected_indices]
        stride_selected_count = int(selected.shape[0])
        if stride_selected_count:
            # Use the same float32 hypot operation and inclusive limits as
            # g1_sensor_bridge, including behavior at the 0.20/8.0-m edges.
            planar_range = np.hypot(selected[:, 0], selected[:, 1])
            scan_roi = (
                (selected[:, 2] >= self._scan_min_height)
                & (selected[:, 2] <= self._scan_max_height)
                & (planar_range >= self._scan_min_range)
                & (planar_range <= self._scan_max_range)
            )
            selected = selected[scan_roi]
        selected = np.ascontiguousarray(selected, dtype=np.float32)

        output = PointCloud2()
        output.header = source.header
        output.height = 1
        output.width = int(selected.shape[0])
        output.fields = [
            PointField(
                name="x", offset=0,
                datatype=PointField.FLOAT32, count=1
            ),
            PointField(
                name="y", offset=4,
                datatype=PointField.FLOAT32, count=1
            ),
            PointField(
                name="z", offset=8,
                datatype=PointField.FLOAT32, count=1
            ),
        ]
        output.is_bigendian = False
        output.point_step = 12
        output.row_step = output.width * output.point_step
        output.data = selected.tobytes()
        output.is_dense = True
        self._publisher.publish(output)
        if not self._published_once:
            self._published_once = True
            self.get_logger().info(
                f"First independent body cloud: {total_points} -> "
                f"{stride_selected_count} stride-selected -> "
                f"{output.width} scan-ROI compact XYZ points"
            )

    def _on_world_cloud(self, source):
        source_age = (self.get_clock().now().nanoseconds * 1e-9
                      - source.header.stamp.sec - source.header.stamp.nanosec * 1e-9)
        if not -0.10 <= source_age <= 0.50:
            return
        now = time.monotonic()
        if now - self._last_world_publish < self._period:
            return
        self._last_world_publish = now

        total_points = int(source.width) * int(source.height)
        point_step = int(source.point_step)
        if total_points <= 0 or point_step <= 0:
            return
        offsets = [self._field_offset(source, name) for name in ("x", "y", "z")]
        if any(offset is None for offset in offsets):
            return
        endian = ">f4" if source.is_bigendian else "<f4"
        coordinates = np.column_stack([
            np.ndarray(
                shape=(total_points,), dtype=endian, buffer=source.data,
                offset=offset, strides=(point_step,)
            )
            for offset in offsets
        ])
        valid = np.isfinite(coordinates).all(axis=1)
        selected = np.ascontiguousarray(coordinates[valid], dtype=np.float32)

        output = PointCloud2()
        output.header = source.header
        output.height = 1
        output.width = int(selected.shape[0])
        output.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        output.is_bigendian = False
        output.point_step = 12
        output.row_step = output.width * output.point_step
        output.data = selected.tobytes()
        output.is_dense = True
        self._world_publisher.publish(output)
        if not self._world_published_once:
            self._world_published_once = True
            self.get_logger().info(
                f"First independent world cloud: {total_points} -> "
                f"{output.width} compact XYZ points"
            )


rclpy.init()
node = BodyCloudRelay()
try:
    rclpy.spin(node)
except (KeyboardInterrupt, ExternalShutdownException):
    pass
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
PY
BODY_RELAY_PID=$!

# Keep the optional accumulated 3-D preview below the scheduler priority of
# odometry and the body-cloud safety stream.
nice -n 10 python3 -u - <<'PY' &
import base64
import os
import math
import pathlib
import time
from collections import defaultdict

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import PointCloud2, PointField
from std_srvs.srv import Trigger


dynamic_mapping_namespace = {}
dynamic_mapping_source = base64.b64decode(
    os.environ["G1_DYNAMIC_MAPPING_MODULE_B64"]
)
exec(
    compile(
        dynamic_mapping_source,
        "g1pilot/navigation/dynamic_occupancy.py",
        "exec",
    ),
    dynamic_mapping_namespace,
)
DynamicOccupancyMap = dynamic_mapping_namespace["DynamicOccupancyMap"]


class NavigationRelay(Node):
    def __init__(self):
        super().__init__("g1_navigation_cloud_relay")
        self._mapping_mode = os.environ.get(
            "NX_PERCEPTION_MODE", "navigation"
        ) == "mapping"
        self._dynamic_occupancy = (
            DynamicOccupancyMap(
                # G1/Faster-LIO-specific geometry. Unlike the referenced S2
                # mapper, input is already registered in the world frame and
                # no wheeled-base extrinsic or chassis rectangle is reused.
                resolution=0.05,
                map_size_m=60.0,
                obstacle_min_z=0.10,
                obstacle_max_z=0.80,
                overhang_min_z=0.35,
                overhang_max_z=1.60,
                minimum_range_m=0.35,
                maximum_range_m=8.0,
                maximum_rays_per_scan=3000,
            )
            if self._mapping_mode else None
        )
        self._map_published_once = False
        self._last_map_filter_result = None
        self._last_map_filter_log = 0.0
        self._last_dynamic_map_log = 0.0
        # Native Faster-LIO world points are already deskewed and filtered.
        # Retain geometry at 2 cm, but require spatially tolerant evidence
        # from multiple scans before exposing a voxel. A raw point count is
        # not sufficient: several returns from one scan can land in the same
        # voxel and make a transient airborne speck look persistent.
        self._voxel_size = 0.02
        self._confirmation_voxel_size = 0.06
        self._confirmation_ratio = int(round(
            self._confirmation_voxel_size / self._voxel_size
        ))
        # Two scans still retained tens of thousands of weak returns in the
        # 2026-08-05 real map. Three scans matches the reviewed no-weak map.
        self._minimum_scan_observations = 3
        # True above-floor surfaces normally contribute several 2-cm voxels
        # to one 6-cm cell; a lone multipath/ground return does not.
        self._minimum_air_voxels_per_confirmation_cell = 3
        # Stable semantic colors for the read-only RViz map. These thresholds
        # assume the existing floor-aligned FAST-LIO map frame.
        self._floor_min_z = -0.20
        self._floor_max_z = 0.12
        # A tiny 2-D component is removed only when no persistent point rises
        # clearly above the floor nearby. This preserves chair/table legs while
        # rejecting short-lived ground projection clusters.
        self._obstacle_support_min_z = 0.15
        self._obstacle_support_voxel_size = 0.05
        self._obstacle_support_keys = set()
        self._small_component_max_cells = 4
        self._support_radius_cells = 1
        self._weak_observation_limit = 2
        self._maximum_voxels = 1_500_000
        self._voxels = {}
        self._confirmation_scans = {}
        self._last_map_log = 0.0
        self._last_world_update = 0.0
        self._world_period = 0.50
        self._robot_position = None
        # Dense Livox output can contain near-zero placeholders which become
        # an extrinsic-sized blob (~5 cm) around every pose.  Mid-360 returns
        # below 10 cm are not usable environment measurements.
        self._invalid_near_range = 0.10
        # Native Faster-LIO /cloud_registered is already in its floor-aligned
        # world frame.  Keep zero by default; the override is only for an
        # explicitly surveyed global datum.
        self._map_vertical_offset = float(
            os.environ.get("FASTLIO_MAP_Z_OFFSET", "0.0")
        )
        self._map_output_directory = pathlib.Path(
            os.environ.get("FASTLIO_MAP_DIR", "/home/dev/fastlio_maps")
        )
        source_cloud_qos = QoSProfile(depth=1)
        source_cloud_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        source_cloud_qos.durability = DurabilityPolicy.VOLATILE
        map_cloud_qos = QoSProfile(depth=1)
        map_cloud_qos.reliability = ReliabilityPolicy.RELIABLE
        map_cloud_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self._map_cloud_publisher = None
        self._world_subscription = None
        self._odom_subscription = None
        self._calibration_body_subscription = None
        self._latest_calibration_body = None
        self._extrinsic_calibration_done = False
        self._extrinsic_calibration_attempts = 0
        if self._mapping_mode:
            self._map_cloud_publisher = self.create_publisher(
                PointCloud2,
                "/fastlio/map_cloud_nav",
                map_cloud_qos,
            )
            self._world_subscription = self.create_subscription(
                PointCloud2,
                "/cloud_registered",
                self._on_world_cloud,
                source_cloud_qos,
            )
            self._odom_subscription = self.create_subscription(
                Odometry,
                "/localization/odom",
                self._track_odom,
                source_cloud_qos,
            )
            # One-time, same-scan body/world pairing provides an evidence-
            # based LiDAR extrinsic audit. It does not publish or control
            # anything and avoids guessing 0/90/180-degree mounting offsets.
            self._calibration_body_subscription = self.create_subscription(
                PointCloud2,
                "/cloud_registered_body",
                self._track_body_for_extrinsic,
                source_cloud_qos,
            )
        map_qos = QoSProfile(depth=1)
        map_qos.reliability = ReliabilityPolicy.RELIABLE
        map_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self._map_publisher = self.create_publisher(
            OccupancyGrid,
            "/g1_lidar_slam/map_nav",
            map_qos,
        )
        self._map_subscription = None
        if not self._mapping_mode:
            # Navigation keeps the proven lightweight upstream grid relay.
            # Mapping instead publishes the independent inverse-sensor map
            # generated from current registered scans below.
            self._map_subscription = self.create_subscription(
                OccupancyGrid,
                "/g1_lidar_slam/map",
                self._on_map,
                map_qos,
            )
        self._save_service = None
        self._preview_service = None
        self._clear_service = None
        self._support_timer = None
        self._dynamic_map_timer = None
        # Refresh height support periodically, but do not serialize and send a
        # large 3-D preview during navigation. Both continuity failures were
        # aligned with this reliable DDS burst. Preview remains available via
        # /fastlio_map/publish_preview while the robot is software-stopped.
        self._map_preview_max_points = 100_000
        if self._mapping_mode:
            self._save_service = self.create_service(
                Trigger, "/fastlio_map/save_pcd", self._save_pcd
            )
            self._preview_service = self.create_service(
                Trigger, "/fastlio_map/publish_preview", self._publish_preview
            )
            self._clear_service = self.create_service(
                Trigger, "/fastlio_map/clear", self._clear_map
            )
            self._support_timer = self.create_timer(
                10.0, self._refresh_3d_support
            )
            self._dynamic_map_timer = self.create_timer(
                1.0, self._publish_dynamic_2d_map
            )
            self.get_logger().info(
                "MAPPING mode: G1 registered-scan inverse sensor model at "
                "<=2 Hz; temporal log-odds confirmation, ray clearing, "
                "decaying elevated obstacles, spatial outlier filtering; "
                "manual-only 3-D RViz preview and PCD services"
            )
        else:
            self.get_logger().info(
                "NAVIGATION mode: 3-D accumulation/preview/PCD disabled; "
                "relaying 2-D map with conservative single-cell cleanup"
            )

    def _track_odom(self, source):
        position = source.pose.pose.position
        self._robot_position = np.asarray(
            (position.x, position.y, position.z), dtype=np.float64
        )

    def _track_body_for_extrinsic(self, source):
        self._latest_calibration_body = source

    @staticmethod
    def _stamp_nanoseconds(message):
        return (
            int(message.header.stamp.sec) * 1_000_000_000
            + int(message.header.stamp.nanosec)
        )

    def _decode_xyz(self, source):
        total = int(source.width) * int(source.height)
        step = int(source.point_step)
        offsets = [self._field_offset(source, name) for name in ("x", "y", "z")]
        if total <= 0 or step <= 0 or any(offset is None for offset in offsets):
            return np.empty((0, 3), dtype=np.float64)
        endian = ">f4" if source.is_bigendian else "<f4"
        return np.column_stack([
            np.ndarray(
                shape=(total,), dtype=endian, buffer=source.data,
                offset=offset, strides=(step,)
            )
            for offset in offsets
        ]).astype(np.float64, copy=False)

    def _audit_same_scan_extrinsic(self, world_message, world_coordinates):
        if self._extrinsic_calibration_done:
            return
        body_message = self._latest_calibration_body
        if body_message is None:
            return
        delta_ns = abs(
            self._stamp_nanoseconds(world_message)
            - self._stamp_nanoseconds(body_message)
        )
        if delta_ns > 30_000_000:
            return
        body_coordinates = self._decode_xyz(body_message)
        self._extrinsic_calibration_attempts += 1
        if (
            body_coordinates.shape != world_coordinates.shape
            or body_coordinates.shape[0] < 100
        ):
            if self._extrinsic_calibration_attempts <= 3:
                self.get_logger().warning(
                    "LiDAR extrinsic audit cannot pair arrays yet: "
                    f"body={body_coordinates.shape}, "
                    f"world={world_coordinates.shape}, "
                    f"stamp_delta_ms={delta_ns / 1.0e6:.3f}"
                )
            return
        valid = (
            np.isfinite(body_coordinates).all(axis=1)
            & np.isfinite(world_coordinates).all(axis=1)
        )
        body = body_coordinates[valid]
        world = world_coordinates[valid]
        if body.shape[0] < 100:
            return
        if body.shape[0] > 10_000:
            indices = np.linspace(
                0, body.shape[0] - 1, 10_000, dtype=np.int64
            )
            body = body[indices]
            world = world[indices]
        body_center = body.mean(axis=0)
        world_center = world.mean(axis=0)
        covariance = (body - body_center).T @ (world - world_center)
        left, _singular, right_transpose = np.linalg.svd(covariance)
        rotation = right_transpose.T @ left.T
        if np.linalg.det(rotation) < 0.0:
            right_transpose[-1, :] *= -1.0
            rotation = right_transpose.T @ left.T
        translation = world_center - rotation @ body_center
        prediction = body @ rotation.T + translation
        residual = np.linalg.norm(prediction - world, axis=1)
        median = float(np.median(residual))
        percentile_95 = float(np.percentile(residual, 95.0))
        if median > 0.05 or percentile_95 > 0.15:
            if self._extrinsic_calibration_attempts <= 3:
                self.get_logger().warning(
                    "LiDAR same-index extrinsic fit rejected: "
                    f"median={median:.4f}m, p95={percentile_95:.4f}m, "
                    f"paired={body.shape[0]}"
                )
            return
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        pitch = math.atan2(
            -rotation[2, 0],
            math.hypot(rotation[2, 1], rotation[2, 2]),
        )
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        self._extrinsic_calibration_done = True
        self.get_logger().info(
            "LIDAR_SAME_SCAN_EXTRINSIC body_to_map "
            f"xyz=({translation[0]:.6f},{translation[1]:.6f},"
            f"{translation[2]:.6f})m "
            f"rpy_deg=({math.degrees(roll):.4f},"
            f"{math.degrees(pitch):.4f},{math.degrees(yaw):.4f}) "
            f"median={median:.6f}m p95={percentile_95:.6f}m "
            f"paired={body.shape[0]} stamp_delta_ms={delta_ns / 1.0e6:.3f}"
        )

    def _publish_dynamic_2d_map(self):
        snapshot = self._dynamic_occupancy.snapshot()
        if snapshot is None:
            return
        grid, origin_x, origin_y, stats = snapshot
        output = OccupancyGrid()
        output.header.stamp = self.get_clock().now().to_msg()
        output.header.frame_id = "map"
        output.info.map_load_time = output.header.stamp
        output.info.resolution = self._dynamic_occupancy.resolution
        output.info.width = int(grid.shape[1])
        output.info.height = int(grid.shape[0])
        output.info.origin.position.x = float(origin_x)
        output.info.origin.position.y = float(origin_y)
        output.info.origin.orientation.w = 1.0
        output.data = grid.reshape(-1).tolist()
        self._map_publisher.publish(output)

        now = time.monotonic()
        if not self._map_published_once or now - self._last_dynamic_map_log >= 5.0:
            prefix = "First " if not self._map_published_once else ""
            self._map_published_once = True
            self._last_dynamic_map_log = now
            scan_count = stats.get("scan_count", 0)
            occupied_cells = stats.get("occupied_cells", 0)
            free_cells = stats.get("free_cells", 0)
            elevated_cells = stats.get("overhang_occupied_cells", 0)
            removed_sparse = stats.get("removed_sparse_cells", 0)
            removed_tiny = stats.get("removed_tiny_component_cells", 0)
            self.get_logger().info(
                f"{prefix}dynamic G1 map: {output.info.width}x"
                f"{output.info.height}, scans={scan_count}, "
                f"occupied={occupied_cells}, free={free_cells}, "
                f"elevated={elevated_cells}, "
                f"removed_sparse={removed_sparse}, "
                f"removed_tiny={removed_tiny}"
            )

    def _on_map(self, source):
        width = int(source.info.width)
        height = int(source.info.height)
        grid = np.asarray(source.data, dtype=np.int16)
        if width <= 0 or height <= 0 or grid.size != width * height:
            self.get_logger().error(
                "Cannot filter malformed occupancy map: "
                f"{width}x{height}, data={grid.size}"
            )
            return
        grid = grid.reshape(height, width)
        occupied = grid >= 50
        filtered = grid.copy()
        support = np.zeros_like(occupied)
        support_ready = self._mapping_mode and bool(self._obstacle_support_keys)
        if support_ready:
            resolution = float(source.info.resolution)
            origin = source.info.origin
            orientation = origin.orientation
            sin_yaw = 2.0 * (
                orientation.w * orientation.z
                + orientation.x * orientation.y
            )
            cos_yaw = 1.0 - 2.0 * (
                orientation.y * orientation.y
                + orientation.z * orientation.z
            )
            scale = self._obstacle_support_voxel_size
            for support_x, support_y in self._obstacle_support_keys:
                world_x = (support_x + 0.5) * scale
                world_y = (support_y + 0.5) * scale
                delta_x = world_x - origin.position.x
                delta_y = world_y - origin.position.y
                local_x = cos_yaw * delta_x + sin_yaw * delta_y
                local_y = -sin_yaw * delta_x + cos_yaw * delta_y
                column = int(math.floor(local_x / resolution))
                row = int(math.floor(local_y / resolution))
                if 0 <= row < height and 0 <= column < width:
                    support[row, column] = True

            dilated_support = np.zeros_like(support)
            radius = self._support_radius_cells
            for row_offset in range(-radius, radius + 1):
                for column_offset in range(-radius, radius + 1):
                    source_rows = slice(
                        max(0, -row_offset), min(height, height - row_offset)
                    )
                    source_columns = slice(
                        max(0, -column_offset),
                        min(width, width - column_offset),
                    )
                    target_rows = slice(
                        max(0, row_offset), min(height, height + row_offset)
                    )
                    target_columns = slice(
                        max(0, column_offset),
                        min(width, width + column_offset),
                    )
                    dilated_support[target_rows, target_columns] |= support[
                        source_rows, source_columns
                    ]
        else:
            dilated_support = support

        visited = np.zeros_like(occupied)
        removed_cells = 0
        removed_components = 0
        for start_row, start_column in np.argwhere(occupied):
            if visited[start_row, start_column]:
                continue
            component = []
            stack = [(int(start_row), int(start_column))]
            visited[start_row, start_column] = True
            while stack:
                row, column = stack.pop()
                component.append((row, column))
                for row_offset in (-1, 0, 1):
                    for column_offset in (-1, 0, 1):
                        if row_offset == 0 and column_offset == 0:
                            continue
                        neighbor_row = row + row_offset
                        neighbor_column = column + column_offset
                        if not (
                            0 <= neighbor_row < height
                            and 0 <= neighbor_column < width
                        ):
                            continue
                        if not occupied[neighbor_row, neighbor_column]:
                            continue
                        if visited[neighbor_row, neighbor_column]:
                            continue
                        visited[neighbor_row, neighbor_column] = True
                        stack.append((neighbor_row, neighbor_column))

            maximum_size = (
                self._small_component_max_cells if support_ready else 1
            )
            if len(component) > maximum_size:
                continue
            if support_ready and any(
                dilated_support[row, column] for row, column in component
            ):
                continue
            for row, column in component:
                filtered[row, column] = 0
            removed_cells += len(component)
            removed_components += 1

        output = OccupancyGrid()
        output.header = source.header
        output.info = source.info
        output.data = filtered.reshape(-1).tolist()
        self._map_publisher.publish(output)
        support_state = (
            "ready" if support_ready
            else "warming up" if self._mapping_mode
            else "disabled-navigation-mode"
        )
        if not self._map_published_once:
            self._map_published_once = True
            self._last_map_filter_log = time.monotonic()
            self._last_map_filter_result = (
                removed_cells, removed_components, support_ready
            )
            self.get_logger().info(
                f"First navigation map relayed: "
                f"{source.info.width}x{source.info.height}; "
                f"removed {removed_cells} cells in "
                f"{removed_components} unsupported small components; "
                f"3-D support={support_state}"
            )
        elif (
            (removed_cells, removed_components, support_ready)
            != self._last_map_filter_result
            and time.monotonic() - self._last_map_filter_log >= 5.0
        ):
            self._last_map_filter_log = time.monotonic()
            self._last_map_filter_result = (
                removed_cells, removed_components, support_ready
            )
            self.get_logger().info(
                f"Navigation map removed {removed_cells} cells in "
                f"{removed_components} unsupported small components; "
                f"3-D support={support_state}"
            )

    @staticmethod
    def _field_offset(message, name):
        for field in message.fields:
            if field.name == name and field.datatype == PointField.FLOAT32:
                return int(field.offset)
        return None

    def _on_world_cloud(self, source):
        now = time.monotonic()
        if now - self._last_world_update < self._world_period:
            return
        self._last_world_update = now
        if len(self._voxels) >= self._maximum_voxels:
            self.get_logger().error(
                "3-D map reached the voxel safety limit; save and clear it"
            )
            return
        try:
            coordinates = self._decode_xyz(source)
        except (TypeError, ValueError) as error:
            self.get_logger().warning(f"Cannot decode source cloud: {error}")
            return

        if coordinates.size == 0:
            return
        self._audit_same_scan_extrinsic(source, coordinates)

        valid = np.isfinite(coordinates).all(axis=1)
        coordinates = coordinates[valid]
        if coordinates.size == 0:
            return
        # Reject the same impossible near-origin blob from the world scan.
        # Odometry and cloud are produced by the same Faster-LIO instance;
        # 10 cm leaves ample margin for normal Wi-Fi timestamp jitter.
        if self._robot_position is not None:
            relative = coordinates - self._robot_position
            valid_range = np.einsum("ij,ij->i", relative, relative) >= (
                self._invalid_near_range * self._invalid_near_range
            )
            coordinates = coordinates[valid_range]
            if coordinates.size == 0:
                return
        # /cloud_registered is produced directly by Faster-LIO in its world
        # frame.  Do not apply odometry or lidar extrinsics a second time.
        world = coordinates
        world[:, 2] += self._map_vertical_offset

        if self._dynamic_occupancy is not None and self._robot_position is not None:
            self._dynamic_occupancy.integrate_scan(
                self._robot_position[:2], world
            )

        keys = np.floor(world / self._voxel_size).astype(np.int32)
        confirmations_seen_in_scan = set()
        for key_values, point in zip(keys, world):
            key = tuple(int(value) for value in key_values)
            confirmation_key = tuple(
                value // self._confirmation_ratio for value in key
            )
            confirmations_seen_in_scan.add(confirmation_key)
            previous = self._voxels.get(key)
            if previous is None:
                self._voxels[key] = [point[0], point[1], point[2], 1]
            else:
                previous[0] += point[0]
                previous[1] += point[1]
                previous[2] += point[2]
                previous[3] += 1

        # Count a confirmation cell at most once per incoming scan. This is
        # the temporal persistence signal used to reject isolated returns.
        for confirmation_key in confirmations_seen_in_scan:
            self._confirmation_scans[confirmation_key] = (
                self._confirmation_scans.get(confirmation_key, 0) + 1
            )

    def _filtered_points(self, maximum_points=None):
        support_by_confirmation_cell = defaultdict(int)
        for key in self._voxels:
            confirmation_key = tuple(
                value // self._confirmation_ratio for value in key
            )
            scan_observations = self._confirmation_scans.get(
                confirmation_key, 0
            )
            if scan_observations < self._minimum_scan_observations:
                continue
            support_by_confirmation_cell[confirmation_key] += 1

        eligible_count = sum(support_by_confirmation_cell.values())
        stride = 1
        if maximum_points and eligible_count > maximum_points:
            stride = (eligible_count + maximum_points - 1) // maximum_points
        points = []
        obstacle_support_keys = set()
        accepted_index = 0
        for key, values in self._voxels.items():
            confirmation_key = tuple(
                value // self._confirmation_ratio for value in key
            )
            scan_observations = self._confirmation_scans.get(
                confirmation_key, 0
            )
            if scan_observations < self._minimum_scan_observations:
                continue
            sx, sy, sz, count = values
            scale = 1.0 / count
            z = sz * scale
            if (
                z > self._floor_max_z
                and support_by_confirmation_cell[confirmation_key]
                < self._minimum_air_voxels_per_confirmation_cell
            ):
                continue
            x = sx * scale
            y = sy * scale
            if z > self._obstacle_support_min_z:
                support_scale = self._obstacle_support_voxel_size
                obstacle_support_keys.add((
                    int(math.floor(x / support_scale)),
                    int(math.floor(y / support_scale)),
                ))
            if accepted_index % stride:
                accepted_index += 1
                continue
            accepted_index += 1
            points.append((
                x,
                y,
                z,
                float(scan_observations),
            ))
        self._obstacle_support_keys = obstacle_support_keys
        if not points:
            return np.empty((0, 4), dtype=np.float32)
        return np.asarray(points, dtype=np.float32)

    def _refresh_3d_support(self):
        # _filtered_points also refreshes persistent elevated support used by
        # the 2-D small-component filter. Do not serialize or publish the
        # returned cloud from this periodic safety-compatible path.
        points = self._filtered_points(maximum_points=1)
        now = time.monotonic()
        if now - self._last_map_log >= 5.0:
            self._last_map_log = now
            self.get_logger().info(
                f"3-D support refresh: {len(self._voxels)} voxels observed, "
                f"{len(self._obstacle_support_keys)} elevated support cells, "
                f"preview points available={points.size > 0}"
            )

    def _publish_3d_map(self):
        points = self._filtered_points(self._map_preview_max_points)
        if points.size == 0:
            return 0
        # Pack an RViz-compatible FLOAT32 rgb field while retaining intensity
        # as the number of distinct scans that confirmed the spatial cell.
        # Color priority: weak evidence, floor, obstacle, below-floor return.
        colors = np.full(points.shape[0], 0xFF8C00, dtype=np.uint32)
        below_floor = points[:, 2] < self._floor_min_z
        floor = (
            (points[:, 2] >= self._floor_min_z)
            & (points[:, 2] <= self._floor_max_z)
        )
        weak = points[:, 3] <= self._weak_observation_limit
        colors[below_floor] = 0x505050
        colors[floor] = 0x4682B4
        colors[weak] = 0xFF00FF
        colored_points = np.empty((points.shape[0], 5), dtype=np.float32)
        colored_points[:, :4] = points
        colored_points[:, 4] = colors.view(np.float32)

        message = PointCloud2()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        message.height = 1
        message.width = int(points.shape[0])
        message.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=16, datatype=PointField.FLOAT32, count=1),
        ]
        message.is_bigendian = False
        message.point_step = 20
        message.row_step = message.width * message.point_step
        message.data = colored_points.tobytes()
        message.is_dense = True
        self._map_cloud_publisher.publish(message)
        self.get_logger().info(
            f"Published one bounded 3-D RViz preview with {message.width} points"
        )
        return message.width

    def _publish_preview(self, _request, response):
        count = self._publish_3d_map()
        response.success = count > 0
        response.message = (
            f"Published {count} 3-D preview points"
            if count > 0 else "3-D map is empty"
        )
        return response

    def _save_pcd(self, _request, response):
        points = self._filtered_points()
        if points.size == 0:
            response.success = False
            response.message = "3-D map is empty"
            return response
        self._map_output_directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        output = self._map_output_directory / f"fastlio_g1_{stamp}.pcd"
        header = (
            "# .PCD v0.7 - Point Cloud Data file format\n"
            "VERSION 0.7\n"
            "FIELDS x y z intensity\n"
            "SIZE 4 4 4 4\n"
            "TYPE F F F F\n"
            "COUNT 1 1 1 1\n"
            f"WIDTH {points.shape[0]}\n"
            "HEIGHT 1\n"
            "VIEWPOINT 0 0 0 1 0 0 0\n"
            f"POINTS {points.shape[0]}\n"
            "DATA binary\n"
        ).encode("ascii")
        try:
            with output.open("wb") as stream:
                stream.write(header)
                stream.write(points.tobytes())
        except OSError as error:
            response.success = False
            response.message = f"PCD save failed: {error}"
            return response
        response.success = True
        response.message = str(output)
        self.get_logger().info(f"Saved 3-D PCD map: {output}")
        return response

    def _clear_map(self, _request, response):
        count = len(self._voxels)
        self._voxels.clear()
        self._confirmation_scans.clear()
        self._obstacle_support_keys.clear()
        if self._dynamic_occupancy is not None:
            self._dynamic_occupancy.clear()
        response.success = True
        response.message = (
            f"Cleared {count} accumulated voxels and dynamic 2-D map"
        )
        self.get_logger().warning(response.message)
        return response


rclpy.init()
node = NavigationRelay()
try:
    rclpy.spin(node)
except (KeyboardInterrupt, ExternalShutdownException):
    pass
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
PY
THROTTLE_PID=$!

# Use one persistent subscriber for discovery and continuity validation.
# Starting three separate `ros2 topic echo --once` processes with short
# deadlines caused false failures on healthy Wi-Fi DDS streams: every retry
# discarded discovery state before the map reader had matched. The gate below
# still requires all three fresh streams, then measures a full window and
# rejects low-rate or gapped data before control may start.
if ! python3 -u - <<'PY'
import os
import sys
import time

import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2


class RelayContinuityGate(Node):
    def __init__(self):
        super().__init__("g1_navigation_relay_continuity_gate")
        qos = QoSProfile(depth=20)
        qos.reliability = ReliabilityPolicy.BEST_EFFORT
        qos.durability = DurabilityPolicy.VOLATILE
        self.arrivals = {"odom": [], "cloud": [], "map": []}
        self.create_subscription(
            Odometry, "/localization/odom_nav",
            lambda _message: self.arrivals["odom"].append(time.monotonic()), qos
        )
        self.create_subscription(
            PointCloud2, "/cloud_registered_body_nav",
            lambda _message: self.arrivals["cloud"].append(time.monotonic()), qos
        )
        self.create_subscription(
            OccupancyGrid, "/g1_lidar_slam/map_nav",
            lambda _message: self.arrivals["map"].append(time.monotonic()), qos
        )


def spin_until(node, deadline):
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.10)


rclpy.init()
node = RelayContinuityGate()
try:
    # Wi-Fi DDS discovery after a cold container restart can exceed five
    # seconds even though all three relays are healthy. Keep one persistent
    # subscriber alive for a bounded 15-second discovery window; the following
    # 12-second continuity gate still enforces the real rate/gap requirements.
    discovery_deadline = time.monotonic() + 15.0
    while (
        time.monotonic() < discovery_deadline
        and not all(node.arrivals.values())
    ):
        rclpy.spin_once(node, timeout_sec=0.10)
    if not all(node.arrivals.values()):
        missing = [name for name, values in node.arrivals.items() if not values]
        missing_text = ",".join(missing)
        print(f"[NX perception] continuity gate missing: {missing_text}")
        sys.exit(1)

    node.arrivals = {"odom": [], "cloud": [], "map": []}
    window_start = time.monotonic()
    window_duration = 12.0
    spin_until(node, window_start + window_duration)
    window_end = time.monotonic()
    mode = os.environ.get("NX_PERCEPTION_MODE", "navigation")
    if mode == "navigation":
        # Autonomous navigation consumes this stream as a safety LaserScan.
        requirements = {
            "odom": (90, 0.50),
            # Keep the startup gate consistent with the measured nav2point
            # workstation scan deadline. At vx<=0.25 m/s, 1.05 s permits at
            # most 0.263 m travel inside the 0.65 m avoidance buffer. Longer
            # gaps still fail startup and stop an active navigation session.
            "cloud": (60, 1.05),
            "map": (8, 2.00),
        }
    else:
        # Dedicated mapping uses /cloud_registered internally and manual Token
        # driving, not autonomous local avoidance. Keep a liveness check on the
        # downsampled display cloud without imposing the navigation deadline.
        requirements = {
            "odom": (90, 0.50),
            "cloud": (24, 2.00),
            "map": (8, 2.00),
        }
    print(f"[NX perception] continuity profile: {mode}")
    passed = True
    for name, (minimum_count, maximum_gap) in requirements.items():
        values = node.arrivals[name]
        gaps = [later - earlier for earlier, later in zip(values, values[1:])]
        if values:
            gaps.append(window_end - values[-1])
        measured_gap = max(gaps, default=window_duration)
        rate = len(values) / window_duration
        stream_passed = len(values) >= minimum_count and measured_gap <= maximum_gap
        passed &= stream_passed
        status = "PASS" if stream_passed else "FAIL"
        print(
            f"[NX perception] continuity {name}: {rate:.2f} Hz, "
            f"max_gap={measured_gap:.3f}s, "
            f"{status}"
        )
    if not passed:
        sys.exit(1)
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
PY
then
  echo "[NX perception] ERROR: relay continuity gate failed; do not start control." >&2
  exit 3
fi

echo "[NX perception] topic status:"
ros2 topic info --no-daemon --spin-time 1 /localization/odom_nav || true
ros2 topic info --no-daemon --spin-time 1 /cloud_registered_body_nav || true
ros2 topic info --no-daemon --spin-time 1 /g1_lidar_slam/map_nav || true
if [[ "${NX_PERCEPTION_MODE}" == "mapping" ]]; then
  ros2 topic info --no-daemon --spin-time 1 /fastlio/map_cloud_nav || true
fi
echo
if [[ "${NX_PERCEPTION_MODE}" == "mapping" ]]; then
  echo "[NX perception] fresh odom/cloud/map verified; 3-D mapping RUNNING."
  echo "[NX perception] authoritative filtered 2-D map: /g1_lidar_slam/map_nav"
  echo "[NX perception] the startup HTTP PGM URL is an upstream raw diagnostic, not the edited/final map."
else
  echo "[NX perception] fresh odom/cloud/map verified; NAVIGATION perception RUNNING."
fi
echo "Ctrl+C stops perception."
if [[ "${NX_PERCEPTION_MODE}" == "mapping" ]]; then
  echo "Save PCD: ros2 service call /fastlio_map/save_pcd std_srvs/srv/Trigger '{}'"
  echo "Publish one 3-D preview while stopped: ros2 service call /fastlio_map/publish_preview std_srvs/srv/Trigger '{}'"
  echo "Clear 3-D map: ros2 service call /fastlio_map/clear std_srvs/srv/Trigger '{}'"
fi

while true; do
  sleep 2
done
'
