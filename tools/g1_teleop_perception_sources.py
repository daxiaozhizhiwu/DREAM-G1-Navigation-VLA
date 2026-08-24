#!/usr/bin/env python3
"""Own the read-only LiDAR/map-pose sources for a manual G1 mapping run.

The supervisor starts no navigation planner, Token/SONIC process, velocity
publisher, or Unitree command client.  Robot motion remains exclusively under
an independently operated teleoperation controller.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = Path("/home/dream/miniforge3/envs/dream/bin/python")
FORBIDDEN_MOTION_TOKENS = (
    "cmd_vel",
    "auto_enable",
    "g1pilot/goal",
    "g1pilot/cancel",
    "token_navigation",
    "sonic_navigation",
    "g1_deploy_onnx_ref",
    "unitree_sdk2",
    "sport_client",
)
REMOTE_CONTROL_PROCESS_MARKERS = (
    "g1_deploy_onnx_ref",
    # A navigation terminal-1 SSH session owns the same LiDAR containers as
    # teleop mapping and stops them from its EXIT trap.  It is incompatible
    # even before Token/SONIC starts sending motion.
    "nx_perception_mode=navigation",
    "nx_perception_mode=mapping",
    "run_nx_perception.sh",
)


class SourceError(RuntimeError):
    pass


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def udp_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind(("0.0.0.0", int(port)))
        except OSError:
            return False
    return True


def stop_process(process: subprocess.Popen[Any] | None, timeout: float = 15.0) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            process.wait(timeout=3.0)


def assert_no_motion_command(parts: list[str] | tuple[str, ...] | str) -> None:
    rendered = parts if isinstance(parts, str) else " ".join(str(item) for item in parts)
    lowered = rendered.lower()
    violations = [token for token in FORBIDDEN_MOTION_TOKENS if token in lowered]
    if violations:
        raise SourceError("motion-capable command rejected: " + ",".join(violations))


def find_remote_control_processes(process_listing: str) -> list[str]:
    """Extract control-capable NX processes from a generic read-only ps list."""

    matches: list[str] = []
    for line in process_listing.splitlines():
        lowered = line.lower()
        if any(marker in lowered for marker in REMOTE_CONTROL_PROCESS_MARKERS):
            matches.append(line.strip())
    return matches


def is_sonic_process_line(line: str) -> bool:
    """Classify ``ps -eo pid,comm,args`` without matching shell source text."""

    fields = str(line).strip().split(None, 2)
    if len(fields) < 2:
        return False
    return fields[1].lower().startswith("g1_deploy_onnx")


def process_identity(line: str) -> str:
    fields = str(line).strip().split(None, 2)
    return " ".join(fields[:2]) if fields else "unknown"


def is_mapping_terminal1_line(line: str) -> bool:
    lowered = str(line).lower()
    return "nx_perception_mode=mapping" in lowered


def is_navigation_terminal1_line(line: str) -> bool:
    lowered = str(line).lower()
    return "nx_perception_mode=navigation" in lowered


REMOTE_START_POSE = r"""set -Eeuo pipefail
run_id="$1"
host_ip="$2"
port="$3"
source_topic="$4"
remote_dir="/tmp/g1_dream_teleop_sources/${run_id}"
mkdir -p "$remote_dir"
chmod 700 "$remote_dir"
pidfile="$remote_dir/map_pose.pid"
logfile="$remote_dir/map_pose.log"
existing="$(pgrep -f "^/usr/bin/python3 /home/dev/g1_odom_udp_sender.py .*--port ${port}([[:space:]]|$)" || true)"
if [[ -n "$existing" ]]; then
  echo "map-pose relay port ${port} is already owned by PID(s): ${existing}" >&2
  exit 17
fi
setsid bash -lc '
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=50
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export ROS_DISABLE_DAEMON=1
  unset ROS_LOCALHOST_ONLY
  export CYCLONEDDS_URI="<CycloneDDS><Domain><General><AllowMulticast>spdp</AllowMulticast><Interfaces><NetworkInterface name=\"eth10\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
  exec /usr/bin/python3 /home/dev/g1_odom_udp_sender.py \
    --odom-topic "$1" --host "$2" --port "$3" \
    --qos-reliability best_effort --max-send-hz 20 --timestamp-mode wall
' g1-teleop-map-pose "$source_topic" "$host_ip" "$port" >"$logfile" 2>&1 < /dev/null &
pid="$!"
printf '%s\n' "$pid" >"$pidfile"
sleep 1
kill -0 "$pid"
printf '{"pid":%s,"pidfile":"%s","log":"%s"}\n' "$pid" "$pidfile" "$logfile"
"""


REMOTE_STOP_POSE = r"""set -Eeuo pipefail
run_id="$1"
remote_dir="/tmp/g1_dream_teleop_sources/${run_id}"
pidfile="$remote_dir/map_pose.pid"
if [[ -s "$pidfile" ]]; then
  pid="$(cat "$pidfile")"
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 -- "-$pid" 2>/dev/null; then
    kill -INT -- "-$pid" 2>/dev/null || true
    for _ in $(seq 1 40); do
      kill -0 -- "-$pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -0 -- "-$pid" 2>/dev/null && kill -TERM -- "-$pid" 2>/dev/null || true
  fi
fi
if [[ -f "$remote_dir/map_pose.log" ]]; then
  tail -n 200 "$remote_dir/map_pose.log"
fi
rm -f "$remote_dir/map_pose.pid" "$remote_dir/map_pose.log"
rmdir "$remote_dir" 2>/dev/null || true
"""


REMOTE_START_MAP_NAV_EXPORT = r"""set -Eeuo pipefail
run_id="$1"
port="$2"
map_topic="$3"
odom_topic="$4"
remote_dir="/tmp/g1_dream_map_nav_export/${run_id}"
mkdir -p "$remote_dir"
chmod 700 "$remote_dir"
if ss -H -ltn "sport = :${port}" 2>/dev/null | grep -q .; then
  echo "map export HTTP port ${port} is already occupied" >&2
  exit 18
fi
setsid bash -lc '
  source /opt/ros/humble/setup.bash
  export ROS_DOMAIN_ID=50 ROS_LOCALHOST_ONLY=0 ROS_DISABLE_DAEMON=1
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  exec /usr/bin/python3 /home/dev/g1_occupancy_grid_exporter.py \
    --map-topic "$1" --odom-topic "$2" --map-frame map \
    --base-frame mid360_real_frame --output-dir "$3" \
    --output-prefix lidar_nav_map_latest --pose-hz 5 --pose-stale-sec 2
' g1-map-nav-export "$map_topic" "$odom_topic" "$remote_dir" \
  >"$remote_dir/exporter.log" 2>&1 < /dev/null &
exporter_pid="$!"
printf '%s\n' "$exporter_pid" >"$remote_dir/exporter.pid"
setsid /usr/bin/python3 -m http.server "$port" --bind 0.0.0.0 \
  --directory "$remote_dir" >"$remote_dir/http.log" 2>&1 < /dev/null &
http_pid="$!"
printf '%s\n' "$http_pid" >"$remote_dir/http.pid"
sleep 1
kill -0 "$exporter_pid"
kill -0 "$http_pid"
printf '{"exporter_pid":%s,"http_pid":%s,"directory":"%s"}\n' \
  "$exporter_pid" "$http_pid" "$remote_dir"
"""


REMOTE_STOP_MAP_NAV_EXPORT = r"""set -Eeuo pipefail
run_id="$1"
remote_dir="/tmp/g1_dream_map_nav_export/${run_id}"
for name in exporter http; do
  pidfile="$remote_dir/${name}.pid"
  if [[ -s "$pidfile" ]]; then
    pid="$(cat "$pidfile")"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 -- "-$pid" 2>/dev/null; then
      kill -INT -- "-$pid" 2>/dev/null || true
      for _ in $(seq 1 30); do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 0.1
      done
      kill -0 -- "-$pid" 2>/dev/null && kill -TERM -- "-$pid" 2>/dev/null || true
    fi
  fi
done
for file in "$remote_dir"/exporter.log "$remote_dir"/http.log; do
  [[ -f "$file" ]] && tail -n 100 "$file"
done
rm -f "$remote_dir"/exporter.pid "$remote_dir"/http.pid \
  "$remote_dir"/exporter.log "$remote_dir"/http.log \
  "$remote_dir"/lidar_nav_map_latest.json \
  "$remote_dir"/lidar_nav_map_latest.yaml \
  "$remote_dir"/lidar_nav_map_latest.pgm \
  "$remote_dir"/lidar_nav_map_latest_raw.pgm
rmdir "$remote_dir" 2>/dev/null || true
rmdir /tmp/g1_dream_map_nav_export 2>/dev/null || true
"""


class TeleopPerceptionSources:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.semantic_dir = Path(args.semantic_dir).expanduser().resolve()
        self.summary_path = self.output_dir / "summary.json"
        self.pose_report_path = self.output_dir / "map_pose_receiver.json"
        self.events_path = self.output_dir / "events.jsonl"
        self.stop_file = self.output_dir / "STOP_REQUESTED"
        self.started_wall = time.time()
        self.run_id = self.output_dir.parent.name + "_" + str(os.getpid())
        self.receiver: subprocess.Popen[Any] | None = None
        self.lidar_sync: subprocess.Popen[Any] | None = None
        self.receiver_log: Any | None = None
        self.lidar_log: Any | None = None
        self.remote_pose: dict[str, Any] | None = None
        self.remote_map_export: dict[str, Any] | None = None
        self.lidar_owned = False
        self.outcome = "not_started"
        self.error = ""
        self.readiness: dict[str, Any] = {}
        self.nx_control_preflight: dict[str, Any] = {}
        self.events_handle: Any | None = None

    def ssh(self, *, tty: bool = False) -> list[str]:
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=6",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=3",
        ]
        if tty:
            command.append("-tt")
        command.append(self.args.g1_ssh)
        return command

    def event(self, name: str, **fields: Any) -> None:
        if self.events_handle is None:
            return
        self.events_handle.write(
            json.dumps({"event": name, "wall_time": time.time(), **fields}, ensure_ascii=False)
            + "\n"
        )
        self.events_handle.flush()

    def capture(
        self,
        command: list[str],
        *,
        input_text: str | None = None,
        timeout: float = 30.0,
        check: bool = True,
        interactive: bool = False,
    ) -> subprocess.CompletedProcess[Any]:
        assert_no_motion_command(command)
        completed = subprocess.run(
            command,
            cwd=ROOT,
            input=None if interactive else input_text,
            text=not interactive,
            stdout=None if interactive else subprocess.PIPE,
            stderr=None if interactive else subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        if check and completed.returncode != 0:
            output = "" if interactive else str(completed.stdout or "")[-4000:]
            if command and Path(command[0]).name == "ssh":
                lowered = output.lower()
                if any(
                    token in lowered
                    for token in (
                        "no route to host",
                        "network is unreachable",
                        "connection timed out",
                        "operation timed out",
                        "connection refused",
                    )
                ):
                    raise SourceError(
                        f"G1 NX ({self.args.g1_ip}) 无法通过 Wi-Fi 访问；"
                        "请确认 G1 已上电、unitree-wifi_5G 已连接且 NX 地址可达。"
                        "本程序没有尝试发送任何运动指令。"
                    )
            raise SourceError(f"command failed ({completed.returncode}): {' '.join(command)}\n{output}")
        return completed

    def lidar_metadata(self) -> dict[str, Any] | None:
        try:
            with urllib.request.urlopen(
                f"http://{self.args.g1_ip}:{self.args.lidar_http_port}/lidar_nav_map_latest.json",
                timeout=1.5,
            ) as response:
                value = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError, json.JSONDecodeError, urllib.error.URLError):
            return None
        return value if isinstance(value, dict) and value.get("ok") is True else None

    def preflight(self) -> None:
        if self.args.duration_sec <= 0:
            raise SourceError("duration-sec must be positive")
        if not DEFAULT_PYTHON.is_file():
            raise SourceError(f"DREAM Python is missing: {DEFAULT_PYTHON}")
        for path in (
            ROOT / "tools" / "g1_odom_udp_receiver.py",
            ROOT / "tools" / "sync_g1_lidar_map.py",
        ):
            if not path.is_file():
                raise SourceError(f"required source tool is missing: {path}")
        if not udp_available(self.args.pose_udp_port):
            raise SourceError(f"map-pose UDP port is occupied: {self.args.pose_udp_port}")
        if self.args.map_source_profile == "navigation_map_nav":
            if not self.args.allow_navigation_terminal1_source:
                raise SourceError(
                    "navigation_map_nav requires --allow-navigation-terminal1-source"
                )
            if self.args.source_topic != "/localization/odom_nav":
                raise SourceError(
                    "navigation_map_nav requires source topic /localization/odom_nav"
                )
            remote_check = (
                "test -f /home/dev/g1_odom_udp_sender.py && "
                "test -f /home/dev/g1_occupancy_grid_exporter.py && printf ready"
            )
        else:
            remote_check = (
                "test -x /home/dev/g1_lidar_mapping_docker.sh && "
                "test -f /home/dev/g1_odom_udp_sender.py && "
                "test -f /home/dev/faster_lio_mid360_g1_nx.yaml && "
                "grep -Eq 'tf_middle_frame:[[:space:]]*\"?dummy\"?' "
                "/home/dev/faster_lio_mid360_g1_nx.yaml && printf ready"
            )
        remote = self.capture(self.ssh() + [remote_check])
        if str(remote.stdout or "").strip() != "ready":
            raise SourceError("G1 read-only LiDAR/map-pose tools are not ready")
        self.require_nx_control_preflight()
        assert_no_motion_command(REMOTE_START_POSE)
        assert_no_motion_command(REMOTE_STOP_POSE)
        assert_no_motion_command(REMOTE_START_MAP_NAV_EXPORT)
        assert_no_motion_command(REMOTE_STOP_MAP_NAV_EXPORT)

    def start_map_nav_export(self) -> None:
        if self.args.map_source_profile != "navigation_map_nav":
            return
        completed = self.capture(
            self.ssh()
            + [
                "bash",
                "-s",
                "--",
                self.run_id,
                str(self.args.lidar_http_port),
                "/g1_lidar_slam/map_nav",
                self.args.source_topic,
            ],
            input_text=REMOTE_START_MAP_NAV_EXPORT,
            timeout=20.0,
        )
        try:
            value = json.loads(str(completed.stdout or "").strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise SourceError("map_nav exporter returned an invalid response") from exc
        if not isinstance(value, dict) or not value.get("exporter_pid"):
            raise SourceError("map_nav exporter did not return scoped PIDs")
        self.remote_map_export = value
        self.event("authoritative_map_nav_export_started", **value)

    def require_nx_control_preflight(self) -> None:
        """Check the G1 once for an already-running external controller.

        The manual-teleoperation stack deliberately does not contact the
        navigation workstation.  This one-time NX process-table read happens
        before RealSense startup and protects the handheld controller from an
        already-running SONIC/deployment process.  It is not repeated during
        mapping because camera USB reset can briefly make NX SSH unavailable.
        """

        process_listing = self.capture(
            self.ssh() + ["ps -eo pid=,comm=,args="], timeout=12.0
        )
        incompatible = find_remote_control_processes(
            str(process_listing.stdout or "")
        )
        motion_control = [
            line for line in incompatible if is_sonic_process_line(line)
        ]
        terminal1_owners = [
            line for line in incompatible if line not in motion_control
        ]
        authorized_mapping_control = bool(
            motion_control
            and self.args.allow_mapping_sonic_controller
            and terminal1_owners
            and any(is_mapping_terminal1_line(line) for line in terminal1_owners)
            and not any(is_navigation_terminal1_line(line) for line in terminal1_owners)
            and self.args.map_source_profile == "navigation_map_nav"
        )
        if (motion_control and not authorized_mapping_control) or (
            terminal1_owners and not self.args.allow_navigation_terminal1_source
        ):
            raise SourceError(
                "G1 NX still has an external navigation/SONIC session. Its "
                "terminal-1 cleanup can reset or stop FAST-LIO; coordinate with "
                "the navigation operator before teleop mapping: "
                + " | ".join(process_identity(line) for line in incompatible[:8])
            )
        if self.args.allow_navigation_terminal1_source and not terminal1_owners:
            raise SourceError(
                "navigation terminal-1 reuse was requested, but its NX ownership "
                "marker is absent; start and keep terminal 1 ready before DREAM"
            )
        self.nx_control_preflight = {
            "ok": True,
            "checked_once_before_camera_start": True,
            "runtime_navigation_workstation_polling": False,
            "runtime_nx_ssh_polling": False,
            "navigation_terminal1_source_reused": bool(terminal1_owners),
            "terminal1_owner_processes": [
                process_identity(line) for line in terminal1_owners
            ],
            "conflicting_processes": [
                process_identity(line)
                for line in ([] if authorized_mapping_control else motion_control)
            ],
            "external_mapping_sonic_controller_active": authorized_mapping_control,
            "external_mapping_motion_control_processes": [
                process_identity(line) for line in motion_control
            ] if authorized_mapping_control else [],
            "motion_control_by_this_process": False,
        }

    def ensure_lidar(self) -> None:
        if self.lidar_metadata() is not None:
            self.event("lidar_reused")
            return
        if self.args.map_source_profile == "navigation_map_nav":
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if self.lidar_metadata() is not None:
                    self.event("authoritative_map_nav_ready")
                    return
                time.sleep(0.5)
            raise SourceError(
                "navigation terminal-1 is present but authoritative /g1_lidar_slam/map_nav "
                "did not reach the scoped exporter"
            )
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            raise SourceError(
                "G1 LiDAR mapping is offline and sudo requires an interactive terminal"
            )
        print(
            "[teleop-sources] 启动 G1 MID-360/FAST-LIO；如提示，请输入一次 G1 sudo 密码。",
            flush=True,
        )
        # The remote script may create the driver before a later sudo/start
        # step fails.  Claim cleanup responsibility before invoking it so a
        # partial startup cannot leave stale LiDAR containers behind.
        self.lidar_owned = True
        self.capture(
            self.ssh(tty=True) + ["/home/dev/g1_lidar_mapping_docker.sh", "start"],
            timeout=self.args.lidar_start_timeout_sec,
            interactive=True,
        )
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if self.lidar_metadata() is not None:
                self.event("lidar_started")
                return
            time.sleep(0.5)
        raise SourceError("G1 LiDAR mapping command returned but its HTTP map is not ready")

    def start_receiver(self) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "ROS_DOMAIN_ID": "50",
                "ROS_LOCALHOST_ONLY": "0",
                "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
                "ROS_DISABLE_DAEMON": "1",
            }
        )
        command = [
            str(DEFAULT_PYTHON),
            str(ROOT / "tools" / "g1_odom_udp_receiver.py"),
            "--bind",
            "0.0.0.0",
            "--port",
            str(self.args.pose_udp_port),
            "--publish-topic",
            self.args.publish_topic,
            "--qos-reliability",
            "reliable",
            # This Faster-LIO deployment publishes the numeric map_T_dummy
            # pose but labels the Odometry child as torso_link.  TF exposes
            # dummy->torso_link separately.  Normalize only that audited
            # label; retain z/roll/pitch exactly.
            "--override-child-frame-id",
            self.args.expected_base_frame_id,
            "--report",
            str(self.pose_report_path),
        ]
        assert_no_motion_command(command)
        self.receiver_log = (self.output_dir / "map_pose_receiver.log").open("wb")
        self.receiver = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=self.receiver_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.event("map_pose_receiver_started", pid=self.receiver.pid)

    def start_remote_pose(self) -> None:
        completed = self.capture(
            self.ssh()
            + [
                "bash",
                "-s",
                "--",
                self.run_id,
                self.args.host_ip,
                str(self.args.pose_udp_port),
                self.args.source_topic,
            ],
            input_text=REMOTE_START_POSE,
            timeout=20.0,
        )
        try:
            value = json.loads(str(completed.stdout or "").strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise SourceError("G1 map-pose sender returned an invalid response") from exc
        if not isinstance(value, dict) or not value.get("pid"):
            raise SourceError("G1 map-pose sender did not return a PID")
        self.remote_pose = value
        self.event("g1_map_pose_sender_started", **value)

    def start_lidar_sync(self) -> None:
        command = [
            str(DEFAULT_PYTHON),
            str(ROOT / "tools" / "sync_g1_lidar_map.py"),
            "--base-url",
            f"http://{self.args.g1_ip}:{self.args.lidar_http_port}",
            "--output-dir",
            str(self.semantic_dir),
            "--interval-sec",
            "1",
        ]
        assert_no_motion_command(command)
        self.lidar_log = (self.output_dir / "lidar_map_sync.log").open("wb")
        self.lidar_sync = subprocess.Popen(
            command,
            cwd=ROOT,
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=self.lidar_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.event("lidar_map_sync_started", pid=self.lidar_sync.pid)

    def current_readiness(
        self, *, minimum_pose_hz: float | None = None
    ) -> dict[str, Any]:
        report = read_json(self.pose_report_path) or {}
        lidar = read_json(self.semantic_dir / "lidar_nav_map_latest.json") or {}
        pose_rate_threshold = (
            self.args.minimum_pose_hz
            if minimum_pose_hz is None
            else float(minimum_pose_hz)
        )
        try:
            map_age = max(
                0.0,
                time.time() - (self.semantic_dir / "lidar_nav_map_latest.json").stat().st_mtime,
            )
        except OSError:
            map_age = None
        pose_rate = float(report.get("recent_rate_hz") or 0.0)
        pose_age = report.get("latest_receive_age_sec")
        pose_ok = bool(
            report.get("ready") is True
            and pose_rate >= pose_rate_threshold
            and pose_age is not None
            and float(pose_age) <= self.args.maximum_pose_age_sec
            # Do not flatten the source pose.  The current D435i candidate was
            # fitted against this complete FAST-LIO map_T_base_footprint
            # numeric transform.  The only override is the audited naming
            # defect described in start_receiver().
            and report.get("source_frame_id") == self.args.expected_map_frame_id
            and report.get("source_child_frame_id")
            == self.args.expected_source_child_frame_id
            and report.get("published_frame_id") == self.args.expected_map_frame_id
            and report.get("published_child_frame_id") == self.args.expected_base_frame_id
            and report.get("project_planar") is False
        )
        map_ok = bool(
            lidar.get("ok") is True
            and lidar.get("pose_valid") is True
            and map_age is not None
            and map_age <= self.args.maximum_map_age_sec
            and lidar.get("frame_id") == self.args.expected_map_frame_id
            and (
                self.args.map_source_profile != "navigation_map_nav"
                or lidar.get("map_topic") == "/g1_lidar_slam/map_nav"
            )
        )
        reasons: list[str] = []
        if not pose_ok:
            reasons.append("map_pose_unhealthy")
        if not map_ok:
            reasons.append("lidar_map_unhealthy")
        return {
            "ok": pose_ok and map_ok,
            "reasons": reasons,
            "map_T_base": {
                "topic": self.args.publish_topic,
                "source_topic": self.args.source_topic,
                "rate_hz": pose_rate,
                "minimum_rate_hz": pose_rate_threshold,
                "age_sec": pose_age,
                "frame_id": report.get("published_frame_id"),
                "child_frame_id": report.get("published_child_frame_id"),
                "projection": "full_6dof_source_pose_preserved",
            },
            "lidar_map": {
                "width": lidar.get("width"),
                "height": lidar.get("height"),
                "resolution_m": lidar.get("resolution_m"),
                "pose_valid": lidar.get("pose_valid"),
                "age_sec": map_age,
                "source_topic": lidar.get("map_topic"),
                "frame_id": lidar.get("frame_id"),
                "source_profile": self.args.map_source_profile,
            },
            "motion_publishers": [],
            "autonomous_navigation_started": False,
            "g1_nx_motion_control_processes": [],
            "external_mapping_sonic_controller_active": bool(
                self.nx_control_preflight.get(
                    "external_mapping_sonic_controller_active", False
                )
            ),
        }

    def write_summary(self) -> None:
        if not self.output_dir.exists():
            return
        atomic_json(
            self.summary_path,
            {
                "schema_version": "dream/g1-teleop-perception-sources/v1",
                "outcome": self.outcome,
                "error": self.error or None,
                "started_wall_time": self.started_wall,
                "finished_wall_time": time.time(),
                "readiness": self.readiness,
                "robot_motion_mode": "external_manual_teleoperation",
                "motion_control_by_this_process": False,
                "motion_publishers": [],
                "navigation_components_started": [],
                "nx_control_preflight": self.nx_control_preflight,
                "lidar_service_owned": self.lidar_owned,
                "map_source_profile": self.args.map_source_profile,
                "authoritative_map_topic": (
                    "/g1_lidar_slam/map_nav"
                    if self.args.map_source_profile == "navigation_map_nav"
                    else "/g1_lidar_slam/map"
                ),
                "remote_map_export": self.remote_map_export,
                "remote_pose_sender": self.remote_pose,
            },
        )

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.args.ready_timeout_sec
        while time.monotonic() < deadline:
            if self.stop_file.is_file():
                self.event("parent_stop_requested")
                return
            for name, process in (("map-pose receiver", self.receiver), ("LiDAR sync", self.lidar_sync)):
                if process is not None and process.poll() is not None:
                    raise SourceError(f"{name} exited before readiness (rc={process.poll()})")
            self.readiness = self.current_readiness()
            self.write_summary()
            if self.readiness["ok"]:
                print(
                    "[teleop-sources] 实时 LiDAR 图与 map_T_base 门禁通过；未启动导航或运动发布器。",
                    flush=True,
                )
                self.event("sources_ready", readiness=self.readiness)
                return
            time.sleep(0.5)
        raise SourceError("teleop perception source readiness timeout: " + ",".join(self.readiness.get("reasons") or []))

    def monitor(self) -> None:
        deadline = time.monotonic() + self.args.duration_sec
        unhealthy_since: float | None = None
        while time.monotonic() < deadline:
            if self.stop_file.is_file():
                self.event("parent_stop_requested")
                return
            for name, process in (("map-pose receiver", self.receiver), ("LiDAR sync", self.lidar_sync)):
                if process is not None and process.poll() is not None:
                    raise SourceError(f"{name} exited while active (rc={process.poll()})")
            # Startup has already proved the nominal 8 Hz contract.  Once
            # active, allow bounded scheduling jitter while retaining the age
            # gate and a fail-closed sustained-loss floor compatible with the
            # 0.3 s pose synchronization budget.
            self.readiness = self.current_readiness(
                minimum_pose_hz=self.args.minimum_continuous_pose_hz
            )
            self.write_summary()
            if self.readiness["ok"]:
                unhealthy_since = None
            elif unhealthy_since is None:
                unhealthy_since = time.monotonic()
                self.event("sources_degraded", reasons=self.readiness["reasons"])
            elif time.monotonic() - unhealthy_since > self.args.data_loss_grace_sec:
                raise SourceError(
                    "teleop perception sources stayed unhealthy: "
                    + ",".join(self.readiness["reasons"])
                )
            time.sleep(0.5)

    def cleanup(self) -> None:
        stop_process(self.lidar_sync)
        stop_process(self.receiver)
        if self.remote_pose is not None:
            completed = self.capture(
                self.ssh() + ["bash", "-s", "--", self.run_id],
                input_text=REMOTE_STOP_POSE,
                timeout=20.0,
                check=False,
            )
            (self.output_dir / "g1_map_pose_sender.log").write_text(
                str(completed.stdout or ""), encoding="utf-8"
            )
        if self.remote_map_export is not None:
            completed = self.capture(
                self.ssh() + ["bash", "-s", "--", self.run_id],
                input_text=REMOTE_STOP_MAP_NAV_EXPORT,
                timeout=20.0,
                check=False,
            )
            (self.output_dir / "g1_map_nav_exporter.log").write_text(
                str(completed.stdout or ""), encoding="utf-8"
            )
        if self.lidar_owned:
            try:
                self.capture(
                    self.ssh(tty=True) + ["/home/dev/g1_lidar_mapping_docker.sh", "stop"],
                    timeout=45.0,
                    check=False,
                    interactive=True,
                )
            except (OSError, subprocess.TimeoutExpired):
                self.event("lidar_stop_unconfirmed")
        for handle_name in ("receiver_log", "lidar_log"):
            handle = getattr(self, handle_name)
            if handle is not None:
                handle.flush()
                handle.close()
                setattr(self, handle_name, None)

    def run(self) -> int:
        if self.args.dry_run:
            self.preflight()
            print(
                json.dumps(
                    {
                        "mode": "external_manual_teleoperation_perception_only",
                        "source_topic": self.args.source_topic,
                        "map_source_profile": self.args.map_source_profile,
                        "authoritative_map_topic": (
                            "/g1_lidar_slam/map_nav"
                            if self.args.map_source_profile == "navigation_map_nav"
                            else "/g1_lidar_slam/map"
                        ),
                        "published_map_T_base_topic": self.args.publish_topic,
                        "lidar_map_url": f"http://{self.args.g1_ip}:{self.args.lidar_http_port}",
                        "motion_publishers": [],
                        "navigation_components": [],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.semantic_dir.mkdir(parents=True, exist_ok=True)
        self.events_handle = self.events_path.open("a", encoding="utf-8", buffering=1)
        try:
            self.preflight()
            self.start_map_nav_export()
            self.ensure_lidar()
            self.start_receiver()
            self.start_remote_pose()
            self.start_lidar_sync()
            self.wait_ready()
            self.monitor()
            self.outcome = "completed"
            return 0
        except KeyboardInterrupt:
            self.outcome = "interrupted"
            self.error = "operator_interrupt"
            return 130
        except Exception as exc:
            self.outcome = "failed"
            self.error = str(exc)
            print(f"[teleop-sources] FAIL-CLOSED: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            self.cleanup()
            self.write_summary()
            if self.events_handle is not None:
                self.events_handle.close()
                self.events_handle = None
            print(f"[teleop-sources] report: {self.summary_path}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--semantic-dir", required=True)
    parser.add_argument("--duration-sec", type=float, default=2400.0)
    parser.add_argument("--ready-timeout-sec", type=float, default=180.0)
    parser.add_argument("--data-loss-grace-sec", type=float, default=10.0)
    parser.add_argument("--lidar-start-timeout-sec", type=float, default=120.0)
    parser.add_argument("--g1-ssh", default=os.environ.get("G1_SSH", "g1-dream"))
    parser.add_argument("--g1-ip", default=os.environ.get("G1_IP", "192.168.0.240"))
    parser.add_argument("--host-ip", default=os.environ.get("DREAM_HOST_IP", ""))
    parser.add_argument("--lidar-http-port", type=int, default=8766)
    parser.add_argument(
        "--map-source-profile",
        choices=("legacy_http", "navigation_map_nav"),
        default="legacy_http",
    )
    parser.add_argument("--pose-udp-port", type=int, default=56033)
    parser.add_argument("--source-topic", default="/localization/odom")
    parser.add_argument("--publish-topic", default="/lidar_odometry/pose_fixed")
    parser.add_argument("--expected-map-frame-id", default="map")
    parser.add_argument("--expected-source-child-frame-id", default="torso_link")
    parser.add_argument("--expected-base-frame-id", default="base_footprint")
    parser.add_argument("--minimum-pose-hz", type=float, default=8.0)
    parser.add_argument("--minimum-continuous-pose-hz", type=float, default=5.0)
    parser.add_argument("--maximum-pose-age-sec", type=float, default=1.0)
    parser.add_argument("--maximum-map-age-sec", type=float, default=5.0)
    parser.add_argument(
        "--allow-navigation-terminal1-source",
        action="store_true",
        help=(
            "Reuse a pre-started navigation terminal-1 FAST-LIO/HTTP source; "
            "never start or stop its containers."
        ),
    )
    parser.add_argument(
        "--allow-mapping-sonic-controller",
        action="store_true",
        help=(
            "Permit only an already-running externally operated mapping SONIC/Token "
            "session while reusing navigation_map_nav. This process still publishes no motion."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.host_ip:
        parser.error("--host-ip or DREAM_HOST_IP is required")
    if args.allow_mapping_sonic_controller and (
        not args.allow_navigation_terminal1_source
        or args.map_source_profile != "navigation_map_nav"
    ):
        parser.error(
            "--allow-mapping-sonic-controller requires terminal1 reuse and navigation_map_nav"
        )
    if args.minimum_continuous_pose_hz <= 0:
        parser.error("--minimum-continuous-pose-hz must be positive")
    if args.minimum_continuous_pose_hz > args.minimum_pose_hz:
        parser.error(
            "--minimum-continuous-pose-hz must not exceed --minimum-pose-hz"
        )
    return args


def main() -> int:
    # This supervisor is commonly launched as a background child. Bash may
    # make SIGINT ineffective for such jobs, so treat SIGTERM as the same
    # orderly operator interruption and always execute cleanup().
    def terminate_as_interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate_as_interrupt)
    return TeleopPerceptionSources(parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
