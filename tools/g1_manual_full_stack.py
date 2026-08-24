#!/usr/bin/env python3
"""One-command supervisor for the G1 manual-teleoperation DREAM stack.

This launcher owns perception processes only: RGB-D/odometry relays, LiDAR
mapping export, semantic mapping/Rerun, and optional fine inspection.  It
never starts a locomotion, navigation executor, or velocity publisher.

The DashScope key, when present, is inherited by the fine-inspection child
only.  It is deliberately omitted from command lines, state files, and logs.
"""

from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / (
    "configs/robots/"
    "g1_d435i_remount_20260731_head_pitch_20260801_floor_candidate.yaml"
)
DEFAULT_STATE_DIR = Path("/tmp/g1_dream_manual_stack")
DEFAULT_SESSION_ENV = Path("/tmp/g1_dream_last_run.env")
DEFAULT_SSH_TARGET = "g1-dream"
DEFAULT_CONTROL_DIR = Path("/tmp/g1_dream_control")
RERUN_GRPC_PORT = 9877
RERUN_WEB_PORT = 9876
RGBD_PORT = 56020
ODOM_PORT = 56010
LIDAR_HTTP_PORT = 8766

# These tokens are intentionally specific.  The mapping process legitimately
# writes a "navigation handoff" recommendation, so banning the word
# "navigation" itself would hide the read-only/manual-motion contract.
FORBIDDEN_MOTION_TOKENS = (
    "g1_frontier_velocity_controller",
    "cmd_vel",
    "unitree_go",
    "sport_client",
    "navigation2",
    "s2_nav2",
    "g1_demo_orchestrator",
)


class StackError(RuntimeError):
    """A fail-closed startup or teardown error."""


@dataclass(frozen=True)
class LocalComponent:
    name: str
    argv: tuple[str, ...]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise StackError(f"expected JSON object: {path}")
    return payload


def parse_export_file(path: Path) -> dict[str, str]:
    """Read the simple ``export KEY=%q`` file emitted by the session helper."""

    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not stripped.startswith("export ") or "=" not in stripped:
            raise StackError(f"unsupported session environment line: {line!r}")
        key, value = stripped[len("export ") :].split("=", 1)
        if not key or not key.replace("_", "").isalnum():
            raise StackError(f"invalid session environment key: {key!r}")
        words = shlex.split(value, posix=True)
        if len(words) > 1:
            raise StackError(f"invalid session environment value for {key}")
        result[key] = words[0] if words else ""
    return result


def redact_environment(environment: dict[str, str]) -> dict[str, str]:
    """Return only non-secret metadata suitable for the runtime state file."""

    allowed = (
        "RUN_ID",
        "OUT",
        "REL",
        "G1_HOST_IP",
        "G1_ROBOT_IP",
        "G1_ROBOT_CONFIG",
    )
    return {key: environment[key] for key in allowed if key in environment}


def assert_motion_safe(commands: Iterable[Iterable[str] | str]) -> None:
    rendered_parts: list[str] = []
    for command in commands:
        if isinstance(command, str):
            rendered_parts.append(command)
        else:
            rendered_parts.append(" ".join(str(part) for part in command))
    rendered = "\n".join(rendered_parts).lower()
    violations = [token for token in FORBIDDEN_MOTION_TOKENS if token.lower() in rendered]
    if violations:
        raise StackError(f"motion-capable command rejected: {', '.join(violations)}")


def process_start_ticks(pid: int) -> int | None:
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8").split()
        return int(fields[21])
    except (FileNotFoundError, IndexError, OSError, ValueError):
        return None


def process_matches(record: dict[str, Any]) -> bool:
    try:
        pid = int(record["pid"])
        expected_ticks = int(record["start_ticks"])
    except (KeyError, TypeError, ValueError):
        return False
    return process_start_ticks(pid) == expected_ticks


def tcp_available(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, int(port)))
        except OSError:
            return False
    return True


def udp_available(port: int, host: str = "0.0.0.0") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, int(port)))
        except OSError:
            return False
    return True


def tcp_ready(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=0.5):
            return True
    except OSError:
        return False


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout_sec: float,
    description: str,
    process: subprocess.Popen[bytes] | None = None,
) -> None:
    deadline = time.monotonic() + float(timeout_sec)
    while time.monotonic() < deadline:
        if predicate():
            return
        if process is not None and process.poll() is not None:
            raise StackError(f"{description}: process exited with {process.returncode}")
        time.sleep(0.25)
    raise StackError(f"timed out waiting for {description} ({timeout_sec:.0f}s)")


def terminate_group(record: dict[str, Any], *, grace_sec: float = 8.0) -> None:
    if not process_matches(record):
        return
    pid = int(record["pid"])
    for sig, timeout in ((signal.SIGINT, grace_sec), (signal.SIGTERM, 3.0)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not process_matches(record):
                return
            time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def ssh_base(target: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        target,
    ]


def ssh_interactive_base(target: str) -> list[str]:
    """Return an SSH command that preserves the caller's terminal for sudo.

    ``BatchMode`` still applies to SSH authentication (the configured key must
    work), while ``-tt`` allocates the remote terminal required by ``sudo``.
    The local subprocess deliberately inherits stdin/stdout/stderr.
    """

    return [
        "ssh",
        "-tt",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        target,
    ]


def interactive_terminal_available() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stderr.isatty())
    except (AttributeError, OSError, ValueError):
        return False


REMOTE_COMPONENT_SCRIPT = r"""set -euo pipefail
component="$1"
run_id="$2"
host_ip="$3"
camera_transport="${4:-unknown}"
remote_dir="/tmp/g1_dream_manual_stack/${run_id}"
mkdir -p "$remote_dir"
chmod 700 "$remote_dir"
pidfile="${remote_dir}/${component}.pid"
logfile="${remote_dir}/${component}.log"
if [[ -s "$pidfile" ]]; then
  old_pid="$(cat "$pidfile")"
  if [[ "$old_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_pid" 2>/dev/null; then
    echo "$component already running as PID $old_pid" >&2
    exit 17
  fi
fi
case "$component" in
  odom)
    setsid bash -lc '
      source /opt/ros/humble/setup.bash
      export ROS_DOMAIN_ID=0
      export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
      export ROS_DISABLE_DAEMON=1
      unset ROS_LOCALHOST_ONLY
      exec /usr/bin/python3 /home/dev/g1_odom_udp_sender.py \
        --odom-topic /dog_odom --host "$1" --port 56010 \
        --qos-reliability reliable --max-send-hz 20 --timestamp-mode wall
    ' g1-odom "$host_ip" >"$logfile" 2>&1 < /dev/null &
    ;;
  camera)
    # A failed RealSense launch can leave a short-lived process holding one of
    # the USB2 UVC interfaces. Only clean up our namespaced relay processes;
    # this stack never touches the robot motion controller.
    stale_pids="$(pgrep -f '/home/dev/run_g1_highres_rgbd_relay.sh|/home/dev/g1_rgbd_compressed_sender.py|realsense2_camera_node.*g1_d435i' || true)"
    if [[ -n "$stale_pids" ]]; then
      kill -INT $stale_pids 2>/dev/null || true
      for _ in $(seq 1 30); do
        remaining="$(pgrep -f '/home/dev/run_g1_highres_rgbd_relay.sh|/home/dev/g1_rgbd_compressed_sender.py|realsense2_camera_node.*g1_d435i' || true)"
        [[ -z "$remaining" ]] && break
        sleep 0.1
      done
    fi
    sleep 1
    camera_env=(
      env
      DREAM_HOST_IP="$host_ip" \
      ROS_DOMAIN_ID=0 \
      RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    )
    if [[ "$camera_transport" == "usb2" ]]; then
      camera_env+=(
        RGB_PROFILE=640x480x15
        DEPTH_PROFILE=640x480x15
        REGULAR_WIDTH=640
        REGULAR_HEIGHT=360
        BURST_WIDTH=640
        BURST_HEIGHT=360
      )
    fi
    setsid "${camera_env[@]}" \
      /home/dev/run_g1_highres_rgbd_relay.sh >"$logfile" 2>&1 < /dev/null &
    ;;
  *)
    echo "unsupported remote component: $component" >&2
    exit 2
    ;;
esac
pid="$!"
printf '%s\n' "$pid" >"$pidfile"
sleep 1
kill -0 "$pid"
printf '{"component":"%s","pid":%s,"pidfile":"%s","log":"%s"}\n' \
  "$component" "$pid" "$pidfile" "$logfile"
"""


REMOTE_STOP_SCRIPT = r"""set -euo pipefail
run_id="$1"
remote_dir="/tmp/g1_dream_manual_stack/${run_id}"
for component in camera odom; do
  pidfile="${remote_dir}/${component}.pid"
  [[ -s "$pidfile" ]] || continue
  pid="$(cat "$pidfile")"
  # The wrapper may have exited while one of its children still occupies the
  # original setsid process group.  Test and stop the group, not only the
  # group-leader PID, so failed camera readiness cannot orphan the D435i node.
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 -- "-$pid" 2>/dev/null; then
    kill -INT -- "-$pid" 2>/dev/null || true
    for _ in $(seq 1 40); do
      kill -0 -- "-$pid" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 -- "-$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || true
      sleep 1
    fi
    if kill -0 -- "-$pid" 2>/dev/null; then
      kill -KILL -- "-$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pidfile"
done
"""


class ManualStack:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root = Path(args.root).expanduser().resolve()
        self.state_dir = Path(args.state_dir).expanduser().resolve()
        self.state_path = self.state_dir / "state.json"
        self.lock_path = self.state_dir / "stack.lock"
        self.session_env = Path(args.session_env).expanduser().resolve()
        self.config = Path(args.config).expanduser()
        if not self.config.is_absolute():
            self.config = (self.root / self.config).resolve()
        self.started_local: list[dict[str, Any]] = []
        self.remote_records: list[dict[str, Any]] = []
        self.remote_started = False
        self.lidar_started = False
        self.state: dict[str, Any] = {}

    def _run(
        self,
        argv: list[str],
        *,
        environment: dict[str, str] | None = None,
        timeout: float = 60.0,
        input_text: str | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        assert_motion_safe((argv,))
        if environment is None:
            environment = dict(os.environ)
            environment.pop("DASHSCOPE_API_KEY", None)
        result = subprocess.run(
            argv,
            cwd=self.root,
            env=environment,
            input=input_text,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        if check and result.returncode != 0:
            raise StackError(f"command failed ({result.returncode}): {shlex.join(argv)}\n{result.stdout[-4000:]}")
        return result

    def _run_interactive(
        self,
        argv: list[str],
        *,
        timeout: float = 60.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[Any]:
        """Run a command on the user's terminal without leaking API secrets.

        This is reserved for the remote LiDAR lifecycle script, whose ``sudo``
        prompt must be visible.  No stdio pipe is supplied, so the remote PTY
        is connected directly to the invoking terminal.
        """

        assert_motion_safe((argv,))
        environment = dict(os.environ)
        environment.pop("DASHSCOPE_API_KEY", None)
        result = subprocess.run(
            argv,
            cwd=self.root,
            env=environment,
            timeout=timeout,
            check=False,
        )
        if check and result.returncode != 0:
            raise StackError(
                f"interactive command failed ({result.returncode}): {shlex.join(argv)}; "
                "see the terminal output above"
            )
        return result

    def _write_state(self, status: str, **extra: Any) -> None:
        self.state.update(
            {
                "schema_version": "dream/g1_manual_full_stack/v1",
                "status": status,
                "updated_at": now_iso(),
                "motion_authority": "none_manual_teleoperation_only",
                "local_components": self.started_local,
                "remote_components": self.remote_records,
                "remote_components_started": self.remote_started,
                "lidar_service_started": self.lidar_started,
                **extra,
            }
        )
        atomic_json(self.state_path, self.state)

    def _preflight(self) -> None:
        required = (
            self.root / "tools/prepare_g1_manual_mapping_session.sh",
            self.root / "tools/run_g1_rgbd_receiver.sh",
            self.root / "tools/run_g1_lidar_sync.sh",
            self.root / "tools/run_g1_mapping_demo.sh",
            self.root / "tools/run_g1_fine_inspection_demo.sh",
            self.config,
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise StackError("required file(s) missing:\n" + "\n".join(missing))
        config_text = self.config.read_text(encoding="utf-8")
        if "g1_d435i_remount_20260731" not in self.config.name:
            raise StackError(f"refusing non-remount camera config: {self.config}")
        if "live_no_motion_validated_floor_observable_candidate" not in config_text:
            raise StackError(f"remount validation marker missing: {self.config}")
        if not tcp_available(RGBD_PORT, self.args.host_ip):
            raise StackError(f"required local TCP port is occupied: {self.args.host_ip}:{RGBD_PORT}")
        for port in (RERUN_GRPC_PORT, RERUN_WEB_PORT):
            if not tcp_available(port, self.args.bind_host):
                raise StackError(f"required local TCP port is occupied: {self.args.bind_host}:{port}")
        if not udp_available(ODOM_PORT):
            raise StackError(f"required local UDP port is occupied: {ODOM_PORT}")
        plan = self.plan()
        assert_motion_safe(item["argv"] for item in plan["local_components"])
        assert_motion_safe((REMOTE_COMPONENT_SCRIPT, REMOTE_STOP_SCRIPT))

    def plan(self) -> dict[str, Any]:
        fine_enabled = self.args.fine == "on" or (
            self.args.fine == "auto" and bool(os.environ.get("DASHSCOPE_API_KEY"))
        )
        components = [
            LocalComponent("rgbd_receiver", ("bash", str(self.root / "tools/run_g1_rgbd_receiver.sh"))),
            LocalComponent("lidar_sync", ("bash", str(self.root / "tools/run_g1_lidar_sync.sh"))),
            LocalComponent("mapper_rerun", ("bash", str(self.root / "tools/run_g1_mapping_demo.sh"))),
        ]
        if fine_enabled:
            components.append(
                LocalComponent(
                    "fine_inspection",
                    ("bash", str(self.root / "tools/run_g1_fine_inspection_demo.sh")),
                )
            )
        return {
            "mode": "manual_teleoperation_perception_only",
            "robot_config": str(self.config),
            "ssh_target": self.args.ssh_target,
            "fine_inspection": fine_enabled,
            "local_components": [
                {"name": item.name, "argv": list(item.argv)} for item in components
            ],
            "remote_components": ["odom_sender", "rgbd_keyframe_sender", "lidar_mapping_export"],
            "motion_publishers": [],
            "rerun_url": (
                f"http://127.0.0.1:{RERUN_WEB_PORT}/?url="
                f"rerun%2Bhttp%3A%2F%2F127.0.0.1%3A{RERUN_GRPC_PORT}%2Fproxy"
            ),
            "secret_policy": "DASHSCOPE_API_KEY inherited by child only; never persisted",
        }

    def _prepare_session(self) -> dict[str, str]:
        environment = dict(os.environ)
        environment.pop("DASHSCOPE_API_KEY", None)
        environment.update(
            {
                "DREAM_ROOT": str(self.root),
                "G1_SESSION_ENV": str(self.session_env),
                "G1_ROBOT_CONFIG": str(self.config),
                "G1_HOST_IP": self.args.host_ip,
                "G1_ROBOT_IP": self.args.robot_ip,
            }
        )
        self._run(
            ["bash", str(self.root / "tools/prepare_g1_manual_mapping_session.sh")],
            environment=environment,
            timeout=15,
        )
        session = parse_export_file(self.session_env)
        if Path(session.get("G1_ROBOT_CONFIG", "")).resolve() != self.config:
            raise StackError("session helper did not freeze the requested remount config")
        return session

    def _child_environment(
        self,
        session: dict[str, str],
        *,
        include_api_key: bool = False,
    ) -> dict[str, str]:
        environment = dict(os.environ)
        api_key = environment.pop("DASHSCOPE_API_KEY", None)
        environment.update(session)
        environment["DREAM_ROOT"] = str(self.root)
        environment["G1_SESSION_ENV"] = str(self.session_env)
        environment["G1_ROBOT_CONFIG"] = str(self.config)
        if include_api_key and api_key:
            environment["DASHSCOPE_API_KEY"] = api_key
        return environment

    def _start_local(
        self,
        component: LocalComponent,
        *,
        environment: dict[str, str],
        output_dir: Path,
    ) -> subprocess.Popen[bytes]:
        log_path = output_dir / "runtime" / f"{component.name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("ab", buffering=0)
        try:
            process = subprocess.Popen(
                list(component.argv),
                cwd=self.root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_handle.close()
        ticks = process_start_ticks(process.pid)
        if ticks is None:
            raise StackError(f"{component.name} did not start")
        record = {
            "name": component.name,
            "pid": process.pid,
            "pgid": process.pid,
            "start_ticks": ticks,
            "log": str(log_path),
        }
        self.started_local.append(record)
        self._write_state("starting")
        return process

    def _start_remote_component(
        self,
        name: str,
        run_id: str,
        *,
        camera_transport: str = "unknown",
    ) -> dict[str, Any]:
        argv = ssh_base(self.args.ssh_target) + [
            "bash",
            "-s",
            "--",
            name,
            run_id,
            self.args.host_ip,
            camera_transport,
        ]
        result = self._run(argv, input_text=REMOTE_COMPONENT_SCRIPT, timeout=15)
        try:
            payload = json.loads(result.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise StackError(f"invalid remote {name} start response: {result.stdout[-2000:]}") from exc
        if not isinstance(payload, dict) or not payload.get("pid"):
            raise StackError(f"remote {name} did not report a PID")
        payload["name"] = name
        payload["camera_transport"] = camera_transport if name == "camera" else None
        self.remote_records.append(payload)
        self.remote_started = True
        self._write_state("starting")
        return payload

    def _lidar_http_ready(self) -> bool:
        url = f"http://{self.args.robot_ip}:{LIDAR_HTTP_PORT}/lidar_nav_map_latest.json"
        try:
            with urllib.request.urlopen(url, timeout=1.5) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return bool(
                isinstance(payload, dict)
                and payload.get("ok")
                and payload.get("width")
                and payload.get("height")
            )
        except (OSError, ValueError, json.JSONDecodeError, urllib.error.URLError):
            return False

    def _lidar_manual_command(self, action: str) -> str:
        target = shlex.quote(str(self.args.ssh_target))
        remote = shlex.quote(f"/home/dev/g1_lidar_mapping_docker.sh {action}")
        return f"ssh -tt {target} {remote}"

    def _wait_for_lidar_state(self, expected_ready: bool, timeout_sec: float) -> bool:
        deadline = time.monotonic() + float(timeout_sec)
        while time.monotonic() < deadline:
            if self._lidar_http_ready() is bool(expected_ready):
                return True
            time.sleep(0.25)
        return self._lidar_http_ready() is bool(expected_ready)

    def _rollback_lidar_start(self) -> tuple[bool, str]:
        """Best-effort cleanup of a service partially created by this start."""

        argv = ssh_interactive_base(self.args.ssh_target) + [
            "/home/dev/g1_lidar_mapping_docker.sh",
            "stop",
        ]
        try:
            result = self._run_interactive(argv, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, str(exc)
        if result.returncode != 0:
            return False, f"remote stop exited with {result.returncode}"
        if not self._wait_for_lidar_state(False, 10):
            return False, "LiDAR HTTP endpoint remained reachable after rollback"
        return True, "partial LiDAR startup was rolled back"

    def _ensure_lidar(self) -> None:
        if self._lidar_http_ready():
            self.lidar_started = False
            self.state["lidar_service_mode"] = "reused_existing_healthy_service"
            self._write_state("starting")
            return

        manual_command = self._lidar_manual_command("start")
        if not interactive_terminal_available():
            self.lidar_started = False
            self.state["lidar_service_mode"] = "unavailable_no_interactive_terminal"
            self._write_state("starting")
            raise StackError(
                "LiDAR HTTP service is unavailable and remote startup requires an "
                "interactive sudo terminal. Run this once in a host terminal, then retry:\n"
                f"  {manual_command}"
            )

        # The endpoint was unhealthy before this call.  Any service created by
        # the following successful command is therefore owned by this stack.
        self.lidar_started = True
        self.state["lidar_service_mode"] = "interactive_startup_in_progress"
        self._write_state("starting")
        try:
            result = self._run_interactive(
                ssh_interactive_base(self.args.ssh_target)
                + ["/home/dev/g1_lidar_mapping_docker.sh", "start"],
                timeout=float(self.args.lidar_start_timeout),
                check=False,
            )
            if result.returncode != 0:
                # A second operator may have started the service during the
                # prompt.  In that race it is healthy but not ours to stop.
                if self._lidar_http_ready():
                    self.lidar_started = False
                    self.state["lidar_service_mode"] = "reused_service_started_concurrently"
                    self._write_state("starting")
                    return
                raise StackError(f"remote LiDAR start exited with {result.returncode}")
            if not self._wait_for_lidar_state(True, 30):
                raise StackError(
                    f"remote start returned success but HTTP port {LIDAR_HTTP_PORT} "
                    "did not become healthy"
                )
        except (StackError, OSError, subprocess.TimeoutExpired) as exc:
            rolled_back, rollback_message = self._rollback_lidar_start()
            self.lidar_started = not rolled_back
            self.state["lidar_service_mode"] = (
                "interactive_start_failed_rolled_back"
                if rolled_back
                else "interactive_start_failed_cleanup_required"
            )
            self.state["lidar_start_rollback"] = rollback_message
            self._write_state("starting")
            raise StackError(
                f"LiDAR interactive startup failed: {exc}. {rollback_message}.\n"
                "You can retry the full launcher; for manual recovery use:\n"
                f"  {manual_command}"
            ) from exc
        self.state["lidar_service_mode"] = "started_and_owned_by_this_stack"
        self._write_state("starting")

    def _detect_camera_transport(self) -> dict[str, str]:
        probe = """set -o pipefail
printf '%s\n' __REALSENSE__
if command -v rs-enumerate-devices >/dev/null 2>&1; then
  rs-enumerate-devices -s 2>/dev/null || true
fi
printf '%s\n' __USB_TOPOLOGY__
lsusb -t 2>/dev/null || true
"""
        result = self._run(
            ssh_base(self.args.ssh_target) + ["bash", "-s"],
            input_text=probe,
            timeout=12,
        )
        lowered = result.stdout.lower()
        realsense, _, topology = lowered.partition("__usb_topology__")
        if "usb type descriptor" in realsense and any(
            marker in realsense for marker in (": 2.", ":2.")
        ):
            return {
                "transport": "usb2",
                "profile": "RGB/Depth 640x480x15; regular/burst 640x360",
                "reason": "RealSense reports a USB 2.x transport",
            }
        if "usb type descriptor" in realsense and any(
            marker in realsense for marker in (": 3.", ":3.")
        ):
            return {
                "transport": "usb3",
                "profile": "relay defaults (1280x720 RGB, 848x480 depth)",
                "reason": "RealSense reports a USB 3.x transport",
            }
        if "driver=uvcvideo" in topology and "480m" in topology:
            return {
                "transport": "usb2",
                "profile": "RGB/Depth 640x480x15; regular/burst 640x360",
                "reason": "uvcvideo topology detected at USB2 480M",
            }
        if "driver=uvcvideo" in topology and any(
            speed in topology for speed in ("5000m", "10000m", "20000m")
        ):
            return {
                "transport": "usb3",
                "profile": "relay defaults (1280x720 RGB, 848x480 depth)",
                "reason": "uvcvideo topology detected at SuperSpeed",
            }
        # A conservative fallback is preferable to repeatedly disconnecting
        # the current camera hub with a high-bandwidth profile.
        return {
            "transport": "usb2",
            "profile": "RGB/Depth 640x480x15; regular/burst 640x360",
            "reason": "USB speed was not identifiable; conservative fail-safe profile",
        }

    def start(self) -> dict[str, Any]:
        self._preflight()
        fine_enabled = self.plan()["fine_inspection"]
        if self.args.fine == "on" and not os.environ.get("DASHSCOPE_API_KEY"):
            raise StackError(
                "fine inspection was requested but DASHSCOPE_API_KEY is absent; "
                "export it in this terminal or use --fine off"
            )
        session = self._prepare_session()
        output_dir = Path(session["OUT"]).resolve()
        run_id = session["RUN_ID"]
        environment = self._child_environment(session)
        camera_transport = self._detect_camera_transport()
        self.state = {
            "created_at": now_iso(),
            "launcher_pid": os.getpid(),
            "session": redact_environment(environment),
            "fine_inspection_enabled": fine_enabled,
            "camera_transport": camera_transport,
            "rerun_url": self.plan()["rerun_url"],
        }
        self._write_state("starting")

        try:
            # Resolve the only potentially interactive prerequisite first.
            # This avoids starting camera/relay processes and then tearing them
            # back down merely because the remote LiDAR service needs sudo.
            self._ensure_lidar()
            wait_until(
                self._lidar_http_ready,
                timeout_sec=30,
                description="G1 LiDAR HTTP map",
            )

            receiver = self._start_local(
                LocalComponent(
                    "rgbd_receiver",
                    ("bash", str(self.root / "tools/run_g1_rgbd_receiver.sh")),
                ),
                environment=environment,
                output_dir=output_dir,
            )
            wait_until(
                lambda: tcp_ready(RGBD_PORT, self.args.host_ip),
                timeout_sec=20,
                description=f"RGB-D receiver on {self.args.host_ip}:{RGBD_PORT}",
                process=receiver,
            )

            self._start_remote_component("odom", run_id)
            self._start_remote_component(
                "camera",
                run_id,
                camera_transport=camera_transport["transport"],
            )
            wait_until(
                lambda: (output_dir / "relay_latest.json").is_file(),
                timeout_sec=float(self.args.camera_ready_timeout),
                description="first compressed RGB-D keyframe",
                process=receiver,
            )

            lidar_sync = self._start_local(
                LocalComponent(
                    "lidar_sync",
                    ("bash", str(self.root / "tools/run_g1_lidar_sync.sh")),
                ),
                environment=environment,
                output_dir=output_dir,
            )
            wait_until(
                lambda: (output_dir / "lidar_nav_map_latest.json").is_file()
                and (output_dir / "lidar_nav_map_latest.pgm").is_file(),
                timeout_sec=20,
                description="host LiDAR 2D-map mirror",
                process=lidar_sync,
            )

            mapper = self._start_local(
                LocalComponent(
                    "mapper_rerun",
                    ("bash", str(self.root / "tools/run_g1_mapping_demo.sh")),
                ),
                environment=environment,
                output_dir=output_dir,
            )

            def mapper_ready() -> bool:
                control = DEFAULT_CONTROL_DIR / "current_run.json"
                if not (tcp_ready(RERUN_GRPC_PORT) and tcp_ready(RERUN_WEB_PORT) and control.is_file()):
                    return False
                try:
                    return Path(read_json(control).get("output_dir", "")).resolve() == output_dir
                except (OSError, ValueError, StackError):
                    return False

            wait_until(
                mapper_ready,
                timeout_sec=float(self.args.mapper_ready_timeout),
                description="semantic mapper and Rerun",
                process=mapper,
            )

            if fine_enabled:
                fine_environment = self._child_environment(
                    session,
                    include_api_key=True,
                )
                fine = self._start_local(
                    LocalComponent(
                        "fine_inspection",
                        ("bash", str(self.root / "tools/run_g1_fine_inspection_demo.sh")),
                    ),
                    environment=fine_environment,
                    output_dir=output_dir,
                )
                wait_until(
                    lambda: (output_dir / "fine_grained_inspection_status.json").is_file(),
                    timeout_sec=30,
                    description="fine-inspection worker",
                    process=fine,
                )

            self._write_state("running", started_at=now_iso())
            return self.state
        except BaseException:
            self.cleanup_partial()
            raise

    def _remote_stop(self, run_id: str) -> str:
        result = self._run(
            ssh_base(self.args.ssh_target) + ["bash", "-s", "--", run_id],
            input_text=REMOTE_STOP_SCRIPT,
            timeout=20,
            check=False,
        )
        return result.stdout.strip()

    def _lidar_stop(self) -> str:
        if interactive_terminal_available():
            argv = ssh_interactive_base(self.args.ssh_target) + [
                "/home/dev/g1_lidar_mapping_docker.sh",
                "stop",
            ]
            result = self._run_interactive(argv, timeout=30, check=False)
            return "" if result.returncode == 0 else f"remote stop exited with {result.returncode}"
        argv = ssh_base(self.args.ssh_target) + [
            "/home/dev/g1_lidar_mapping_docker.sh",
            "stop",
        ]
        result = self._run(argv, timeout=30, check=False)
        if result.returncode == 0:
            return result.stdout.strip()
        return (
            f"remote stop exited with {result.returncode}; run in a host terminal: "
            f"{self._lidar_manual_command('stop')}"
        )

    def cleanup_partial(self) -> None:
        errors: list[str] = []
        # Ask the mapper to finalize before terminating the remaining process
        # groups.  This file does not publish motion.
        try:
            DEFAULT_CONTROL_DIR.mkdir(parents=True, exist_ok=True)
            (DEFAULT_CONTROL_DIR / "STOP").write_text(now_iso() + "\n", encoding="utf-8")
        except OSError as exc:
            errors.append(f"mapper stop marker: {exc}")
        for record in reversed(self.started_local):
            try:
                terminate_group(record, grace_sec=12.0 if record.get("name") == "mapper_rerun" else 5.0)
            except OSError as exc:
                errors.append(f"{record.get('name')}: {exc}")
        run_id = str((self.state.get("session") or {}).get("RUN_ID") or "")
        if self.remote_started and run_id:
            try:
                output = self._remote_stop(run_id)
                if output:
                    errors.append(f"remote stop output: {output}")
            except Exception as exc:  # cleanup must continue through an offline robot
                errors.append(f"remote relay cleanup: {exc}")
        if self.lidar_started:
            try:
                output = self._lidar_stop()
                if output:
                    errors.append(f"LiDAR stop output: {output}")
            except Exception as exc:
                errors.append(f"LiDAR cleanup: {exc}")
        if self.state:
            self._write_state("failed_cleaned", cleanup_messages=errors)

    def stop(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {"status": "not_running", "message": f"no state file at {self.state_path}"}
        state = read_json(self.state_path)
        self.state = state
        self.started_local = [
            item for item in state.get("local_components", []) if isinstance(item, dict)
        ]
        run_id = str((state.get("session") or {}).get("RUN_ID") or "")
        errors: list[str] = []

        try:
            DEFAULT_CONTROL_DIR.mkdir(parents=True, exist_ok=True)
            (DEFAULT_CONTROL_DIR / "STOP").write_text(now_iso() + "\n", encoding="utf-8")
        except OSError as exc:
            errors.append(f"mapper stop marker: {exc}")

        # Fine inspection is stopped first.  The mapper gets a longer grace
        # period to write its final map/graph, then relay/sync processes end.
        priority = {"fine_inspection": 0, "mapper_rerun": 1, "lidar_sync": 2, "rgbd_receiver": 3}
        for record in sorted(
            self.started_local,
            key=lambda item: priority.get(str(item.get("name")), 10),
        ):
            try:
                grace = 20.0 if record.get("name") == "mapper_rerun" else 5.0
                terminate_group(record, grace_sec=grace)
            except OSError as exc:
                errors.append(f"{record.get('name')}: {exc}")

        if run_id:
            try:
                output = self._remote_stop(run_id)
                if output:
                    errors.append(f"remote stop output: {output}")
            except Exception as exc:
                errors.append(f"remote relay cleanup: {exc}")
        if bool(state.get("lidar_service_started")):
            try:
                output = self._lidar_stop()
                if output:
                    errors.append(f"LiDAR stop output: {output}")
            except Exception as exc:
                errors.append(f"LiDAR cleanup: {exc}")

        stopped_at = now_iso()
        state.update(
            {
                "status": "stopped" if not errors else "stopped_with_warnings",
                "stopped_at": stopped_at,
                "updated_at": stopped_at,
                "stop_messages": errors,
            }
        )
        atomic_json(self.state_path, state)
        out_raw = str((state.get("session") or {}).get("OUT") or "")
        if out_raw:
            atomic_json(Path(out_raw) / "runtime" / "full_stack_final_state.json", state)
        return state

    def status(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {"status": "not_running", "state_file": str(self.state_path)}
        state = read_json(self.state_path)
        components: list[dict[str, Any]] = []
        for record in state.get("local_components", []):
            if isinstance(record, dict):
                components.append(
                    {
                        "name": record.get("name"),
                        "pid": record.get("pid"),
                        "alive": process_matches(record),
                        "log": record.get("log"),
                    }
                )
        return {
            "status": state.get("status"),
            "run_id": (state.get("session") or {}).get("RUN_ID"),
            "output_dir": (state.get("session") or {}).get("OUT"),
            "robot_config": (state.get("session") or {}).get("G1_ROBOT_CONFIG"),
            "fine_inspection_enabled": state.get("fine_inspection_enabled"),
            "camera_transport": state.get("camera_transport"),
            "lidar_service_mode": state.get("lidar_service_mode"),
            "rerun_url": state.get("rerun_url"),
            "motion_authority": state.get("motion_authority"),
            "local_components": components,
            "remote_components": state.get("remote_components") or [],
            "state_file": str(self.state_path),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "status", "dry-run"))
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    parser.add_argument("--session-env", default=str(DEFAULT_SESSION_ENV))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--ssh-target", default=DEFAULT_SSH_TARGET)
    parser.add_argument("--host-ip", default="192.168.0.185")
    parser.add_argument("--robot-ip", default="192.168.0.240")
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--fine", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--camera-ready-timeout", type=float, default=120.0)
    parser.add_argument("--lidar-start-timeout", type=float, default=90.0)
    parser.add_argument("--mapper-ready-timeout", type=float, default=180.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if (
        args.action == "start"
        and args.fine == "on"
        and not os.environ.get("DASHSCOPE_API_KEY")
        and sys.stdin.isatty()
    ):
        api_key = getpass.getpass("DashScope API key (仅保存在细检子进程环境): ")
        if api_key:
            os.environ["DASHSCOPE_API_KEY"] = api_key
    stack = ManualStack(args)
    stack.state_dir.mkdir(parents=True, exist_ok=True)
    stack.lock_path.touch(mode=0o600, exist_ok=True)
    with stack.lock_path.open("r+") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("[g1-stack] another start/stop action is still running", file=sys.stderr)
            return 3
        try:
            if args.action == "dry-run":
                stack._preflight()
                print(json.dumps(stack.plan(), indent=2, ensure_ascii=False))
                return 0
            if args.action == "start":
                if stack.state_path.is_file():
                    existing = read_json(stack.state_path)
                    if existing.get("status") in {"starting", "running"} and any(
                        process_matches(record)
                        for record in existing.get("local_components", [])
                        if isinstance(record, dict)
                    ):
                        raise StackError(
                            "a G1 manual stack is already active; run stop before starting a new session"
                        )
                state = stack.start()
                print(json.dumps(stack.status(), indent=2, ensure_ascii=False))
                print(f"[g1-stack] Rerun: {state['rerun_url']}")
                print("[g1-stack] perception is running; robot motion remains manual")
                return 0
            if args.action == "stop":
                print(json.dumps(stack.stop(), indent=2, ensure_ascii=False))
                return 0
            print(json.dumps(stack.status(), indent=2, ensure_ascii=False))
            return 0
        except (StackError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
            print(f"[g1-stack] ERROR: {exc}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
