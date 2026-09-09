#!/usr/bin/env python3
"""Orchestrate the real-motion G1 navigation chain across workstation and NX.

The launcher starts navigation terminals 1/2/3/4, keeps the operator console
authoritative for E-stop/arm, and starts DREAM's high-level active goal bridge.
Autonomous goals remain blocked until a parent full-stack launcher creates the
dispatch-enable file.  Shutdown requests E-stop/cancel before stopping Token,
SONIC, the planner/operator console, and NX perception in that order.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from g1_navigation_two_host_shadow import (  # noqa: E402
    DEFAULT_REMOTE_ROOT,
    ManagedProcess,
    OrchestrationError,
    TwoHostShadowOrchestrator,
    read_json,
    shell_join,
)


TOKEN_READY_REMOTE = "/tmp/sonic_token_navigation_real_ready_{uid}"
REAL_CONTROL_ACK = "PHYSICAL_ESTOP_READY"
DIRECTION_ATTESTATION = "DIRECTION_OK_ESTOP_LOCKED"
DEFAULT_NAV_PYTHON = "/home/lgj_4090/miniforge3/envs/groot_g1/bin/python"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-sec", type=float, default=2400.0)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--nav-host", default="192.168.0.194")
    parser.add_argument("--nav-user", default="lgj_4090")
    parser.add_argument("--nav-ssh-key", default="/home/fq/.ssh/id_ed25519")
    parser.add_argument("--nx-host", default="192.168.0.240")
    parser.add_argument("--nx-user", default="dev")
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--nav-python", default=DEFAULT_NAV_PYTHON)
    parser.add_argument("--map-session-id", required=True)
    parser.add_argument("--handoff-manifest", default="")
    parser.add_argument("--inspection-hold-file", default="")
    parser.add_argument(
        "--no-require-inspection-hold-handshake",
        action="store_true",
    )
    parser.add_argument("--dispatch-enable-file", required=True)
    parser.add_argument("--real-control-ack", default="")
    parser.add_argument("--terminal1-ready-timeout-sec", type=float, default=240.0)
    parser.add_argument(
        "--bridge-ready-timeout-sec",
        dest="shadow_ready_timeout_sec",
        type=float,
        default=120.0,
    )
    parser.add_argument("--terminal3-ready-timeout-sec", type=float, default=30.0)
    parser.add_argument("--terminal4-ready-timeout-sec", type=float, default=180.0)
    parser.add_argument("--token-pose-ready-timeout-sec", type=float, default=600.0)
    parser.add_argument("--direction-validation-timeout-sec", type=float, default=900.0)
    parser.add_argument("--direction-validation-record", default="")
    parser.add_argument("--data-loss-grace-sec", type=float, default=3.0)
    parser.add_argument("--goal-timeout-sec", type=float, default=240.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


class TwoHostActiveOrchestrator(TwoHostShadowOrchestrator):
    def __init__(self, args: argparse.Namespace) -> None:
        if not args.output_dir:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            args.output_dir = str(
                ROOT / "debug" / f"g1_navigation_two_host_active_{stamp}"
            )
        super().__init__(args)
        self.shadow_dir = self.output_dir / "active_bridge"
        self.control_dir = self.output_dir / "control"
        self.controller_ready_file = self.control_dir / "TOKEN_POSE_READY.json"
        self.dispatch_enable_file = (
            Path(args.dispatch_enable_file).expanduser().resolve()
        )
        self.runtime_status_path = self.output_dir / "runtime_status.json"
        self.direction_record_path = self.output_dir / "direction_validation.json"
        self.remote_terminal3_log = f"{self.remote_run_dir}/terminal3.log"
        self.terminal3: ManagedProcess | None = None
        self.terminal4: ManagedProcess | None = None
        self.direction_validation: dict[str, Any] = {}
        self.shutdown_faults: list[str] = []
        self._phase = "not_started"

    def _write_runtime_status(self, phase: str, **fields: Any) -> None:
        self._phase = phase
        if not self.output_dir.exists():
            return
        payload = {
            "schema_version": "g1_navigation_two_host_active_runtime/v1",
            "phase": phase,
            "wall_time": time.time(),
            "motion_capable": True,
            "dispatch_enable_file": str(self.dispatch_enable_file),
            "controller_ready_file": str(self.controller_ready_file),
            **fields,
        }
        temporary = self.runtime_status_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.runtime_status_path)
        self.event("phase_changed", phase=phase, **fields)

    def _local_terminal_command(
        self,
        title: str,
        command: list[str],
        *,
        banner: str = "",
    ) -> list[str]:
        prefix = ["gnome-terminal", "--wait", f"--title={title}", "--"]
        if not banner:
            return [*prefix, *command]
        return [
            *prefix,
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            'printf "%s\\n\\n" "$1"; shift; exec "$@"',
            "g1-navigation-terminal",
            banner,
            *command,
        ]

    def preflight_checks(self) -> None:
        if not self.args.dry_run and self.args.real_control_ack != REAL_CONTROL_ACK:
            raise OrchestrationError(
                "real motion acknowledgement missing; set "
                f"SONIC_REAL_CONTROL_ACK={REAL_CONTROL_ACK} only after the physical "
                "E-stop operator, fall protection, and clear area are ready"
            )
        if not self.args.map_session_id.strip():
            raise OrchestrationError("map-session-id must not be empty")
        if self.dispatch_enable_file.exists() and not self.args.dry_run:
            raise OrchestrationError(
                f"dispatch gate already exists before startup: {self.dispatch_enable_file}"
            )
        if not (ROOT / "tools" / "run_g1_navigation_active.sh").is_file():
            raise OrchestrationError("local active navigation launcher is missing")
        if not self.args.dry_run and not os.environ.get("DISPLAY"):
            raise OrchestrationError(
                "DISPLAY is unavailable; terminals 1 and 3 require separate visible windows"
            )
        if not self.args.dry_run and not self.args.direction_validation_record:
            if not sys.stdin.isatty():
                raise OrchestrationError(
                    "interactive direction validation requires a local TTY"
                )
        super().preflight_checks()
        remote_probe = "\n".join(
            (
                "set -e",
                f"cd {shlex.quote(self.args.remote_root)}",
                "test -x g1pilot_ros/scripts/run_token_navigation_adapter.sh",
                "test -x g1pilot_ros/scripts/run_nx_sonic_navigation.sh",
                "test -x g1pilot_ros/scripts/real_navigation_estop.sh",
                "bash -n g1pilot_ros/scripts/run_token_navigation_adapter.sh",
                "bash -n g1pilot_ros/scripts/run_nx_sonic_navigation.sh",
                "bash -n g1pilot_ros/scripts/real_navigation_estop.sh",
                f"test -x {shlex.quote(self.args.nav_python)}",
                "set +u",
                "source /opt/ros/humble/setup.bash",
                "set -u",
                f"{shlex.quote(self.args.nav_python)} - <<'PY'",
                "from pathlib import Path",
                "import numpy, rclpy, zmq",
                "from gear_sonic.navigation.token_remote import load_clips",
                "dataset = Path('gear_sonic/data/pose_primitives/derived/sonic_v1_1_motion_control_v3')",
                "clips = load_clips(dataset)",
                "assert clips, 'SONIC token dataset is empty'",
                "print('token_python_ready=' + str(len(clips)))",
                "PY",
                "python3 - <<'PY'",
                "import hashlib",
                "from pathlib import Path",
                "paths = [",
                " Path('g1pilot_ros/scripts/run_nx_perception.sh'),",
                " Path('g1pilot_ros/scripts/run_sonic_rviz.sh'),",
                " Path('g1pilot_ros/scripts/cleanup_navigation_runtime.sh'),",
                " Path('g1pilot_ros/scripts/run_token_navigation_adapter.sh'),",
                " Path('g1pilot_ros/scripts/run_nx_sonic_navigation.sh'),",
                " Path('g1pilot_ros/scripts/real_navigation_estop.sh'),",
                " Path('g1pilot_ros/launch/navigation_sonic.launch.py'),",
                " Path('g1pilot_ros/g1pilot/navigation/dijkstra_planner.py'),",
                " Path('g1pilot_ros/g1pilot/navigation/nav2point.py'),",
                " Path('g1pilot_ros/g1pilot/navigation/turn_execution_gate.py'),",
                " Path('g1pilot_ros/g1pilot/operator_console.py'),",
                " Path('gear_sonic/navigation/token_remote.py'),",
                " Path('gear_sonic/scripts/sonic_token_navigation_controller.py'),",
                " Path('scripts/check_source_sync.py'),",
                "]",
                "digest = hashlib.sha256()",
                "for path in paths:",
                "    digest.update(str(path).encode()); digest.update(b'\\0')",
                "    digest.update(path.read_bytes()); digest.update(b'\\0')",
                "print('runtime_sha256=' + digest.hexdigest())",
                "PY",
            )
        )
        active_probe = self.capture(
            self.ssh_command(self._remote_bash(remote_probe))
        )
        runtime_hash = next(
            (
                line.split("=", 1)[1].strip()
                for line in active_probe.stdout.splitlines()
                if line.startswith("runtime_sha256=")
            ),
            "",
        )
        if not re.fullmatch(r"[0-9a-f]{64}", runtime_hash):
            raise OrchestrationError("could not fingerprint the remote navigation runtime")
        if not self.args.dry_run:
            terminal_probe = subprocess.run(
                ["gnome-terminal", "--help"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if terminal_probe.returncode != 0:
                raise OrchestrationError("gnome-terminal is unavailable")
        self.preflight.update(
            {
                "real_control_ack": (
                    self.args.real_control_ack if not self.args.dry_run else None
                ),
                "real_control_ack_not_required_for_dry_run": self.args.dry_run,
                "map_session_id": self.args.map_session_id,
                "dispatch_gate_initially_absent": not self.dispatch_enable_file.exists(),
                "separate_interactive_terminals": True,
                "remote_navigation_commit": next(
                    (
                        line
                        for line in self.preflight.get("remote_probe_lines", [])
                        if re.fullmatch(r"[0-9a-f]{40}", str(line))
                    ),
                    "",
                ),
                "remote_navigation_runtime_sha256": runtime_hash,
                "remote_nav_python": self.args.nav_python,
                "remote_nav_python_ready": any(
                    line.startswith("token_python_ready=")
                    for line in active_probe.stdout.splitlines()
                ),
            }
        )

    def start_terminal1(self) -> None:
        ssh = self.ssh_command(
            self.terminal1_remote_command(), tty=True, forward_agent=True
        )
        command = self._local_terminal_command(
            "G1 导航终端 1 · NX 感知",
            ssh,
            banner=(
                "若主命令终端显示 [sudo] password for dev，"
                "请在本窗口盲输 NX dev 的 sudo 密码并按 Enter；"
                "输入时不显示字符。"
            ),
        )
        print(
            "[two-host-active] 已打开终端 1 窗口；若提示，请在该窗口输入一次 NX sudo 密码。",
            flush=True,
        )
        self.event("terminal1_starting", command=shell_join(command))
        process = subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        self.terminal1 = ManagedProcess("terminal1", process)
        self.started_components.append("navigation_terminal_1_nx_perception")
        deadline = time.monotonic() + self.args.terminal1_ready_timeout_sec
        status_command = self._remote_bash(
            "\n".join(
                (
                    f"log={shlex.quote(self.remote_terminal1_log)}",
                    'if [[ ! -f "$log" ]]; then exit 0; fi',
                    "if grep -Fq '[NX perception] fresh odom/cloud/map verified; NAVIGATION perception RUNNING.' \"$log\"; then",
                    "  echo __G1_TERMINAL1_READY__",
                    "elif grep -Fq '[sudo] password for' \"$log\" && ! grep -Fq 'NAMES                STATUS' \"$log\"; then",
                    "  echo '[NX sudo stage] interactive input hidden; use terminal 1'",
                    "else",
                    '  tail -n 1 "$log"',
                    "fi",
                )
            )
        )
        last_progress = ""
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise OrchestrationError(
                    f"terminal 1 exited before readiness (rc={process.returncode}):\n"
                    + self.remote_terminal1_tail()
                )
            status = self.capture(
                self.ssh_command(status_command), timeout=12.0, check=False
            )
            progress = status.stdout.strip()
            if "__G1_TERMINAL1_READY__" in progress:
                print("[two-host-active] 终端 1 数据连续性门禁通过。", flush=True)
                self.event("terminal1_ready")
                return
            if progress and progress != last_progress:
                last_progress = progress
                print(f"[two-host-active][terminal1] {progress}", flush=True)
            time.sleep(1.0)
        raise OrchestrationError(
            "terminal 1 readiness timeout:\n" + self.remote_terminal1_tail()
        )

    def start_active_bridge(self) -> None:
        command = ["bash", str(ROOT / "tools" / "run_g1_navigation_active.sh")]
        environment = os.environ.copy()
        environment.update(
            {
                "DURATION_SEC": str(self.args.duration_sec),
                "OUTPUT_DIR": str(self.shadow_dir),
                "MAP_SESSION_ID": self.args.map_session_id,
                "HANDOFF_MANIFEST": self.args.handoff_manifest,
                "INSPECTION_HOLD_FILE": self.args.inspection_hold_file,
                "REQUIRE_INSPECTION_HOLD_HANDSHAKE": (
                    "0" if self.args.no_require_inspection_hold_handshake else "1"
                ),
                "DISPATCH_ENABLE_FILE": str(self.dispatch_enable_file),
                "CONTROLLER_READY_FILE": str(self.controller_ready_file),
                "GOAL_TIMEOUT_SEC": str(self.args.goal_timeout_sec),
            }
        )
        log_path = self.output_dir / "active_bridge.log"
        handle = log_path.open("wb")
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        self.shadow = ManagedProcess("active_bridge", process, handle)
        self.started_components.append("local_dream_active_goal_bridge")
        self.event("active_bridge_starting", command=shell_join(command), log=str(log_path))

    def wait_for_bridge_bootstrap(self) -> dict[str, Any]:
        assert self.shadow is not None
        summary_path = self.shadow_dir / "summary.json"
        deadline = time.monotonic() + self.args.shadow_ready_timeout_sec
        last_reasons: list[str] = []
        while time.monotonic() < deadline:
            if self.shadow.poll() is not None:
                log_path = self.output_dir / "active_bridge.log"
                tail = "\n".join(
                    log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
                ) if log_path.is_file() else ""
                raise OrchestrationError(
                    f"active bridge exited before bootstrap (rc={self.shadow.poll()}):\n{tail}"
                )
            summary = read_json(summary_path)
            readiness = summary.get("readiness", {}) if summary else {}
            if isinstance(readiness, dict):
                last_reasons = list(readiness.get("bootstrap_reasons") or [])
                if (
                    readiness.get("bootstrap_ok") is True
                    and readiness.get("startup_locked") is True
                    and int(readiness.get("nonzero_cmd_vel_while_locked_count") or 0) == 0
                ):
                    print(
                        "[two-host-active] 主动桥启动门禁通过；仍为急停锁定且自主派发关闭。",
                        flush=True,
                    )
                    self.event("active_bridge_bootstrap_ready", readiness=readiness)
                    return summary
            time.sleep(0.5)
        raise OrchestrationError(
            "active bridge bootstrap timeout: " + ",".join(last_reasons)
        )

    def terminal3_remote_command(self) -> str:
        script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"cd {shlex.quote(self.args.remote_root)}",
                f"export NX_HOST={shlex.quote(self.args.nx_host)}",
                f"export WORKSTATION_HOST={shlex.quote(self.args.nav_host)}",
                f"export NAV_PYTHON={shlex.quote(self.args.nav_python)}",
                "export ROS_DOMAIN_ID=50",
                f"export SONIC_REAL_CONTROL_ACK={REAL_CONTROL_ACK}",
                f"mkdir -p {shlex.quote(self.remote_run_dir)}",
                "bash g1pilot_ros/scripts/run_token_navigation_adapter.sh start "
                f"2>&1 | tee {shlex.quote(self.remote_terminal3_log)}",
            )
        )
        return self._remote_bash(script)

    def remote_terminal3_tail(self, lines: int = 100) -> str:
        result = self.capture(
            self.ssh_command(
                f"tail -n {max(1, int(lines))} "
                f"{shlex.quote(self.remote_terminal3_log)} 2>/dev/null || true"
            ),
            timeout=15.0,
            check=False,
        )
        return result.stdout.strip()

    @staticmethod
    def _redact_terminal1_interactive_input(path: Path) -> int:
        if not path.is_file():
            return 0
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        redacting = False
        removed = 0
        sanitized: list[str] = []
        for line in lines:
            if "[sudo] password for" in line:
                redacting = True
                sanitized.append(
                    "[sudo] password prompt [interactive input redacted]"
                )
                continue
            if redacting:
                if line.startswith("NAMES"):
                    redacting = False
                    sanitized.append(line)
                else:
                    removed += 1
                continue
            sanitized.append(line)
        temporary = path.with_suffix(path.suffix + ".redacting")
        temporary.write_text("\n".join(sanitized) + "\n", encoding="utf-8")
        os.replace(temporary, path)
        return removed

    def fetch_terminal1_log(self) -> None:
        super().fetch_terminal1_log()
        terminal1_path = self.output_dir / "terminal1.log"
        removed = self._redact_terminal1_interactive_input(terminal1_path)
        self.event(
            "terminal1_log_sanitized",
            path=str(terminal1_path),
            interactive_lines_removed=removed,
        )

        terminal3_path = self.output_dir / "terminal3.log"
        terminal3_source = f"{self.nav_target}:{self.remote_terminal3_log}"
        terminal3_copy = self.capture(
            [
                "scp",
                "-i",
                str(Path(self.args.nav_ssh_key).expanduser()),
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                terminal3_source,
                str(terminal3_path),
            ],
            timeout=30.0,
            check=False,
        )
        self.event(
            "terminal3_log_fetch_finished",
            returncode=terminal3_copy.returncode,
            path=str(terminal3_path),
        )

        expected_prefix = "/tmp/g1_dream_two_host_"
        if not self.remote_run_dir.startswith(expected_prefix):
            raise OrchestrationError(
                f"refusing to remove unexpected remote run directory: {self.remote_run_dir}"
            )
        removal = self.capture(
            self.ssh_command(
                "rm -f -- "
                + shlex.quote(self.remote_terminal1_log)
                + " "
                + shlex.quote(self.remote_terminal3_log)
                + "; rmdir -- "
                + shlex.quote(self.remote_run_dir)
                + " 2>/dev/null || true"
            ),
            timeout=15.0,
            check=False,
        )
        self.event(
            "remote_temporary_logs_removed",
            returncode=removal.returncode,
            remote_run_dir=self.remote_run_dir,
        )

    def terminal4_remote_command(self) -> str:
        script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"cd {shlex.quote(self.args.remote_root)}",
                f"export NX_HOST={shlex.quote(self.args.nx_host)}",
                f"export NX_USER={shlex.quote(self.args.nx_user)}",
                f"export WORKSTATION_HOST={shlex.quote(self.args.nav_host)}",
                "export SONIC_CHECKPOINT=sonic_v1_1",
                "exec bash g1pilot_ros/scripts/run_nx_sonic_navigation.sh",
            )
        )
        return self._remote_bash(script)

    def start_terminal3(self) -> None:
        ssh = self.ssh_command(self.terminal3_remote_command(), tty=True)
        command = self._local_terminal_command(
            "G1 导航终端 3 · Token",
            ssh,
            banner=(
                "请等待主命令明确提示 Token arm 已完成后，"
                "才在本窗口执行两次 Enter 阶段。"
            ),
        )
        print(
            "[two-host-active] 已打开终端 3；稍后只在该窗口完成两次 Enter。",
            flush=True,
        )
        process = subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        self.terminal3 = ManagedProcess("terminal3", process)
        self.started_components.append("navigation_terminal_3_token_adapter")
        self.event("terminal3_starting", command=shell_join(command))
        deadline = time.monotonic() + self.args.terminal3_ready_timeout_sec
        probe = (
            f"ss -ltn | awk '{{print $4}}' | grep -Fq "
            f"{shlex.quote(self.args.nav_host + ':5556')}"
        )
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise OrchestrationError(
                    f"terminal 3 exited before listening (rc={process.returncode}):\n"
                    + self.remote_terminal3_tail()
                )
            result = self.capture(self.ssh_command(probe), check=False)
            if result.returncode == 0:
                self.event("terminal3_listening")
                return
            time.sleep(0.5)
        raise OrchestrationError("terminal 3 did not open the Token port 5556")

    def start_terminal4(self) -> None:
        command = self.ssh_command(
            self.terminal4_remote_command(), tty=True, forward_agent=True
        )
        log_path = self.output_dir / "terminal4.log"
        handle = log_path.open("wb")
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        self.terminal4 = ManagedProcess("terminal4", process, handle)
        self.started_components.append("navigation_terminal_4_nx_sonic")
        self.event("terminal4_starting", command=shell_join(command), log=str(log_path))
        deadline = time.monotonic() + self.args.terminal4_ready_timeout_sec
        while time.monotonic() < deadline:
            if process.poll() is not None:
                handle.flush()
                tail = "\n".join(
                    log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]
                )
                raise OrchestrationError(
                    f"terminal 4 exited before Init Done (rc={process.returncode}):\n{tail}"
                )
            handle.flush()
            text = log_path.read_text(encoding="utf-8", errors="replace")
            if re.search(r"(^|\s)Init Done($|\s)", text, flags=re.MULTILINE):
                print("[two-host-active] 终端 4 SONIC 已报告 Init Done。", flush=True)
                self.event("terminal4_init_done")
                return
            time.sleep(0.5)
        raise OrchestrationError(
            "terminal 4 Init Done timeout; see " + str(log_path)
        )

    def arm_token_gate(self) -> None:
        script = (
            f"cd {shlex.quote(self.args.remote_root)} && "
            "ROS_DOMAIN_ID=50 bash g1pilot_ros/scripts/run_token_navigation_adapter.sh arm"
        )
        result = self.capture(self.ssh_command(script), timeout=20.0)
        if "Init Done gate released" not in result.stdout:
            raise OrchestrationError(
                "terminal 3 arm command did not confirm the Init Done gate: "
                + result.stdout.strip()
            )
        print(
            "[two-host-active] 请转到“G1 导航终端 3 · Token”：第一次 Enter 后观察稳定站立，"
            "再按第二次 Enter 进入 POSE。",
            flush=True,
        )
        self.event("token_init_gate_released")

    def wait_for_token_pose_ready(self) -> None:
        assert self.terminal3 is not None and self.terminal4 is not None
        uid = int(self.preflight["nav_uid"])
        ready_remote = TOKEN_READY_REMOTE.format(uid=uid)
        deadline = time.monotonic() + self.args.token_pose_ready_timeout_sec
        while time.monotonic() < deadline:
            for component in (self.terminal3, self.terminal4):
                if component.poll() is not None:
                    raise OrchestrationError(
                        f"{component.name} exited before Token POSE readiness "
                        f"(rc={component.poll()})"
                    )
            result = self.capture(
                self.ssh_command(f"test -f {shlex.quote(ready_remote)}"),
                check=False,
            )
            if result.returncode == 0:
                self.control_dir.mkdir(parents=True, exist_ok=True)
                payload = {
                    "schema_version": "g1_token_pose_ready/v1",
                    "ready": True,
                    "wall_time": time.time(),
                    "remote_ready_file": ready_remote,
                    "nx_host": self.args.nx_host,
                }
                self.controller_ready_file.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                print(
                    "[two-host-active] Token POSE ready；机器人仍由控制台急停/解锁状态约束。",
                    flush=True,
                )
                self.event("token_pose_ready", **payload)
                return
            time.sleep(0.5)
        raise OrchestrationError("Token POSE readiness timeout; complete both Enter stages")

    def _load_direction_record(self) -> dict[str, Any] | None:
        if not self.args.direction_validation_record:
            return None
        path = Path(self.args.direction_validation_record).expanduser().resolve()
        payload = read_json(path)
        if not payload or payload.get("passed") is not True:
            raise OrchestrationError(f"invalid direction-validation record: {path}")
        if payload.get("schema_version") != "g1_sonic_direction_validation/v1":
            raise OrchestrationError(f"unsupported direction-validation record: {path}")
        age = time.time() - float(payload.get("wall_time") or 0.0)
        if age < 0.0 or age > 30.0 * 86400.0:
            raise OrchestrationError(
                f"direction-validation record is older than 30 days: {path}"
            )
        recorded_runtime = str(payload.get("remote_navigation_runtime_sha256") or "")
        current_runtime = str(
            self.preflight.get("remote_navigation_runtime_sha256") or ""
        )
        if not recorded_runtime or not current_runtime or recorded_runtime != current_runtime:
            raise OrchestrationError(
                "direction-validation record does not match the current navigation runtime fingerprint"
            )
        return {**payload, "reused_from": str(path)}

    def validate_direction_interactively(self) -> None:
        reused = self._load_direction_record()
        if reused is not None:
            self.direction_validation = reused
            self.direction_record_path.write_text(
                json.dumps(reused, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(
                f"[two-host-active] 已采用 30 天内的方向复验记录：{reused['reused_from']}",
                flush=True,
            )
            return

        self._write_runtime_status("awaiting_direction_validation")
        print(
            "\n[two-host-active] 首次真机方向复验（自主派发仍关闭）：\n"
            "  1) 在导航主机控制台先“解除急停”，再“解锁运动”。\n"
            "  2) 以当前 X/Y 发送 +10° 慢速左转，确认实体、map yaw、IMU yaw 同向。\n"
            "  3) 再以当前 X/Y 发送 -10° 慢速右转，确认方向及停转正常。\n"
            "  4) 任一异常立即按实体急停；两项都通过后，在控制台按“取消/急停”。\n"
            f"  5) 确认急停已锁定后，在本终端输入：{DIRECTION_ATTESTATION}\n",
            flush=True,
        )
        started = time.monotonic()
        response = input("方向复验确认 > ").strip()
        if time.monotonic() - started > self.args.direction_validation_timeout_sec:
            raise OrchestrationError("direction validation exceeded its timeout")
        if response != DIRECTION_ATTESTATION:
            raise OrchestrationError("direction validation was not positively attested")

        deadline = time.monotonic() + 15.0
        final_readiness: dict[str, Any] = {}
        while time.monotonic() < deadline:
            summary = read_json(self.shadow_dir / "summary.json") or {}
            final_readiness = summary.get("readiness", {})
            safety = summary.get("safety", {})
            if (
                isinstance(final_readiness, dict)
                and final_readiness.get("bootstrap_ok") is True
                and final_readiness.get("startup_locked") is True
                and int(final_readiness.get("nonzero_cmd_vel_while_locked_count") or 0) == 0
                and float(safety.get("last_cmd_vel_max_abs") or 0.0) <= 1.0e-5
            ):
                break
            time.sleep(0.5)
        else:
            raise OrchestrationError(
                "direction attestation received, but software E-stop/zero-cmd lock was not verified"
            )

        self.direction_validation = {
            "schema_version": "g1_sonic_direction_validation/v1",
            "passed": True,
            "wall_time": time.time(),
            "operator_attestation": DIRECTION_ATTESTATION,
            "remote_navigation_commit": self.preflight.get(
                "remote_navigation_commit"
            ),
            "remote_navigation_runtime_sha256": self.preflight.get(
                "remote_navigation_runtime_sha256"
            ),
            "checks": [
                "physical_left_turn_matches_map_and_imu_yaw",
                "physical_right_turn_matches_map_and_imu_yaw",
                "turn_stop_behavior_acceptable",
                "software_estop_relatched_after_validation",
            ],
            "final_readiness": final_readiness,
        }
        self.direction_record_path.write_text(
            json.dumps(self.direction_validation, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.event("direction_validation_passed", record=str(self.direction_record_path))

    def request_remote_estop(self) -> bool:
        if not any(
            component is not None
            for component in (
                self.shadow,
                self.terminal2,
                self.terminal3,
                self.terminal4,
            )
        ):
            return True
        command = (
            f"cd {shlex.quote(self.args.remote_root)} && "
            "ROS_DOMAIN_ID=50 bash g1pilot_ros/scripts/real_navigation_estop.sh"
        )
        try:
            result = self.capture(
                self.ssh_command(command), timeout=15.0, check=False
            )
        except Exception as exc:
            self.event("remote_estop_request_failed", error=repr(exc))
            print(
                "[two-host-active] 警告：软件急停请求无法执行，"
                "请立即使用实体急停。",
                file=sys.stderr,
                flush=True,
            )
            return False
        self.event(
            "remote_estop_request_finished",
            returncode=result.returncode,
            output=result.stdout[-3000:],
        )
        if result.returncode != 0:
            print(
                "[two-host-active] 警告：软件急停未收到确认，请立即使用实体急停。",
                file=sys.stderr,
                flush=True,
            )
            return False
        return True

    def stop_remote_token_adapter(self) -> bool:
        script = "\n".join(
            (
                "python3 - <<'PY'",
                "import os, signal, time",
                "from pathlib import Path",
                "protected = set()",
                "cursor = os.getpid()",
                "while cursor > 1 and cursor not in protected:",
                "    protected.add(cursor)",
                "    try:",
                "        cursor = int(Path(f'/proc/{cursor}/stat').read_text().rsplit(')', 1)[1].split()[1])",
                "    except (FileNotFoundError, PermissionError, ValueError, IndexError): break",
                "matches = []",
                "for path in Path('/proc').glob('[0-9]*/cmdline'):",
                "    try:",
                "        command = path.read_bytes().replace(b'\\0', b' ').decode(errors='replace')",
                "    except (FileNotFoundError, PermissionError, ProcessLookupError):",
                "        continue",
                "    if int(path.parent.name) not in protected and 'gear_sonic/scripts/sonic_token_navigation_controller.py' in command:",
                "        matches.append(int(path.parent.name))",
                "for pid in matches:",
                "    try: os.kill(pid, signal.SIGINT)",
                "    except ProcessLookupError: pass",
                "deadline = time.monotonic() + 8.0",
                "while matches and time.monotonic() < deadline:",
                "    matches = [pid for pid in matches if Path(f'/proc/{pid}').exists()]",
                "    time.sleep(0.1)",
                "print('remaining_token_pids=' + ','.join(map(str, matches)))",
                "raise SystemExit(1 if matches else 0)",
                "PY",
            )
        )
        try:
            result = self.capture(
                self.ssh_command(self._remote_bash(script)), timeout=15.0, check=False
            )
        except Exception as exc:
            self.event("remote_token_stop_failed", error=repr(exc))
            return False
        self.event(
            "remote_token_stop_finished",
            returncode=result.returncode,
            output=result.stdout[-2000:],
        )
        return result.returncode == 0

    def stop_remote_sonic_controller(self) -> bool:
        script = "\n".join(
            (
                "python3 - <<'PY'",
                "import os, signal, time",
                "from pathlib import Path",
                "matches = []",
                "for path in Path('/proc').glob('[0-9]*/exe'):",
                "    try: executable = Path(os.path.realpath(path))",
                "    except (FileNotFoundError, PermissionError, ProcessLookupError): continue",
                "    if executable.name == 'g1_deploy_onnx_ref': matches.append(int(path.parent.name))",
                "for pid in matches:",
                "    try: os.kill(pid, signal.SIGINT)",
                "    except ProcessLookupError: pass",
                "deadline = time.monotonic() + 15.0",
                "while matches and time.monotonic() < deadline:",
                "    matches = [pid for pid in matches if Path(f'/proc/{pid}').exists()]",
                "    time.sleep(0.1)",
                "print('remaining_sonic_pids=' + ','.join(map(str, matches)))",
                "raise SystemExit(1 if matches else 0)",
                "PY",
            )
        )
        try:
            result = self.capture(
                self.nx_ssh_command(self._remote_bash(script)), timeout=22.0, check=False
            )
        except Exception as exc:
            self.event("remote_sonic_stop_failed", error=repr(exc))
            return False
        self.event(
            "remote_sonic_stop_finished",
            returncode=result.returncode,
            output=result.stdout[-2000:],
        )
        return result.returncode == 0

    def _stop_managed_safely(
        self,
        component: ManagedProcess | None,
        *,
        timeout: float,
    ) -> bool:
        if component is None:
            return True
        try:
            component.stop(timeout=timeout)
        except Exception as exc:
            self.event(
                "managed_process_stop_failed",
                component=component.name,
                error=repr(exc),
            )
            return False
        return component.poll() is not None

    def monitor(self) -> None:
        assert self.shadow is not None
        components = [
            self.terminal1,
            self.terminal2,
            self.terminal3,
            self.terminal4,
        ]
        data_loss_since: float | None = None
        while True:
            bridge_rc = self.shadow.poll()
            if bridge_rc is not None:
                if bridge_rc != 0:
                    raise OrchestrationError(
                        f"active bridge exited with rc={bridge_rc}"
                    )
                self.event("active_bridge_duration_complete")
                return
            for component in components:
                assert component is not None
                if component.poll() is not None:
                    raise OrchestrationError(
                        f"{component.name} exited unexpectedly (rc={component.poll()})"
                    )
            summary = read_json(self.shadow_dir / "summary.json") or {}
            readiness = summary.get("readiness", {})
            healthy = isinstance(readiness, dict) and readiness.get("bootstrap_ok") is True
            if healthy:
                if data_loss_since is not None:
                    self.event(
                        "data_streams_recovered",
                        outage_sec=time.monotonic() - data_loss_since,
                    )
                data_loss_since = None
            elif isinstance(readiness, dict):
                if data_loss_since is None:
                    data_loss_since = time.monotonic()
                    self.event(
                        "data_streams_degraded",
                        reasons=readiness.get("bootstrap_reasons", []),
                    )
                elif time.monotonic() - data_loss_since > self.args.data_loss_grace_sec:
                    raise OrchestrationError(
                        "active navigation data unhealthy for more than "
                        f"{self.args.data_loss_grace_sec:.1f}s: "
                        + ",".join(readiness.get("bootstrap_reasons", []))
                    )
            time.sleep(0.5)

    def cleanup(self) -> None:
        self.event("shutdown_started")
        if self.dispatch_enable_file.is_file():
            try:
                self.dispatch_enable_file.unlink()
            except OSError as exc:
                self.event("dispatch_gate_remove_failed", error=repr(exc))
        # Independent remote request first; the active bridge sends the same
        # request and /cancel on SIGINT.  Duplication is deliberate here.
        first_estop_confirmed = self.request_remote_estop()
        if self.shadow is not None:
            if not self._stop_managed_safely(self.shadow, timeout=10.0):
                self.shutdown_faults.append("active_bridge_stop_unconfirmed")
        second_estop_confirmed = self.request_remote_estop()
        if not (first_estop_confirmed or second_estop_confirmed):
            self.shutdown_faults.append("software_estop_unconfirmed")
        # Stop the two real-control layers explicitly, in the same order as
        # the manual runbook: Token first (its finally sends STOP), SONIC next.
        if self.terminal3 is not None:
            if not self.stop_remote_token_adapter():
                self.shutdown_faults.append("remote_token_stop_unconfirmed")
            if not self._stop_managed_safely(self.terminal3, timeout=15.0):
                self.shutdown_faults.append("terminal3_stop_unconfirmed")
        if self.terminal4 is not None:
            if not self.stop_remote_sonic_controller():
                self.shutdown_faults.append("remote_sonic_stop_unconfirmed")
            if not self._stop_managed_safely(self.terminal4, timeout=30.0):
                self.shutdown_faults.append("terminal4_stop_unconfirmed")
        if self.terminal2 is not None:
            if not self._stop_managed_safely(self.terminal2, timeout=15.0):
                self.shutdown_faults.append("terminal2_stop_unconfirmed")
        if self.terminal1 is not None:
            if not self._stop_managed_safely(self.terminal1, timeout=30.0):
                self.shutdown_faults.append("terminal1_stop_unconfirmed")

        started_any = any(
            component is not None
            for component in (
                self.shadow,
                self.terminal1,
                self.terminal2,
                self.terminal3,
                self.terminal4,
            )
        )
        if started_any:
            cleanup_script = (
                f"cd {shlex.quote(self.args.remote_root)} && "
                "bash g1pilot_ros/scripts/cleanup_navigation_runtime.sh --execute"
            )
            try:
                result = self.capture(
                    self.ssh_command(cleanup_script), timeout=35.0, check=False
                )
                self.event(
                    "remote_cleanup_finished",
                    returncode=result.returncode,
                    output=result.stdout[-4000:],
                )
                if result.returncode != 0:
                    self.shutdown_faults.append("remote_cleanup_unconfirmed")
            except Exception as exc:
                self.event("remote_cleanup_failed", error=repr(exc))
                self.shutdown_faults.append("remote_cleanup_unconfirmed")
            try:
                self.fetch_terminal1_log()
            except Exception as exc:
                self.event("terminal1_log_fetch_failed", error=repr(exc))
        self.shutdown_faults = list(dict.fromkeys(self.shutdown_faults))
        if self.shutdown_faults:
            if self.outcome == "completed":
                self.outcome = "failed"
            shutdown_error = "shutdown unconfirmed: " + ",".join(
                self.shutdown_faults
            )
            self.error = f"{self.error}; {shutdown_error}" if self.error else shutdown_error
            print(
                "[two-host-active] 关机确认不完整："
                + ", ".join(self.shutdown_faults)
                + "。请保持实体急停并人工确认 Token/SONIC 已退出。",
                file=sys.stderr,
                flush=True,
            )
        self._write_runtime_status("stopped", outcome=self.outcome, error=self.error or None)

    def write_summary(self) -> None:
        if not self.output_dir.exists():
            return
        payload = {
            "schema_version": "g1_navigation_two_host_active/v1",
            "outcome": self.outcome,
            "error": self.error or None,
            "phase": self._phase,
            "started_wall_time": self.started_wall,
            "finished_wall_time": time.time(),
            "duration_requested_sec": self.args.duration_sec,
            "hosts": {
                "perception": os.uname().nodename,
                "navigation": self.args.nav_host,
                "nx": self.args.nx_host,
            },
            "motion_control": True,
            "operator_console_owns_estop_and_arm": True,
            "started_components": self.started_components,
            "startup_safety_state": {
                "emergency_stop": True,
                "auto_enable": False,
            },
            "direction_validation": self.direction_validation or None,
            "shutdown_faults": self.shutdown_faults,
            "preflight": self.preflight,
            "remote_run_dir": self.remote_run_dir,
            "active_bridge_summary": read_json(self.shadow_dir / "summary.json"),
            "runtime_status": read_json(self.runtime_status_path),
        }
        temporary = self.summary_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.summary_path)

    def print_dry_run(self) -> None:
        print("[two-host-active] read-only preflight passed; no process was started")
        terminal1 = self._local_terminal_command(
            "G1 导航终端 1 · NX 感知",
            self.ssh_command(
                self.terminal1_remote_command(), tty=True, forward_agent=True
            ),
        )
        terminal3 = self._local_terminal_command(
            "G1 导航终端 3 · Token",
            self.ssh_command(self.terminal3_remote_command(), tty=True),
        )
        print("[two-host-active] terminal 1:")
        print("  " + shell_join(terminal1))
        print("[two-host-active] terminal 2:")
        print("  " + shell_join(self.ssh_command(self.terminal2_remote_command())))
        print("[two-host-active] local active bridge:")
        print(
            "  OUTPUT_DIR=" + shlex.quote(str(self.shadow_dir))
            + " MAP_SESSION_ID=" + shlex.quote(self.args.map_session_id)
            + " DISPATCH_ENABLE_FILE=" + shlex.quote(str(self.dispatch_enable_file))
            + " CONTROLLER_READY_FILE=" + shlex.quote(str(self.controller_ready_file))
            + " INSPECTION_HOLD_FILE=" + shlex.quote(self.args.inspection_hold_file)
            + " bash tools/run_g1_navigation_active.sh"
        )
        print("[two-host-active] terminal 3:")
        print("  " + shell_join(terminal3))
        print("[two-host-active] terminal 4:")
        print(
            "  "
            + shell_join(
                self.ssh_command(
                    self.terminal4_remote_command(), tty=True, forward_agent=True
                )
            )
        )
        print("[two-host-active] dry-run never creates the dispatch gate")

    def run(self) -> int:
        if self.args.dry_run:
            self.preflight_checks()
            self.print_dry_run()
            return 0
        if self.output_dir.exists():
            raise OrchestrationError(f"output directory already exists: {self.output_dir}")
        self.output_dir.mkdir(parents=True)
        self.events_handle = self.events_path.open("a", encoding="utf-8", buffering=1)
        try:
            self._write_runtime_status("preflight")
            self.preflight_checks()
            self.start_terminal1()
            self.start_terminal2()
            self.start_active_bridge()
            self.wait_for_bridge_bootstrap()
            self.start_terminal3()
            self.start_terminal4()
            self.arm_token_gate()
            self.wait_for_token_pose_ready()
            self.validate_direction_interactively()
            self._write_runtime_status(
                "controller_ready_locked",
                direction_validation_record=str(self.direction_record_path),
            )
            print(
                "[two-host-active] 四终端与方向门禁完成；等待完整感知栈打开自主派发门。",
                flush=True,
            )
            self.monitor()
            self.outcome = "completed"
            return 0
        except KeyboardInterrupt:
            self.outcome = "interrupted"
            self.error = "operator_interrupt"
            self.event("operator_interrupt")
            return 130
        except Exception as exc:
            self.outcome = "failed"
            self.error = str(exc)
            self.event("orchestration_failed", error=repr(exc))
            print(f"[two-host-active] FAIL-CLOSED: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            self.cleanup()
            self.write_summary()
            if self.events_handle is not None:
                self.events_handle.close()
                self.events_handle = None
            print(f"[two-host-active] report: {self.summary_path}", flush=True)


def main() -> int:
    args = parse_args()
    orchestrator = TwoHostActiveOrchestrator(args)
    try:
        return orchestrator.run()
    except OrchestrationError as exc:
        print(f"[two-host-active] preflight failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
