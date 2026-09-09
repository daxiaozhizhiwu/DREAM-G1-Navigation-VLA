#!/usr/bin/env python3
"""Safely orchestrate the two-host G1 navigation shadow pipeline.

This launcher starts only navigation terminal 1 (NX perception) and terminal 2
(planner/operator interlock) on the navigation workstation, then runs DREAM's
local subscription-only shadow bridge.  It never starts the Token adapter,
SONIC controller, terminal 3, or terminal 4, and it continuously requires
emergency_stop=true and auto_enable=false.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMOTE_ROOT = "/home/lgj_4090/文档/sonic_wbc/g1-navigation-runtime"
TERMINAL_1_READY = (
    "[NX perception] fresh odom/cloud/map verified; "
    "NAVIGATION perception RUNNING."
)
TERMINAL_2_ARGS = (
    "use_sensor_bridge:=true",
    "use_slam:=false",
    "use_rviz:=false",
    "use_operator_console:=true",
    "require_operator:=true",
)

NAVIGATION_CONTRACT_MARKER = "__G1_NAV_RUNTIME_CONTRACT__="
FORBIDDEN_NAV_PATTERNS = (
    "run_token_navigation_adapter.sh",
    "sonic_token_navigation_controller.py",
    "run_nx_sonic_navigation.sh",
    "g1_deploy_onnx_ref",
)
FORBIDDEN_NX_EXECUTABLE = "g1_deploy_onnx_ref"


class OrchestrationError(RuntimeError):
    """A fail-closed orchestration error."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-sec", type=float, default=1800.0)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--nav-host", default="192.168.0.194")
    parser.add_argument("--nav-user", default="lgj_4090")
    parser.add_argument("--nav-ssh-key", default="/home/fq/.ssh/id_ed25519")
    parser.add_argument("--nx-host", default="192.168.0.240")
    parser.add_argument("--nx-user", default="dev")
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--terminal1-ready-timeout-sec", type=float, default=240.0)
    parser.add_argument("--shadow-ready-timeout-sec", type=float, default=120.0)
    parser.add_argument("--data-loss-grace-sec", type=float, default=10.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run read-only preflight and print commands without starting anything.",
    )
    return parser.parse_args()


def shell_join(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(item)) for item in command)


def parse_environment(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key:
            result[key] = value
    return result


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def safety_violations(summary: dict[str, Any]) -> list[str]:
    readiness = summary.get("readiness")
    if not isinstance(readiness, dict):
        return ["shadow_readiness_missing"]
    violations = []
    if readiness.get("emergency_stop") is not True:
        violations.append("emergency_stop_not_asserted")
    if readiness.get("auto_enable") is not False:
        violations.append("auto_enable_not_false")
    if int(readiness.get("nonzero_cmd_vel_while_locked_count") or 0) > 0:
        violations.append("nonzero_cmd_vel_observed_while_locked")
    if int(readiness.get("cmd_vel_publisher_count") or 0) > 1:
        violations.append("multiple_cmd_vel_publishers")
    if readiness.get("own_protected_output_publishers"):
        violations.append("shadow_bridge_has_protected_output_publisher")
    return violations


@dataclass
class ManagedProcess:
    name: str
    process: subprocess.Popen[Any]
    log_handle: Any | None = None

    def poll(self) -> int | None:
        return self.process.poll()

    def stop(self, timeout: float = 20.0) -> None:
        if self.process.poll() is None:
            try:
                self.process.send_signal(signal.SIGINT)
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5.0)
        if self.log_handle is not None:
            self.log_handle.flush()
            self.log_handle.close()
            self.log_handle = None


class TwoHostShadowOrchestrator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        stamp = time.strftime("%Y%m%d_%H%M%S")
        default_output = ROOT / "debug" / f"g1_navigation_two_host_{stamp}"
        self.output_dir = Path(args.output_dir or default_output).expanduser().resolve()
        self.shadow_dir = self.output_dir / "shadow"
        self.run_id = f"{stamp}_{os.getpid()}"
        self.remote_run_dir = f"/tmp/g1_dream_two_host_{self.run_id}"
        self.remote_terminal1_log = f"{self.remote_run_dir}/terminal1.log"
        self.events_path = self.output_dir / "orchestrator_events.jsonl"
        self.summary_path = self.output_dir / "orchestrator_summary.json"
        self.started_wall = time.time()
        self.events_handle: Any | None = None
        self.terminal1: ManagedProcess | None = None
        self.terminal2: ManagedProcess | None = None
        self.shadow: ManagedProcess | None = None
        self.started_components: list[str] = []
        self.preflight: dict[str, Any] = {}
        self.display_environment: dict[str, str] = {}
        self.outcome = "not_started"
        self.error = ""

    @property
    def nav_target(self) -> str:
        return f"{self.args.nav_user}@{self.args.nav_host}"

    @property
    def nx_target(self) -> str:
        return f"{self.args.nx_user}@{self.args.nx_host}"

    def ssh_command(
        self,
        remote_command: str,
        *,
        tty: bool = False,
        forward_agent: bool = False,
    ) -> list[str]:
        command = [
            "ssh",
            "-i",
            str(Path(self.args.nav_ssh_key).expanduser()),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=5",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
        if forward_agent:
            command.append("-A")
        command.append("-tt" if tty else "-T")
        command.extend((self.nav_target, remote_command))
        return command

    def nx_ssh_command(self, remote_command: str) -> list[str]:
        return [
            "ssh",
            "-i",
            str(Path(self.args.nav_ssh_key).expanduser()),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "StrictHostKeyChecking=accept-new",
            self.nx_target,
            remote_command,
        ]

    def capture(
        self,
        command: Sequence[str],
        *,
        timeout: float = 20.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            list(command),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        if check and completed.returncode != 0:
            raise OrchestrationError(
                f"command failed ({completed.returncode}): {shell_join(command)}\n"
                f"{completed.stdout.strip()}"
            )
        return completed

    def event(self, name: str, **fields: Any) -> None:
        payload = {"event": name, "wall_time": time.time(), **fields}
        if self.events_handle is not None:
            self.events_handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.events_handle.flush()

    def _remote_bash(self, script: str) -> str:
        return f"bash --noprofile --norc -c {shlex.quote(script)}"

    def terminal1_remote_command(self) -> str:
        script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"mkdir -p {shlex.quote(self.remote_run_dir)}",
                # Do not place tee/process-substitution around terminal 1.
                # Its cold-start scanner intentionally kills stale command
                # lines containing run_nx_perception.sh; a process-
                # substitution child inherits that command line, is not an
                # ancestor of the scanner, and was killed as stale (rc=141).
                f"exec >> {shlex.quote(self.remote_terminal1_log)} 2>&1",
                f"cd {shlex.quote(self.args.remote_root)}",
                f"export NX_HOST={shlex.quote(self.args.nx_host)}",
                f"export NX_USER={shlex.quote(self.args.nx_user)}",
                "export NX_PERCEPTION_MODE=navigation",
                "export NX_REFUSE_EXISTING_SONIC=true",
                "export ROS_DOMAIN_ID=50",
                "exec bash g1pilot_ros/scripts/run_nx_perception.sh",
            )
        )
        return self._remote_bash(script)

    def terminal2_remote_command(self) -> str:
        environment = {
            "DISPLAY": self.display_environment["DISPLAY"],
            "XAUTHORITY": self.display_environment["XAUTHORITY"],
            "XDG_RUNTIME_DIR": self.display_environment.get(
                "XDG_RUNTIME_DIR", f"/run/user/{self.preflight['nav_uid']}"
            ),
            "DBUS_SESSION_BUS_ADDRESS": self.display_environment.get(
                "DBUS_SESSION_BUS_ADDRESS",
                f"unix:path=/run/user/{self.preflight['nav_uid']}/bus",
            ),
            "ROS_DOMAIN_ID": "50",
        }
        exports = [
            f"export {key}={shlex.quote(value)}" for key, value in environment.items()
        ]
        script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"cd {shlex.quote(self.args.remote_root)}",
                *exports,
                "exec bash g1pilot_ros/scripts/run_sonic_rviz.sh "
                + " ".join(shlex.quote(item) for item in TERMINAL_2_ARGS),
            )
        )
        return self._remote_bash(script)

    def preflight_checks(self) -> None:
        key = Path(self.args.nav_ssh_key).expanduser()
        if not key.is_file():
            raise OrchestrationError(f"navigation SSH key not found: {key}")
        if self.args.duration_sec <= 0.0:
            raise OrchestrationError("duration-sec must be positive")
        if not (ROOT / "tools" / "run_g1_navigation_shadow.sh").is_file():
            raise OrchestrationError("local shadow launcher is missing")

        remote_probe = "\n".join(
            (
                "set -e",
                f"cd {shlex.quote(self.args.remote_root)}",
                "test -x g1pilot_ros/scripts/run_nx_perception.sh",
                "test -x g1pilot_ros/scripts/run_sonic_rviz.sh",
                "test -x g1pilot_ros/scripts/cleanup_navigation_runtime.sh",
                "test -f scripts/check_source_sync.py",
                "bash -n g1pilot_ros/scripts/run_nx_perception.sh",
                "bash -n g1pilot_ros/scripts/run_sonic_rviz.sh",
                "PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/check_source_sync.py",
                "printf 'uid=%s\\n' \"$(id -u)\"",
                "git rev-parse HEAD",
                "git branch --show-current",
                "python3 - <<'PY'",
                "import hashlib, json, subprocess",
                "from pathlib import Path",
                "files = [",
                " 'g1pilot_ros/scripts/run_nx_perception.sh',",
                " 'g1pilot_ros/scripts/run_sonic_rviz.sh',",
                " 'g1pilot_ros/scripts/cleanup_navigation_runtime.sh',",
                " 'g1pilot_ros/launch/navigation_sonic.launch.py',",
                " 'g1pilot_ros/g1pilot/navigation/dijkstra_planner.py',",
                " 'g1pilot_ros/g1pilot/navigation/nav2point.py',",
                " 'g1pilot_ros/g1pilot/navigation/turn_execution_gate.py',",
                " 'g1pilot_ros/g1pilot/operator_console.py',",
                " 'gear_sonic/navigation/token_remote.py',",
                " 'scripts/check_source_sync.py',",
                "]",
                "required = {",
                " 'g1pilot_ros/g1pilot/navigation/dijkstra_planner.py': [",
                "  '/g1pilot/goal', '/g1pilot/cancel',",
                "  'map_replan_near_robot_ignore_distance_m',",
                " ],",
                " 'g1pilot_ros/g1pilot/navigation/nav2point.py': [",
                "  '/g1pilot/navigation_state', 'TURN_SETTLE',",
                "  'FORWARD_SLOW_CAUTION',",
                " ],",
                " 'g1pilot_ros/g1pilot/operator_console.py': [",
                "  '/g1pilot/navigation_state', '/g1pilot/goal',",
                " ],",
                " 'g1pilot_ros/scripts/run_sonic_rviz.sh': ['flock'],",
                " 'gear_sonic/navigation/token_remote.py': [",
                "  'latch_turn_variant', 'selected_forward_mode = \"slow\"',",
                " ],",
                "}",
                "digest = hashlib.sha256()",
                "missing = []",
                "for raw in files:",
                " path = Path(raw)",
                " if not path.is_file():",
                "  missing.append(raw + ':file_missing')",
                "  continue",
                " data = path.read_bytes()",
                " digest.update(raw.encode()); digest.update(b'\\0')",
                " digest.update(data); digest.update(b'\\0')",
                " text = data.decode('utf-8', errors='replace')",
                " for marker in required.get(raw, []):",
                "  if marker not in text:",
                "   missing.append(raw + ':missing:' + marker)",
                "status = subprocess.run(",
                " ['git', 'status', '--porcelain=v1'], check=True,",
                " text=True, stdout=subprocess.PIPE,",
                ").stdout",
                "payload = {",
                " 'schema_version': 'dream/g1-navigation-runtime-contract/v1',",
                " 'runtime_sha256': digest.hexdigest(),",
                " 'files': files, 'required_markers_missing': missing,",
                " 'working_tree_dirty': bool(status.strip()),",
                " 'working_tree_status': status.splitlines(),",
                "}",
                f"print({NAVIGATION_CONTRACT_MARKER!r} + json.dumps(payload, separators=(',', ':')))",
                "if missing:",
                " raise SystemExit('navigation runtime contract markers missing')",
                "PY",
            )
        )
        probe = self.capture(self.ssh_command(self._remote_bash(remote_probe)))
        probe_lines = [line.strip() for line in probe.stdout.splitlines() if line.strip()]
        uid_lines = [line for line in probe_lines if line.startswith("uid=")]
        if not uid_lines:
            raise OrchestrationError("could not determine navigation workstation uid")
        nav_uid = int(uid_lines[-1].split("=", 1)[1])
        contract_lines = [
            line[len(NAVIGATION_CONTRACT_MARKER) :]
            for line in probe_lines
            if line.startswith(NAVIGATION_CONTRACT_MARKER)
        ]
        if len(contract_lines) != 1:
            raise OrchestrationError(
                "navigation runtime contract fingerprint was not reported"
            )
        try:
            navigation_contract = json.loads(contract_lines[0])
        except json.JSONDecodeError as exc:
            raise OrchestrationError(
                "navigation runtime contract fingerprint is invalid JSON"
            ) from exc
        runtime_sha256 = str(navigation_contract.get("runtime_sha256") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", runtime_sha256):
            raise OrchestrationError(
                "navigation runtime contract fingerprint is invalid"
            )
        if navigation_contract.get("required_markers_missing"):
            raise OrchestrationError(
                "navigation runtime interface contract is incomplete: "
                + ",".join(navigation_contract["required_markers_missing"])
            )
        source_sync_passed = any(
            line.startswith("PASS: no unclassified source/runtime drift")
            for line in probe_lines
        )
        if not source_sync_passed:
            raise OrchestrationError(
                "navigation development source and deployable runtime sync was not proven"
            )

        forwarded_probe = (
            "ssh -o BatchMode=yes -o ConnectTimeout=6 "
            "-o StrictHostKeyChecking=accept-new "
            f"{shlex.quote(self.nx_target)} true"
        )
        forwarded = self.capture(
            self.ssh_command(forwarded_probe, forward_agent=True),
            check=False,
        )
        if forwarded.returncode != 0:
            raise OrchestrationError(
                "forwarded SSH authentication from navigation host to NX failed; "
                "the one-command launch cannot continue safely"
            )

        direct_nx = self.capture(self.nx_ssh_command("true"), check=False)
        if direct_nx.returncode != 0:
            raise OrchestrationError("direct read-only SSH probe to NX failed")

        environment_result = self.capture(
            self.ssh_command("systemctl --user show-environment")
        )
        environment = parse_environment(environment_result.stdout)
        display = environment.get("DISPLAY", "")
        xauthority = environment.get("XAUTHORITY", "")
        if not display or not xauthority:
            raise OrchestrationError(
                "navigation workstation has no discoverable DISPLAY/XAUTHORITY for terminal 2"
            )
        display_probe = self.capture(
            self.ssh_command(
                "env "
                f"DISPLAY={shlex.quote(display)} "
                f"XAUTHORITY={shlex.quote(xauthority)} "
                "xdpyinfo >/dev/null"
            ),
            check=False,
        )
        if display_probe.returncode != 0:
            raise OrchestrationError(
                f"navigation operator display is not accessible: DISPLAY={display}"
            )

        # Check this before any interactive sudo requirement or component
        # startup.  A concurrent control session must be reported, never
        # silently interrupted by terminal 1's normal cold-start cleanup.
        self.assert_forbidden_components_absent()

        sudo_probe = self.capture(
            self.nx_ssh_command("sudo -n true >/dev/null 2>&1"), check=False
        )
        if sudo_probe.returncode != 0 and not self.args.dry_run and not sys.stdin.isatty():
            raise OrchestrationError(
                "NX sudo needs one interactive password, but this command has no TTY"
            )

        self.display_environment = environment
        self.preflight = {
            "nav_host": self.args.nav_host,
            "nav_uid": nav_uid,
            "nx_host": self.args.nx_host,
            "agent_forwarding_to_nx": True,
            "nx_sudo_cached": sudo_probe.returncode == 0,
            "operator_display": display,
            "operator_xauthority": xauthority,
            "remote_probe_lines": probe_lines,
            "navigation_runtime_contract": navigation_contract,
            "navigation_source_sync_passed": source_sync_passed,
        }
        if not self.args.dry_run:
            self.capture(
                self.ssh_command(f"mkdir -p {shlex.quote(self.remote_run_dir)}")
            )
        self.event("preflight_passed", **self.preflight)

    def start_terminal1(self) -> None:
        command = self.ssh_command(
            self.terminal1_remote_command(), tty=True, forward_agent=True
        )
        print("\n[two-host] 启动导航终端 1；如提示请输入一次 NX sudo 密码。", flush=True)
        self.event("terminal1_starting", command=shell_join(command))
        process = subprocess.Popen(command)
        self.terminal1 = ManagedProcess("terminal1", process)
        self.started_components.append("navigation_terminal_1_nx_perception")
        deadline = time.monotonic() + self.args.terminal1_ready_timeout_sec
        status_command = self._remote_bash(
            "\n".join(
                (
                    f"log={shlex.quote(self.remote_terminal1_log)}",
                    'if [[ ! -f "$log" ]]; then exit 0; fi',
                    f"if grep -Fq {shlex.quote(TERMINAL_1_READY)} \"$log\"; then",
                    "  echo __G1_TERMINAL1_READY__",
                    "else",
                    '  tail -n 1 "$log"',
                    "fi",
                )
            )
        )
        last_progress = ""
        while time.monotonic() < deadline:
            returncode = process.poll()
            if returncode is not None:
                tail = self.remote_terminal1_tail()
                raise OrchestrationError(
                    f"terminal 1 exited before readiness (rc={returncode}):\n{tail}"
                )
            status = self.capture(
                self.ssh_command(status_command), timeout=12.0, check=False
            )
            progress = status.stdout.strip()
            if "__G1_TERMINAL1_READY__" in progress:
                self.event("terminal1_ready")
                print("[two-host] 终端 1 的 odom/cloud/map 连续性门禁已通过。", flush=True)
                return
            if progress and progress != last_progress:
                last_progress = progress
                print(f"[two-host][terminal1] {progress}", flush=True)
            time.sleep(1.0)
        raise OrchestrationError(
            "terminal 1 readiness timeout:\n" + self.remote_terminal1_tail()
        )

    def remote_terminal1_tail(self, lines: int = 80) -> str:
        result = self.capture(
            self.ssh_command(
                f"tail -n {max(1, int(lines))} "
                f"{shlex.quote(self.remote_terminal1_log)} 2>/dev/null || true"
            ),
            timeout=15.0,
            check=False,
        )
        return result.stdout.strip()

    def start_terminal2(self) -> None:
        command = self.ssh_command(self.terminal2_remote_command())
        log_path = self.output_dir / "terminal2.log"
        handle = log_path.open("wb")
        self.event("terminal2_starting", command=shell_join(command), log=str(log_path))
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        self.terminal2 = ManagedProcess("terminal2", process, handle)
        self.started_components.append(
            "navigation_terminal_2_planner_operator_interlock"
        )
        time.sleep(3.0)
        if process.poll() is not None:
            handle.flush()
            text = log_path.read_text(encoding="utf-8", errors="replace")
            raise OrchestrationError(
                f"terminal 2 exited during startup (rc={process.returncode}):\n{text[-3000:]}"
            )
        self.event("terminal2_process_alive")
        print("[two-host] 终端 2 已启动；控制台初始急停锁定、运动未解锁。", flush=True)

    def start_shadow(self) -> None:
        command = ["bash", str(ROOT / "tools" / "run_g1_navigation_shadow.sh")]
        environment = os.environ.copy()
        environment.update(
            {
                "DURATION_SEC": str(self.args.duration_sec),
                "OUTPUT_DIR": str(self.shadow_dir),
            }
        )
        log_path = self.output_dir / "shadow_bridge.log"
        handle = log_path.open("wb")
        self.event("shadow_starting", command=shell_join(command), log=str(log_path))
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        self.shadow = ManagedProcess("shadow", process, handle)
        self.started_components.append("local_dream_shadow_bridge")

    def wait_for_shadow_ready(self) -> dict[str, Any]:
        assert self.shadow is not None
        summary_path = self.shadow_dir / "summary.json"
        log_path = self.output_dir / "shadow_bridge.log"
        deadline = time.monotonic() + self.args.shadow_ready_timeout_sec
        last_reasons: list[str] = []
        while time.monotonic() < deadline:
            returncode = self.shadow.poll()
            if returncode is not None:
                tail = ""
                try:
                    tail = "\n".join(
                        log_path.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines()[-80:]
                    )
                except OSError:
                    pass
                raise OrchestrationError(
                    f"local shadow bridge exited before readiness (rc={returncode}):"
                    f"\n{tail}"
                )
            summary = read_json(summary_path)
            if summary is not None:
                violations = safety_violations(summary)
                readiness = summary.get("readiness", {})
                last_reasons = list(readiness.get("reasons") or [])
                complete_safety = (
                    readiness.get("emergency_stop") is not None
                    and readiness.get("auto_enable") is not None
                )
                if complete_safety and violations:
                    raise OrchestrationError(
                        "unsafe terminal 2 state during startup: "
                        + ", ".join(violations)
                    )
                if readiness.get("ok") is True and not violations:
                    self.event("shadow_ready", readiness=readiness)
                    print(
                        "[two-host] 影子链路已就绪：急停=true、auto-enable=false；"
                        "仅生成 would-send，不发布目标。",
                        flush=True,
                    )
                    return summary
            time.sleep(0.5)
        raise OrchestrationError(
            "shadow readiness timeout; last reasons=" + ",".join(last_reasons)
        )

    def assert_forbidden_components_absent(self) -> None:
        nav_script = "\n".join(
            (
                "python3 - <<'PY'",
                "import json",
                "import os",
                "from pathlib import Path",
                f"patterns = {FORBIDDEN_NAV_PATTERNS!r}",
                "protected = set()",
                "cursor = os.getpid()",
                "while cursor > 1 and cursor not in protected:",
                "    protected.add(cursor)",
                "    try:",
                "        suffix = Path(f'/proc/{cursor}/stat').read_text().rsplit(')', 1)[1].split()",
                "        cursor = int(suffix[1])",
                "    except (FileNotFoundError, PermissionError, ValueError, IndexError):",
                "        break",
                "found = []",
                "for path in Path('/proc').glob('[0-9]*/cmdline'):",
                "    if int(path.parent.name) in protected:",
                "        continue",
                "    try:",
                "        command = path.read_bytes().replace(b'\\0', b' ').decode(errors='replace')",
                "    except (FileNotFoundError, PermissionError, ProcessLookupError):",
                "        continue",
                "    if any(pattern in command for pattern in patterns):",
                "        found.append({'pid': int(path.parent.name), 'command': command})",
                "print(json.dumps(found))",
                "PY",
            )
        )
        nav_result = self.capture(self.ssh_command(self._remote_bash(nav_script)))
        try:
            nav_found = json.loads(nav_result.stdout.strip() or "[]")
        except json.JSONDecodeError as exc:
            raise OrchestrationError("could not audit forbidden navigation processes") from exc

        nx_script = "\n".join(
            (
                "python3 - <<'PY'",
                "import json, os",
                "from pathlib import Path",
                "found = []",
                "for path in Path('/proc').glob('[0-9]*/exe'):",
                "    try:",
                "        executable = os.path.realpath(path)",
                "    except (FileNotFoundError, PermissionError, ProcessLookupError):",
                "        continue",
                f"    if Path(executable).name == {FORBIDDEN_NX_EXECUTABLE!r}:",
                "        pid = int(path.parent.name)",
                "        try:",
                "            command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\\0', b' ').decode(errors='replace')",
                "        except (FileNotFoundError, PermissionError, ProcessLookupError):",
                "            command = ''",
                "        try:",
                "            environment = Path(f'/proc/{pid}/environ').read_bytes().split(b'\\0')",
                "            ssh_connection = next((item.split(b'=', 1)[1].decode(errors='replace') for item in environment if item.startswith(b'SSH_CONNECTION=')), '')",
                "        except (FileNotFoundError, PermissionError, ProcessLookupError, StopIteration):",
                "            ssh_connection = ''",
                "        found.append({'pid': pid, 'executable': executable, 'command': command, 'ssh_connection': ssh_connection})",
                "print(json.dumps(found))",
                "PY",
            )
        )
        nx_result = self.capture(self.nx_ssh_command(self._remote_bash(nx_script)))
        try:
            nx_found = json.loads(nx_result.stdout.strip() or "[]")
        except json.JSONDecodeError as exc:
            raise OrchestrationError("could not audit NX SONIC process state") from exc
        if nav_found or nx_found:
            raise OrchestrationError(
                f"forbidden terminal 3/4, Token, or SONIC process found: "
                f"nav={nav_found}, nx={nx_found}"
            )
        self.event("forbidden_components_absent", nav=nav_found, nx=nx_found)

    def monitor(self) -> None:
        assert self.shadow is not None and self.terminal1 is not None
        assert self.terminal2 is not None
        summary_path = self.shadow_dir / "summary.json"
        data_loss_since: float | None = None
        while True:
            shadow_rc = self.shadow.poll()
            if shadow_rc is not None:
                if shadow_rc != 0:
                    raise OrchestrationError(
                        f"local shadow bridge exited with rc={shadow_rc}"
                    )
                self.event("shadow_duration_complete")
                return
            for component in (self.terminal1, self.terminal2):
                returncode = component.poll()
                if returncode is not None:
                    raise OrchestrationError(
                        f"{component.name} exited unexpectedly (rc={returncode})"
                    )
            summary = read_json(summary_path)
            if summary is not None:
                violations = safety_violations(summary)
                if violations:
                    raise OrchestrationError(
                        "safety contract violated: " + ", ".join(violations)
                    )
                readiness = summary.get("readiness", {})
                if readiness.get("ok") is True:
                    if data_loss_since is not None:
                        self.event(
                            "data_streams_recovered",
                            outage_sec=time.monotonic() - data_loss_since,
                        )
                    data_loss_since = None
                else:
                    if data_loss_since is None:
                        data_loss_since = time.monotonic()
                        self.event(
                            "data_streams_degraded",
                            reasons=readiness.get("reasons", []),
                        )
                    elif time.monotonic() - data_loss_since > self.args.data_loss_grace_sec:
                        raise OrchestrationError(
                            "navigation data remained unhealthy for more than "
                            f"{self.args.data_loss_grace_sec:.1f}s: "
                            + ",".join(readiness.get("reasons", []))
                        )
            time.sleep(0.5)

    def fetch_terminal1_log(self) -> None:
        if not self.output_dir.exists():
            return
        destination = self.output_dir / "terminal1.log"
        source = f"{self.nav_target}:{self.remote_terminal1_log}"
        command = [
            "scp",
            "-i",
            str(Path(self.args.nav_ssh_key).expanduser()),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            source,
            str(destination),
        ]
        self.capture(command, timeout=30.0, check=False)

    def cleanup(self) -> None:
        self.event("shutdown_started")
        started_any_component = any(
            component is not None
            for component in (self.shadow, self.terminal2, self.terminal1)
        )
        # Reverse startup order: local observer, terminal 2, then terminal 1.
        if self.shadow is not None:
            self.shadow.stop(timeout=8.0)
        if self.terminal2 is not None:
            self.terminal2.stop(timeout=15.0)
        if self.terminal1 is not None:
            self.terminal1.stop(timeout=30.0)

        if started_any_component:
            cleanup_script = (
                f"cd {shlex.quote(self.args.remote_root)} && "
                "bash g1pilot_ros/scripts/cleanup_navigation_runtime.sh --execute"
            )
            cleanup_result = self.capture(
                self.ssh_command(cleanup_script), timeout=30.0, check=False
            )
            self.event(
                "remote_cleanup_finished",
                returncode=cleanup_result.returncode,
                output=cleanup_result.stdout[-4000:],
            )
            self.fetch_terminal1_log()

    def write_summary(self) -> None:
        if not self.output_dir.exists():
            return
        shadow_summary = read_json(self.shadow_dir / "summary.json")
        payload = {
            "schema_version": "g1_navigation_two_host_shadow/v1",
            "outcome": self.outcome,
            "error": self.error or None,
            "started_wall_time": self.started_wall,
            "finished_wall_time": time.time(),
            "duration_requested_sec": self.args.duration_sec,
            "hosts": {
                "perception": os.uname().nodename,
                "navigation": self.args.nav_host,
                "nx": self.args.nx_host,
            },
            "started_components": list(self.started_components),
            "forbidden_components_not_started": [
                "terminal_3_token_adapter",
                "terminal_4_sonic_controller",
                "Token",
                "SONIC",
            ],
            "motion_control": False,
            "required_safety_state": {
                "emergency_stop": True,
                "auto_enable": False,
            },
            "preflight": self.preflight,
            "remote_run_dir": self.remote_run_dir,
            "shadow_summary": shadow_summary,
        }
        temporary = self.summary_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.summary_path)

    def print_dry_run(self) -> None:
        print("[two-host] read-only preflight passed")
        print("[two-host] terminal 1:")
        print(
            "  "
            + shell_join(
                self.ssh_command(
                    self.terminal1_remote_command(), tty=True, forward_agent=True
                )
            )
        )
        print("[two-host] terminal 2:")
        print("  " + shell_join(self.ssh_command(self.terminal2_remote_command())))
        print("[two-host] local shadow:")
        print(
            "  DURATION_SEC="
            f"{self.args.duration_sec:g} OUTPUT_DIR={shlex.quote(str(self.shadow_dir))} "
            "bash tools/run_g1_navigation_shadow.sh"
        )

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
            self.preflight_checks()
            self.start_terminal1()
            self.start_terminal2()
            self.start_shadow()
            self.wait_for_shadow_ready()
            self.assert_forbidden_components_absent()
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
            print(f"[two-host] FAIL-CLOSED: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            self.cleanup()
            self.write_summary()
            if self.events_handle is not None:
                self.events_handle.close()
                self.events_handle = None
            print(f"[two-host] report: {self.summary_path}", flush=True)


def main() -> int:
    args = parse_args()
    orchestrator = TwoHostShadowOrchestrator(args)
    try:
        return orchestrator.run()
    except OrchestrationError as exc:
        print(f"[two-host] preflight failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
