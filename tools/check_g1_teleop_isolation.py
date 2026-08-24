#!/usr/bin/env python3
"""Fail closed when a reachable navigation workstation can still control G1.

Manual-teleoperation mode does not start or stop anything on the navigation
workstation.  This preflight is deliberately read-only: it proves that old
terminal 1/2/3/4, Token, and SONIC launchers are absent before the perception
stack is allowed to start.  An unreachable workstation is not treated as
proof of safety because it may still have a separate path to the robot.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


PROCESS_MARKERS = (
    "run_nx_perception.sh",
    "run_sonic_rviz.sh",
    "navigation_sonic.launch.py",
    "dijkstra_planner.py",
    "operator_console.py",
    "run_token_navigation_adapter.sh",
    "sonic_token_navigation_controller.py",
    "run_nx_sonic_navigation.sh",
    "g1_deploy_onnx_ref",
)
NX_PROCESS_MARKERS = (
    "g1_deploy_onnx_ref",
    "nx_perception_mode=navigation",
    "run_nx_perception.sh",
)
READY_MARKER_PREFIX = "/tmp/sonic_token_navigation_real_ready_"
REMOTE_PROBE = r"""python3 - <<'PY'
import json
from pathlib import Path

markers = (
    'run_nx_perception.sh',
    'run_sonic_rviz.sh',
    'navigation_sonic.launch.py',
    'dijkstra_planner.py',
    'operator_console.py',
    'run_token_navigation_adapter.sh',
    'sonic_token_navigation_controller.py',
    'run_nx_sonic_navigation.sh',
    'g1_deploy_onnx_ref',
)
matches = []
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        command = path.read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    found = [marker for marker in markers if marker in command]
    if found:
        matches.append({'pid': int(path.parent.name), 'markers': found, 'command': command})
ready = sorted(str(path) for path in Path('/tmp').glob('sonic_token_navigation_real_ready_*'))
print(json.dumps({'processes': matches, 'ready_markers': ready}, ensure_ascii=False))
PY
"""


@dataclass(frozen=True)
class IsolationResult:
    state: str
    processes: tuple[dict[str, object], ...] = ()
    ready_markers: tuple[str, ...] = ()
    nx_processes: tuple[dict[str, object], ...] = ()
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.state == "clean"

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "dream/g1-teleop-navigation-isolation/v1",
            "ok": self.ok,
            "state": self.state,
            "processes": list(self.processes),
            "ready_markers": list(self.ready_markers),
            "nx_processes": list(self.nx_processes),
            "detail": self.detail or None,
            "probe_is_read_only": True,
        }


def classify_ssh_failure(output: str) -> IsolationResult:
    lowered = output.lower()
    unreachable_tokens = (
        "no route to host",
        "network is unreachable",
        "connection timed out",
        "operation timed out",
        "connection refused",
    )
    if any(token in lowered for token in unreachable_tokens):
        return IsolationResult(
            state="isolated_unreachable",
            detail="navigation workstation is unreachable from this host",
        )
    return IsolationResult(state="probe_failed", detail=output[-2000:].strip())


def parse_probe(stdout: str) -> IsolationResult:
    try:
        payload = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        return IsolationResult(state="probe_failed", detail=f"invalid probe response: {exc}")
    if not isinstance(payload, dict):
        return IsolationResult(state="probe_failed", detail="probe response is not an object")
    processes = tuple(
        item for item in payload.get("processes", []) if isinstance(item, dict)
    )
    ready_markers = tuple(
        str(item) for item in payload.get("ready_markers", [])
        if str(item).startswith(READY_MARKER_PREFIX)
    )
    state = "stale_navigation_control" if processes or ready_markers else "clean"
    return IsolationResult(
        state=state,
        processes=processes,
        ready_markers=ready_markers,
    )


def parse_nx_process_listing(stdout: str) -> tuple[dict[str, object], ...]:
    matches: list[dict[str, object]] = []
    for line in stdout.splitlines():
        command = line.strip()
        lowered = command.lower()
        found = [marker for marker in NX_PROCESS_MARKERS if marker in lowered]
        if found:
            fields = command.split(None, 1)
            try:
                pid = int(fields[0])
            except (IndexError, ValueError):
                pid = -1
            matches.append({"pid": pid, "markers": found, "command": command})
    return tuple(matches)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav-host", default="192.168.0.194")
    parser.add_argument("--nav-user", default="lgj_4090")
    parser.add_argument("--nav-ssh-key", type=Path, default=Path("/home/dream/.ssh/id_ed25519"))
    parser.add_argument("--g1-ssh", default="g1-dream")
    parser.add_argument("--connect-timeout-sec", type=int, default=5)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)

    key = args.nav_ssh_key.expanduser()
    if not key.is_file():
        result = IsolationResult(state="probe_failed", detail=f"SSH key missing: {key}")
    else:
        command = [
            "ssh",
            "-i",
            str(key),
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={max(1, args.connect_timeout_sec)}",
            "-o",
            "ServerAliveInterval=3",
            "-o",
            "ServerAliveCountMax=1",
            f"{args.nav_user}@{args.nav_host}",
            "bash",
            "--noprofile",
            "--norc",
            "-s",
        ]
        try:
            completed = subprocess.run(
                command,
                input=REMOTE_PROBE,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=max(8, args.connect_timeout_sec + 5),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            result = IsolationResult(
                state="isolated_unreachable",
                detail=f"navigation workstation probe timed out after {exc.timeout}s",
            )
        else:
            result = (
                parse_probe(completed.stdout or "")
                if completed.returncode == 0
                else classify_ssh_failure(completed.stdout or "")
            )

    # A workstation shell may exit before its SSH child on NX.  That orphan
    # can still own and later stop the shared FAST-LIO containers, so the NX
    # process table is part of the same isolation proof.
    if result.ok:
        nx_command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={max(1, args.connect_timeout_sec)}",
            "-o",
            "ServerAliveInterval=3",
            "-o",
            "ServerAliveCountMax=1",
            args.g1_ssh,
            "ps -eo pid=,comm=,args=",
        ]
        try:
            nx_completed = subprocess.run(
                nx_command,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=max(8, args.connect_timeout_sec + 5),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            result = IsolationResult(
                state="nx_probe_failed",
                detail=f"G1 NX process probe timed out after {exc.timeout}s",
            )
        else:
            if nx_completed.returncode != 0:
                result = IsolationResult(
                    state="nx_probe_failed",
                    detail=(nx_completed.stdout or "")[-2000:].strip(),
                )
            else:
                nx_processes = parse_nx_process_listing(nx_completed.stdout or "")
                if nx_processes:
                    result = IsolationResult(
                        state="stale_nx_navigation_control",
                        nx_processes=nx_processes,
                    )

    payload = result.to_dict()
    if args.report:
        report = args.report.expanduser().resolve()
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, ensure_ascii=False))
    if result.state == "clean":
        print("[teleop-isolation] 导航主机在线，未发现终端 1/2/3/4、Token 或 SONIC 残留。")
        return 0
    if result.state == "isolated_unreachable":
        print(
            "[teleop-isolation] FAIL-CLOSED: 导航主机不可达，无法证明旧运控会话已退出；"
            "它仍可能通过其他网络连接 G1。",
            file=sys.stderr,
        )
        return 4
    if result.state == "stale_navigation_control":
        print(
            "[teleop-isolation] FAIL-CLOSED: 导航主机仍有旧导航/运控会话；"
            "请保持实体急停并先正常退出该会话。检查器不会自动杀进程。",
            file=sys.stderr,
        )
        return 3
    if result.state == "stale_nx_navigation_control":
        print(
            "[teleop-isolation] FAIL-CLOSED: G1 NX 上仍有导航终端 1 或 "
            "SONIC；该会话可能重置/停止 FAST-LIO。请与导航组协调退出后重试。",
            file=sys.stderr,
        )
        return 3
    print(
        "[teleop-isolation] FAIL-CLOSED: 无法证明导航主机处于隔离状态："
        + result.detail,
        file=sys.stderr,
    )
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
