#!/usr/bin/env python3
"""Run the reviewed double-table mission from the perception workstation.

All shell commands originate here. Navigation processes still execute on the
navigation workstation/NX over SSH. Physical safety, Token's two Enter stages,
direction validation, operator unlock, and final dispatch remain explicit
human gates.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from g1_navigation_two_host_active import (  # noqa: E402
    DIRECTION_ATTESTATION,
    DEFAULT_NAV_PYTHON,
    REAL_CONTROL_ACK,
    TwoHostActiveOrchestrator,
)
from g1_navigation_two_host_shadow import (  # noqa: E402
    DEFAULT_REMOTE_ROOT,
    ManagedProcess,
    OrchestrationError,
    parse_environment,
    read_json,
)


LIVE_ACK = "OFFICIAL_HIGH_LEVEL_API_AND_PHYSICAL_ESTOP_READY"
ROUTE_ACK = "SESSION_MAP_DOUBLE_TABLE_ROUTES_READY"
DISPATCH_ACK = "DISPATCH_DOUBLE_TABLE_MISSION"
AUTOMATIC_INSPECTION_ACK = (
    "BIG_TABLE_ONE_VIEW_AUTONOMY_WITH_PHYSICAL_ESTOP_READY"
)
DOUBLE_TABLE_AUTOMATIC_INSPECTION_ACK = (
    "DOUBLE_TABLE_1_PLUS_1_AUTONOMY_WITH_PHYSICAL_ESTOP_READY"
)


def stale_terminal1_archive_script() -> str:
    """Return the NX-side, data-preserving map archive command."""

    return "\n".join(
        (
            "set -Eeuo pipefail",
            "src=/home/dev/g1_lidar_export",
            'stamp="$(date +%Y%m%d_%H%M%S)"',
            'dst="/home/dev/g1_lidar_export_archive/${stamp}_before_dream_test_restart"',
            'mkdir -p "$dst"',
            "for name in lidar_nav_map_latest.pgm lidar_nav_map_latest.yaml lidar_nav_map_latest.json; do",
            '  if [[ -f "$src/$name" ]]; then cp -a "$src/$name" "$dst/$name"; fi',
            "done",
            "printf '__ARCHIVE__=%s\\n' \"$dst\"",
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-sec", type=float, default=1800.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--complete-output-dir", required=True)
    parser.add_argument("--dispatch-enable-file", required=True)
    parser.add_argument("--keepouts", required=True)
    parser.add_argument("--allow-unreviewed-2d-map-test", action="store_true")
    parser.add_argument("--require-existing-terminal1-test-map", action="store_true")
    parser.add_argument("--allow-stale-terminal1-restart-test", action="store_true")
    parser.add_argument("--nav-host", default="192.168.0.194")
    parser.add_argument("--nav-user", default="lgj_4090")
    parser.add_argument("--nav-ssh-key", default="/home/dream/.ssh/id_ed25519")
    parser.add_argument("--nx-host", default="192.168.0.240")
    parser.add_argument("--nx-user", default="dev")
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument(
        "--navigation-project-root",
        default="/opt/sonic_wbc/GR00T-WholeBodyControl",
    )
    parser.add_argument("--nav-python", default=DEFAULT_NAV_PYTHON)
    parser.add_argument("--real-control-ack", default="")
    parser.add_argument("--terminal1-ready-timeout-sec", type=float, default=240.0)
    parser.add_argument("--terminal3-ready-timeout-sec", type=float, default=30.0)
    parser.add_argument("--terminal4-ready-timeout-sec", type=float, default=180.0)
    parser.add_argument("--token-pose-ready-timeout-sec", type=float, default=600.0)
    parser.add_argument("--direction-validation-timeout-sec", type=float, default=900.0)
    parser.add_argument("--direction-validation-record", default="")
    parser.add_argument("--automatic-inspection-ack", default="")
    parser.add_argument(
        "--automatic-dispatch-ready-timeout-sec", type=float, default=300.0
    )
    parser.add_argument("--complete-ready-timeout-sec", type=float, default=900.0)
    parser.add_argument("--data-loss-grace-sec", type=float, default=3.0)
    parser.add_argument("--goal-timeout-sec", type=float, default=240.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    # Attributes consumed by the inherited, already field-tested safety code.
    args.map_session_id = Path(args.complete_output_dir).name
    args.handoff_manifest = ""
    args.inspection_hold_file = str(
        Path(args.complete_output_dir) / "semantic" / "inspection_hold_latest.json"
    )
    args.no_require_inspection_hold_handshake = False
    args.shadow_ready_timeout_sec = 120.0
    return args


class ReviewedAllFromPerceptionHost(TwoHostActiveOrchestrator):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.complete_output_dir = Path(args.complete_output_dir).expanduser().resolve()
        self.complete_stack: ManagedProcess | None = None
        self.complete_stack_report: dict[str, Any] = {}
        self.dispatch_created = False
        self.reuse_existing_terminal1 = False
        self.stale_terminal2_nodes: list[str] = []
        self.reuse_existing_nx_mapping = False
        self.reuse_terminal1_script = ""

    @property
    def automatic_inspection_enabled(self) -> bool:
        return self.args.automatic_inspection_ack in {
            AUTOMATIC_INSPECTION_ACK,
            DOUBLE_TABLE_AUTOMATIC_INSPECTION_ACK,
        }

    def terminal1_remote_command(self) -> str:
        launch_script = (
            self.reuse_terminal1_script
            if self.reuse_existing_nx_mapping and self.reuse_terminal1_script
            else "G1-Nav-master/scripts/run_nx_perception.sh"
        )
        script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"mkdir -p {shlex.quote(self.remote_run_dir)}",
                f"exec >> {shlex.quote(self.remote_terminal1_log)} 2>&1",
                f"cd {shlex.quote(self.args.navigation_project_root)}",
                f"export NX_HOST={shlex.quote(self.args.nx_host)}",
                f"export NX_USER={shlex.quote(self.args.nx_user)}",
                "export NX_PERCEPTION_MODE=navigation",
                "export NX_REFUSE_EXISTING_SONIC=true",
                "export ROS_DOMAIN_ID=50",
                f"exec bash {shlex.quote(launch_script)}",
            )
        )
        return self._remote_bash(script)

    def probe_existing_nx_mapping(self) -> None:
        if not self.args.allow_unreviewed_2d_map_test or self.reuse_existing_terminal1:
            return
        script = """python3 - <<'PY'
import json, os, time
from datetime import datetime
from pathlib import Path
meta_path = Path('/home/dev/g1_lidar_export/lidar_nav_map_latest.json')
markers = {
    'livox': 'livox_ros_driver2_node',
    'faster_lio': 'run_mapping_online',
    'octomap': 'octomap_server_node',
    'exporter': 'g1_occupancy_grid_exporter.py',
    'http': 'http.server 8766',
}
found = set()
processes = {}
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        pid = int(path.parent.name)
        command = path.read_bytes().replace(b'\\0', b' ').decode(errors='replace')
        suffix = (path.parent / 'stat').read_text().rsplit(')', 1)[1].split()
        processes[pid] = (int(suffix[1]), command)
    except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError, IndexError):
        continue
protected = set()
cursor = os.getpid()
while cursor > 1 and cursor not in protected:
    protected.add(cursor)
    cursor = processes.get(cursor, (1, ''))[0]
for pid, (_ppid, command) in processes.items():
    if pid in protected:
        continue
    for name, marker in markers.items():
        if marker in command: found.add(name)
payload = {'healthy': False, 'process_markers': sorted(found)}
try:
    meta = json.loads(meta_path.read_text())
    updated = datetime.fromisoformat(str(meta['map_updated_at']))
    map_age = time.time() - updated.timestamp()
    payload.update({
        'map_age_sec': map_age,
        'pose_age_sec': meta.get('pose_age_sec'),
        'pose_valid': meta.get('pose_valid'),
        'width': meta.get('width'), 'height': meta.get('height'),
    })
    payload['healthy'] = bool(
        meta.get('pose_valid') is True
        and set(markers).issubset(found)
        and all(
            Path('/home/dev/g1_lidar_export', name).is_file()
            for name in (
                'lidar_nav_map_latest.pgm',
                'lidar_nav_map_latest.yaml',
                'lidar_nav_map_latest.json',
            )
        )
    )
except Exception as exc:
    payload['error'] = str(exc)
print(json.dumps(payload))
PY"""
        result = self.capture(
            self.nx_ssh_command(self._remote_bash(script)), check=False, timeout=12.0
        )
        try:
            payload = json.loads(result.stdout.strip() or "{}")
        except json.JSONDecodeError:
            payload = {"healthy": False, "error": result.stdout[-1000:]}
        self.preflight["existing_nx_mapping_probe"] = payload
        self.reuse_existing_nx_mapping = payload.get("healthy") is True
        if self.reuse_existing_nx_mapping:
            print(
                "[reviewed-all] TEST-ONLY：NX 实时 LiDAR/FAST-LIO 与扩图仍健康；"
                "将只恢复终端 1 relay，不重置当前地图。",
                flush=True,
            )

    def prepare_terminal1_reuse_runtime(self) -> None:
        reuse_dir = f"{self.remote_run_dir}/terminal1_reuse"
        nx_bin = f"/tmp/g1_dream_terminal1_reuse_{self.run_id}/bin"
        nx_wrapper = f"{nx_bin}/sudo"
        self.capture(
            [
                "scp", "-i", str(Path(self.args.nav_ssh_key).expanduser()),
                "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                str(ROOT / "tools/prepare_g1_terminal1_reuse_runtime.py"),
                f"{self.nav_target}:{self.remote_run_dir}/prepare_terminal1_reuse_runtime.py",
            ],
            timeout=20.0,
        )
        self.capture(
            self.nx_ssh_command(f"mkdir -p {shlex.quote(nx_bin)}"), timeout=10.0
        )
        self.capture(
            [
                "scp", "-i", str(Path(self.args.nav_ssh_key).expanduser()),
                "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                str(ROOT / "tools/g1_reuse_existing_mapping_sudo_wrapper.sh"),
                f"{self.nx_target}:{nx_wrapper}",
            ],
            timeout=20.0,
        )
        self.capture(self.nx_ssh_command(f"chmod 700 {shlex.quote(nx_wrapper)}"))
        project = self.args.navigation_project_root
        command = " ".join(
            (
                "/usr/bin/python3",
                shlex.quote(f"{self.remote_run_dir}/prepare_terminal1_reuse_runtime.py"),
                "--source-script", shlex.quote(f"{project}/G1-Nav-master/scripts/run_nx_perception.sh"),
                "--cleanup-script", shlex.quote(f"{project}/G1-Nav-master/scripts/cleanup_navigation_runtime.sh"),
                "--output-dir", shlex.quote(reuse_dir),
                "--nx-wrapper-bin", shlex.quote(nx_bin),
            )
        )
        result = self.capture(self.ssh_command(command), timeout=20.0)
        self.reuse_terminal1_script = result.stdout.strip().splitlines()[-1]
        self.event(
            "terminal1_reuse_runtime_prepared",
            script=self.reuse_terminal1_script,
            nx_wrapper=nx_wrapper,
        )

    def start_terminal1_preserving_existing_mapping(self) -> None:
        """Restore terminal-1 relays without ever restarting FAST-LIO.

        A transient DDS discovery delay must not turn a relay recovery into a
        mapping cold start: doing so changes the odom frame and invalidates the
        reviewed-map transform that is required before any goal can be sent.
        """
        attempts = 3
        errors: list[str] = []
        for attempt in range(1, attempts + 1):
            try:
                self.start_terminal1()
                if attempt > 1:
                    print(
                        f"[reviewed-all] 终端 1 relay 第 {attempt} 次恢复成功；"
                        "FAST-LIO 地图会话始终保留。",
                        flush=True,
                    )
                return
            except OrchestrationError as exc:
                errors.append(str(exc))
                self.event(
                    "terminal1_relay_restore_retry",
                    attempt=attempt,
                    maximum_attempts=attempts,
                    error=str(exc),
                )
                if self.terminal1 is not None:
                    self._stop_managed_safely(self.terminal1, timeout=10.0)
                self.terminal1 = None
                self.started_components = [
                    item
                    for item in self.started_components
                    if item != "navigation_terminal_1_nx_perception"
                ]
                # Re-probe the actual NX owners after each failed relay.  This
                # is read-only and intentionally cannot start/stop mapping.
                self.probe_existing_nx_mapping()
                if not self.reuse_existing_nx_mapping:
                    raise OrchestrationError(
                        "terminal 1 relay restore failed and the existing NX "
                        "mapping owners are no longer healthy; FAST-LIO was not "
                        "cold-started. Last error: " + str(exc)
                    ) from exc
                if attempt < attempts:
                    print(
                        f"[reviewed-all] 终端 1 relay 第 {attempt} 次门禁未通过；"
                        "保留当前 FAST-LIO 地图，等待 DDS 后原地重试。",
                        flush=True,
                    )
                    time.sleep(2.0)
        raise OrchestrationError(
            "terminal 1 relay could not pass continuity after three "
            "non-destructive retries; the existing FAST-LIO map was preserved: "
            + errors[-1]
        )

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
            "ROS_LOCALHOST_ONLY": "0",
            "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
        }
        exports = [
            f"export {key}={shlex.quote(value)}" for key, value in environment.items()
        ]
        script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"cd {shlex.quote(self.args.navigation_project_root)}",
                *exports,
                "exec bash external_navigation_interface/scripts/run_perception_host_navigation.sh",
            )
        )
        return self._remote_bash(script)

    def terminal3_remote_command(self) -> str:
        script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"cd {shlex.quote(self.args.navigation_project_root)}",
                f"export NX_HOST={shlex.quote(self.args.nx_host)}",
                f"export WORKSTATION_HOST={shlex.quote(self.args.nav_host)}",
                f"export NAV_PYTHON={shlex.quote(self.args.nav_python)}",
                "export ROS_DOMAIN_ID=50",
                f"export SONIC_REAL_CONTROL_ACK={REAL_CONTROL_ACK}",
                f"mkdir -p {shlex.quote(self.remote_run_dir)}",
                "bash G1-Nav-master/scripts/run_token_navigation_adapter.sh start "
                f"2>&1 | tee {shlex.quote(self.remote_terminal3_log)}",
            )
        )
        return self._remote_bash(script)

    def terminal4_remote_command(self) -> str:
        script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"cd {shlex.quote(self.args.navigation_project_root)}",
                f"export NX_HOST={shlex.quote(self.args.nx_host)}",
                f"export NX_USER={shlex.quote(self.args.nx_user)}",
                f"export WORKSTATION_HOST={shlex.quote(self.args.nav_host)}",
                "export SONIC_CHECKPOINT=sonic_v1_1",
                "exec bash G1-Nav-master/scripts/run_nx_sonic_navigation.sh",
            )
        )
        return self._remote_bash(script)

    def validate_keepouts(self) -> None:
        path = Path(self.args.keepouts).expanduser().resolve()
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        polygons = payload.get("polygons_reviewed_map") or []
        reviewed = payload.get("operator_reviewed") is True and bool(polygons)
        if not reviewed and not self.args.allow_unreviewed_2d_map_test:
            raise OrchestrationError(
                "reviewed glass/keepout polygons are not operator-approved: "
                + str(path)
            )
        self.preflight["reviewed_keepout_file"] = str(path)
        self.preflight["reviewed_keepout_polygon_count"] = len(polygons)
        self.preflight["reviewed_keepout_gate_passed"] = reviewed
        self.preflight["unreviewed_2d_map_test_override"] = bool(
            self.args.allow_unreviewed_2d_map_test and not reviewed
        )
        if not reviewed:
            print(
                "[reviewed-all] TEST-ONLY：使用现有终端 1 的未审核 2D 图；"
                "玻璃/禁行区没有附加保护。正式验收无效。",
                flush=True,
            )

    def audit_existing_navigation_state(self) -> None:
        nav_script = """python3 - <<'PY'
import json, os
from pathlib import Path
terminal1 = []
forbidden = []
terminal1_markers = ('run_nx_perception.sh', 'nx_perception_mode=navigation')
forbidden_markers = (
    'run_token_navigation_adapter.sh',
    'sonic_token_navigation_controller.py',
    'run_nx_sonic_navigation.sh',
    'g1_deploy_onnx_ref',
)
protected = set()
cursor = os.getpid()
while cursor > 1 and cursor not in protected:
    protected.add(cursor)
    try:
        cursor = int(Path(f'/proc/{cursor}/stat').read_text().rsplit(')', 1)[1].split()[1])
    except (FileNotFoundError, PermissionError, ValueError, IndexError):
        break
for path in Path('/proc').glob('[0-9]*/cmdline'):
    if int(path.parent.name) in protected: continue
    try:
        command = path.read_bytes().replace(b'\\0', b' ').decode(errors='replace').lower()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    item = {'pid': int(path.parent.name), 'command': command[:500]}
    # Terminal 1 embeds its complete cleanup/refusal script in the SSH command
    # line, including names of controllers it explicitly refuses. Classify it
    # first so those safety strings are not mistaken for active SONIC.
    if any(marker in command for marker in terminal1_markers): terminal1.append(item)
    elif any(marker in command for marker in forbidden_markers): forbidden.append(item)
print(json.dumps({'terminal1': terminal1, 'forbidden': forbidden}))
PY"""
        value = json.loads(
            self.capture(self.ssh_command(self._remote_bash(nav_script))).stdout.strip()
            or "{}"
        )
        nx_script = """python3 - <<'PY'
import json, os
from pathlib import Path
found = []
for path in Path('/proc').glob('[0-9]*/exe'):
    try: executable = os.path.realpath(path)
    except (FileNotFoundError, PermissionError, ProcessLookupError): continue
    if Path(executable).name == 'g1_deploy_onnx_ref':
        found.append({'pid': int(path.parent.name), 'executable': executable})
print(json.dumps(found))
PY"""
        nx_control = json.loads(
            self.capture(self.nx_ssh_command(self._remote_bash(nx_script))).stdout.strip()
            or "[]"
        )
        if value.get("forbidden") or nx_control:
            raise OrchestrationError(
                "old Token/SONIC control session is active; keep physical E-stop and stop it first: "
                + json.dumps(
                    {"navigation_host": value.get("forbidden"), "nx": nx_control},
                    ensure_ascii=False,
                )
            )
        nodes_script = """set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
timeout 4 ros2 node list 2>/dev/null || true"""
        nodes = self.capture(
            self.ssh_command(self._remote_bash(nodes_script)), check=False
        ).stdout.splitlines()
        terminal2_names = {
            "/dijkstra_planner",
            "/nav2point_sonic",
            "/g1_map_localization_gateway",
            "/g1_perception_navigation_gateway",
            "/operator_console",
            "/external_navigation_operator_console",
            "/perception_navigation_operator_console",
        }
        collisions = sorted(terminal2_names.intersection(line.strip() for line in nodes))
        # A previous terminal 2 is safe to replace only because Token/SONIC
        # absence was proved above.  The live workflow removes this exact ROS
        # branch after the physical-E-stop acknowledgement; DRY_RUN merely
        # reports the planned replacement and never signals a process.
        self.stale_terminal2_nodes = collisions
        self.reuse_existing_terminal1 = bool(value.get("terminal1"))
        self.preflight["existing_terminal1_reused"] = self.reuse_existing_terminal1
        self.preflight["stale_terminal2_nodes"] = collisions

    def replace_stale_terminal2(self) -> None:
        if not self.stale_terminal2_nodes:
            return
        if self.args.real_control_ack != REAL_CONTROL_ACK:
            raise OrchestrationError(
                "physical E-stop acknowledgement is required before replacing terminal 2"
            )
        print(
            "[reviewed-all] 检测到旧终端 2；Token/SONIC 均不存在。"
            "保持实体急停，正在只清理终端 2，终端 1 感知尽量保留。",
            flush=True,
        )
        project = shlex.quote(self.args.navigation_project_root)
        # Request the independent software stop first.  A broken/orphaned old
        # terminal 2 may have no console to latch it, so the physical E-stop
        # acknowledgement remains the authoritative prerequisite here.
        stop = self.capture(
            self.ssh_command(
                f"cd {project} && ROS_DOMAIN_ID=50 "
                "bash G1-Nav-master/scripts/real_navigation_estop.sh"
            ),
            timeout=15.0,
            check=False,
        )
        self.event(
            "stale_terminal2_estop_requested",
            returncode=stop.returncode,
            output=stop.stdout[-2000:],
        )
        cleanup_script = r"""python3 - <<'PY'
import os, signal, time
from pathlib import Path

patterns = (
    'perception_host_navigation.launch.py',
    '/g1_external_navigation/perception_navigation_gateway',
    '/g1pilot/lib/g1pilot/dijkstra_planner',
    '/g1pilot/lib/g1pilot/nav2point',
    '/g1pilot/lib/g1pilot/operator_console',
    'perception_navigation_local_scan_bridge',
)

def table():
    result = {}
    for item in Path('/proc').glob('[0-9]*'):
        try:
            suffix = (item / 'stat').read_text().rsplit(')', 1)[1].split()
            ppid = int(suffix[1])
            command = (item / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError, IndexError):
            continue
        result[int(item.name)] = (ppid, command)
    return result

processes = table()
protected = set()
cursor = os.getpid()
while cursor > 1 and cursor not in protected:
    protected.add(cursor)
    cursor = processes.get(cursor, (1, ''))[0]
targets = {
    pid for pid, (_ppid, command) in processes.items()
    if pid not in protected and any(pattern in command for pattern in patterns)
}
changed = True
while changed:
    changed = False
    for pid, (ppid, _command) in processes.items():
        if pid not in protected and pid not in targets and ppid in targets:
            targets.add(pid); changed = True
print('terminal2_target_pids=' + ','.join(map(str, sorted(targets))))
remaining = sorted(targets)
for sig, timeout in ((signal.SIGINT, 8.0), (signal.SIGTERM, 4.0), (signal.SIGKILL, 2.0)):
    for pid in remaining:
        try: os.kill(pid, sig)
        except ProcessLookupError: pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = [pid for pid in remaining if Path(f'/proc/{pid}').exists()]
        if not remaining: break
        time.sleep(0.1)
    if not remaining: break
print('terminal2_remaining_pids=' + ','.join(map(str, remaining)))
raise SystemExit(1 if remaining else 0)
PY"""
        cleanup = self.capture(
            self.ssh_command(self._remote_bash(cleanup_script)),
            timeout=20.0,
            check=False,
        )
        self.event(
            "stale_terminal2_replaced",
            returncode=cleanup.returncode,
            output=cleanup.stdout[-3000:],
        )
        if cleanup.returncode != 0:
            raise OrchestrationError(
                "old terminal 2 did not stop cleanly: " + cleanup.stdout[-2000:]
            )
        time.sleep(1.0)
        # Re-audit both process ownership and the DDS graph before starting a
        # replacement. This also refreshes whether terminal 1 survived.
        self.audit_existing_navigation_state()
        self.probe_existing_nx_mapping()
        if self.stale_terminal2_nodes:
            raise OrchestrationError(
                "old terminal-2 nodes remain after scoped cleanup: "
                + ",".join(self.stale_terminal2_nodes)
            )

    def verify_existing_terminal1(self) -> None:
        script = """set -Eeuo pipefail
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DISABLE_DAEMON=1
for topic in /localization/odom_nav /cloud_registered_body_nav /g1_lidar_slam/map_nav; do
  ready=0
  for _ in $(seq 1 12); do
    if timeout 3 ros2 topic echo --once "$topic" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if [[ "$ready" != 1 ]]; then
    echo "__TERMINAL1_MISSING__=$topic"
    exit 4
  fi
done
echo __TERMINAL1_STREAMS_READY__"""
        result = self.capture(
            self.ssh_command(self._remote_bash(script)), timeout=50.0, check=False
        )
        if result.returncode != 0 or "__TERMINAL1_STREAMS_READY__" not in result.stdout:
            missing = [
                line.split("=", 1)[1]
                for line in result.stdout.splitlines()
                if line.startswith("__TERMINAL1_MISSING__=")
            ]
            raise OrchestrationError(
                "existing terminal 1 shell is alive but ROS streams are stale/missing: "
                + (",".join(missing) if missing else result.stdout[-1000:])
            )
        self.started_components.append("reused_navigation_terminal_1_nx_perception")
        print(
            "[reviewed-all] 已复用现有终端 1；odom/cloud/map 三路只读门禁通过。",
            flush=True,
        )

    def recover_stale_terminal1_for_test(self) -> None:
        if not self.args.allow_stale_terminal1_restart_test:
            raise OrchestrationError("stale terminal 1 restart is not authorized")
        print(
            "[reviewed-all] TEST-ONLY：终端 1 壳进程存活但数据已失效；"
            "先备份旧 PGM，再冷启动实时 LiDAR/FAST-LIO。",
            flush=True,
        )
        archive_script = stale_terminal1_archive_script()
        archive = self.capture(
            self.nx_ssh_command(self._remote_bash(archive_script)),
            timeout=15.0,
        )
        archive_lines = [
            line.split("=", 1)[1]
            for line in archive.stdout.splitlines()
            if line.startswith("__ARCHIVE__=")
        ]
        self.preflight["stale_terminal1_map_archive"] = (
            archive_lines[-1] if archive_lines else ""
        )
        cleanup = self.capture(
            self.ssh_command(
                f"cd {shlex.quote(self.args.navigation_project_root)} && "
                "ROS_DOMAIN_ID=50 bash G1-Nav-master/scripts/cleanup_navigation_runtime.sh --execute"
            ),
            timeout=40.0,
            check=False,
        )
        self.event(
            "stale_terminal1_cleanup_finished",
            returncode=cleanup.returncode,
            output=cleanup.stdout[-3000:],
        )
        if cleanup.returncode != 0:
            raise OrchestrationError(
                "stale terminal 1 cleanup failed: " + cleanup.stdout[-2000:]
            )
        self.terminal1 = None
        self.reuse_existing_terminal1 = False
        self.started_components = [
            item
            for item in self.started_components
            if item != "reused_navigation_terminal_1_nx_perception"
        ]
        print(
            "[reviewed-all] 旧地图已备份；即将从本机弹出新的终端 1。"
            "如提示，请由现场操作者安全输入 NX sudo 密码；不要写入脚本或日志。",
            flush=True,
        )

    def preflight_checks(self) -> None:
        self.validate_keepouts()
        if not self.args.dry_run and self.args.real_control_ack != REAL_CONTROL_ACK:
            raise OrchestrationError(
                "real motion acknowledgement missing; required " + REAL_CONTROL_ACK
            )
        if self.dispatch_enable_file.exists():
            raise OrchestrationError(
                f"dispatch gate already exists before startup: {self.dispatch_enable_file}"
            )
        key = Path(self.args.nav_ssh_key).expanduser()
        if not key.is_file():
            raise OrchestrationError(f"navigation SSH key not found: {key}")
        if not self.args.dry_run and not os.environ.get("DISPLAY"):
            raise OrchestrationError("local DISPLAY is unavailable for terminal 1/3 windows")
        if not self.args.dry_run and shutil.which("gnome-terminal") is None:
            raise OrchestrationError("local gnome-terminal is required for terminal 1/3 windows")
        if not self.args.dry_run and not sys.stdin.isatty():
            raise OrchestrationError("the integrated safety workflow requires an interactive TTY")

        project = shlex.quote(self.args.navigation_project_root)
        probe_script = "\n".join(
            (
                "set -Eeuo pipefail",
                f"cd {project}",
                "files=(",
                " G1-Nav-master/scripts/run_nx_perception.sh",
                " G1-Nav-master/scripts/run_token_navigation_adapter.sh",
                " G1-Nav-master/scripts/run_nx_sonic_navigation.sh",
                " G1-Nav-master/scripts/real_navigation_estop.sh",
                " external_navigation_interface/scripts/run_perception_host_navigation.sh",
                " G1-Nav-master/g1pilot/navigation/dijkstra_planner.py",
                " G1-Nav-master/g1pilot/navigation/nav2point.py",
                " G1-Nav-master/g1pilot/operator_console.py",
                ")",
                "for path in \"${files[@]}\"; do test -f \"$path\"; done",
                "for path in \"${files[@]:0:5}\"; do bash -n \"$path\"; done",
                "printf 'uid=%s\\n' \"$(id -u)\"",
                "printf 'commit=%s\\n' \"$(git rev-parse HEAD)\"",
                "digest=\"$(sha256sum \"${files[@]}\" | sha256sum | awk '{print $1}')\"",
                "printf 'runtime_sha256=%s\\n' \"$digest\"",
            )
        )
        probe = self.capture(self.ssh_command(self._remote_bash(probe_script)))
        probe_lines = [line.strip() for line in probe.stdout.splitlines() if line.strip()]
        uid_values = [line.split("=", 1)[1] for line in probe_lines if line.startswith("uid=")]
        hash_values = [
            line.split("=", 1)[1]
            for line in probe_lines
            if line.startswith("runtime_sha256=")
        ]
        commit_values = [
            line.split("=", 1)[1]
            for line in probe_lines
            if line.startswith("commit=")
        ]
        if not uid_values or not hash_values or len(hash_values[-1]) != 64:
            raise OrchestrationError("could not fingerprint current navigation source")
        nav_uid = int(uid_values[-1])

        forwarded_probe = (
            "ssh -o BatchMode=yes -o ConnectTimeout=6 "
            "-o StrictHostKeyChecking=accept-new "
            f"{shlex.quote(self.nx_target)} true"
        )
        if self.capture(
            self.ssh_command(forwarded_probe, forward_agent=True), check=False
        ).returncode != 0:
            raise OrchestrationError("forwarded SSH authentication to NX failed")
        if self.capture(self.nx_ssh_command("true"), check=False).returncode != 0:
            raise OrchestrationError("direct read-only SSH probe to NX failed")

        environment_result = self.capture(
            self.ssh_command("systemctl --user show-environment")
        )
        environment = parse_environment(environment_result.stdout)
        display = environment.get("DISPLAY", "")
        xauthority = environment.get("XAUTHORITY", "")
        if not display or not xauthority:
            raise OrchestrationError(
                "navigation workstation has no discoverable DISPLAY/XAUTHORITY"
            )
        display_probe = self.capture(
            self.ssh_command(
                "env "
                f"DISPLAY={shlex.quote(display)} "
                f"XAUTHORITY={shlex.quote(xauthority)} xdpyinfo >/dev/null"
            ),
            check=False,
        )
        if display_probe.returncode != 0:
            raise OrchestrationError("navigation operator display is not accessible")
        self.audit_existing_navigation_state()
        self.probe_existing_nx_mapping()
        sudo_probe = self.capture(
            self.nx_ssh_command("sudo -n true >/dev/null 2>&1"), check=False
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
            "current_navigation_source_direct_execution": True,
            "remote_navigation_commit": commit_values[-1] if commit_values else "",
            "remote_navigation_runtime_sha256": hash_values[-1],
            "reviewed_keepout_file": self.preflight.get("reviewed_keepout_file"),
            "reviewed_keepout_polygon_count": self.preflight.get(
                "reviewed_keepout_polygon_count"
            ),
            "reviewed_keepout_gate_passed": self.preflight.get(
                "reviewed_keepout_gate_passed"
            ),
            "unreviewed_2d_map_test_override": self.preflight.get(
                "unreviewed_2d_map_test_override"
            ),
            "existing_terminal1_reused": self.reuse_existing_terminal1,
            "stale_terminal2_nodes": list(self.stale_terminal2_nodes),
            "reuse_existing_nx_mapping": self.reuse_existing_nx_mapping,
            "existing_nx_mapping_probe": self.preflight.get(
                "existing_nx_mapping_probe"
            ),
        }
        if not self.args.dry_run:
            self.capture(
                self.ssh_command(f"mkdir -p {shlex.quote(self.remote_run_dir)}")
            )
        self.event("preflight_passed", **self.preflight)

    def arm_token_gate(self) -> None:
        script = (
            f"cd {shlex.quote(self.args.navigation_project_root)} && "
            "ROS_DOMAIN_ID=50 bash "
            "G1-Nav-master/scripts/run_token_navigation_adapter.sh arm"
        )
        result = self.capture(self.ssh_command(script), timeout=20.0)
        if "Init Done gate released" not in result.stdout:
            raise OrchestrationError(
                "terminal 3 arm did not confirm Init Done gate: "
                + result.stdout.strip()
            )
        print(
            "[reviewed-all] 请转到本机弹出的‘G1 导航终端 3 · Token’："
            "完成两次 Enter，并等待 POSE stand complete。",
            flush=True,
        )
        self.event("token_init_gate_released")

    def request_remote_estop(self) -> bool:
        if not any(
            component is not None
            for component in (self.terminal2, self.terminal3, self.terminal4)
        ):
            return True
        command = (
            f"cd {shlex.quote(self.args.navigation_project_root)} && "
            "ROS_DOMAIN_ID=50 bash G1-Nav-master/scripts/real_navigation_estop.sh"
        )
        result = self.capture(
            self.ssh_command(command), timeout=15.0, check=False
        )
        self.event(
            "remote_estop_request_finished",
            returncode=result.returncode,
            output=result.stdout[-3000:],
        )
        return result.returncode == 0

    def wait_route_scan_confirmation(self) -> None:
        print(
            "\n[reviewed-all] 终端 1/专用终端 2 已从本机启动，软件急停仍锁定。\n"
            "请检查当前 FAST-LIO 图；若尚未覆盖‘当前位置→大桌一视角→小桌一视角’，"
            "先用独立遥控器完成路线预扫，且不要重启终端 1。\n"
            f"确认连续已知自由区已经覆盖后，在本终端输入：{ROUTE_ACK}",
            flush=True,
        )
        if input("会话地图确认 > ").strip() != ROUTE_ACK:
            raise OrchestrationError("session route-map confirmation was not provided")

    def acknowledge_automatic_route_contract(self) -> None:
        """Record that route coverage is decided by the live geometry gate.

        This does not bypass unknown-space, inflation, reachability, keepout or
        transport gates.  It only removes the old instruction to teleoperate a
        pre-scan before the current map is evaluated.
        """

        self.event(
            "automatic_route_contract_enabled",
            object_order=os.environ.get("G1_INSPECTION_OBJECT_ORDER", "table_1"),
            table_1_required_views=os.environ.get(
                "G1_TABLE_1_REQUIRED_VIEWS", "1"
            ),
        )
        print(
            "[reviewed-all] 自动任务模式：不要求遥控预扫；实时地图必须自行通过"
            "未知区、膨胀自由区和可达性门禁，否则保持派发关闭。",
            flush=True,
        )

    def start_complete_stack(self) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "OUTPUT_DIR": str(self.complete_output_dir),
                "DISPATCH_ENABLE_FILE": str(self.dispatch_enable_file),
                "DREAM_NAVIGATION_LIVE_API_ACK": LIVE_ACK,
                "DURATION_SEC": str(self.args.duration_sec),
                "G1_SESSION_KEEPOUTS": str(Path(self.args.keepouts).resolve()),
                "G1_NAVIGATION_TEST_ALLOW_UNREVIEWED_2D_MAP": (
                    "1" if self.args.allow_unreviewed_2d_map_test else "0"
                ),
                "REQUIRE_REVIEWED_KEEPOUTS": (
                    "0" if self.args.allow_unreviewed_2d_map_test else "1"
                ),
            }
        )
        process = subprocess.Popen(
            ["bash", str(ROOT / "tools/run_g1_reviewed_navigation_inspection_twin.sh")],
            cwd=ROOT,
            env=environment,
            start_new_session=True,
        )
        self.complete_stack = ManagedProcess("reviewed_complete_stack", process)
        self.started_components.append("reviewed_incremental_perception_navigation_twin")
        self.event("complete_stack_started", pid=process.pid)

    def wait_complete_stack_ready(self) -> None:
        assert self.complete_stack is not None
        status_path = self.complete_output_dir / "complete_runtime_status.json"
        deadline = time.monotonic() + self.args.complete_ready_timeout_sec
        while time.monotonic() < deadline:
            if self.complete_stack.poll() is not None:
                summary = read_json(self.complete_output_dir / "complete_stack_summary.json") or {}
                raise OrchestrationError(
                    "reviewed complete stack exited before readiness: "
                    + str(summary.get("error") or self.complete_stack.poll())
                )
            status = read_json(status_path) or {}
            if status.get("phase") == "ready_for_official_navigation_dispatch":
                print(
                    "[reviewed-all] 感知、重定位、Rerun、OmniGibson、细检队列和"
                    "可乐罐细检 worker 已就绪；自主派发仍关闭。",
                    flush=True,
                )
                self.event("complete_stack_ready", status=status)
                return
            time.sleep(0.5)
        raise OrchestrationError("reviewed complete-stack readiness timeout")

    def read_remote_operator_state(self) -> dict[str, Any]:
        script = """set -Eeuo pipefail
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=50 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 - <<'PY'
import json, time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool
class Audit(Node):
    def __init__(self):
        super().__init__('dream_reviewed_operator_lock_audit', enable_rosout=False)
        self.estop = None; self.enabled = None
        self.create_subscription(Bool, '/g1pilot/emergency_stop', lambda m: setattr(self, 'estop', bool(m.data)), 10)
        self.create_subscription(Bool, '/g1pilot/auto_enable', lambda m: setattr(self, 'enabled', bool(m.data)), 10)
rclpy.init(); node = Audit(); deadline = time.monotonic() + 8.0
while time.monotonic() < deadline and (node.estop is None or node.enabled is None):
    rclpy.spin_once(node, timeout_sec=0.1)
payload = {'emergency_stop': node.estop, 'auto_enable': node.enabled}
print('__LOCK_AUDIT__=' + json.dumps(payload, separators=(',', ':')))
node.destroy_node(); rclpy.shutdown()
raise SystemExit(0 if None not in payload.values() else 2)
PY"""
        result = self.capture(
            self.ssh_command(self._remote_bash(script)), timeout=15.0, check=False
        )
        marker = "__LOCK_AUDIT__="
        values = [
            line[len(marker) :]
            for line in result.stdout.splitlines()
            if line.startswith(marker)
        ]
        payload = json.loads(values[-1]) if values else {}
        if result.returncode != 0:
            raise OrchestrationError(
                "navigation operator console state is unavailable: "
                + json.dumps(payload, ensure_ascii=False)
            )
        return payload

    def audit_remote_operator_lock(self) -> dict[str, Any]:
        payload = self.read_remote_operator_state()
        if payload != {
            "emergency_stop": True,
            "auto_enable": False,
        }:
            raise OrchestrationError(
                "navigation operator console is not locked after direction validation: "
                + json.dumps(payload, ensure_ascii=False)
            )
        return payload

    def validate_direction_for_reviewed_flow(self) -> None:
        reused = self._load_direction_record()
        if reused is None:
            print(
                "\n[reviewed-all] 自主派发仍关闭。请在导航控制台完成 +10° 左转、"
                "-10° 右转方向复验，随后点击取消/急停并重新锁定软件急停。\n"
                f"完成后在本终端输入：{DIRECTION_ATTESTATION}",
                flush=True,
            )
            started = time.monotonic()
            response = input("方向复验确认 > ").strip()
            if time.monotonic() - started > self.args.direction_validation_timeout_sec:
                raise OrchestrationError("direction validation exceeded timeout")
            if response != DIRECTION_ATTESTATION:
                raise OrchestrationError("direction validation was not attested")
            self.direction_validation = {
                "schema_version": "g1_sonic_direction_validation/v1",
                "passed": True,
                "wall_time": time.time(),
                "operator_attestation": DIRECTION_ATTESTATION,
                "remote_navigation_runtime_sha256": self.preflight.get(
                    "remote_navigation_runtime_sha256"
                ),
                "checks": [
                    "left_turn_matches_map_and_imu_yaw",
                    "right_turn_matches_map_and_imu_yaw",
                    "software_estop_relatched",
                ],
            }
        else:
            self.direction_validation = reused
            print(
                "[reviewed-all] 已复用与当前导航运行时匹配的方向复验记录。",
                flush=True,
            )
        self.request_remote_estop()
        lock = self.audit_remote_operator_lock()
        self.direction_validation["final_operator_lock"] = lock
        self.direction_record_path.write_text(
            json.dumps(self.direction_validation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        persistent_record = str(
            os.environ.get("G1_DIRECTION_VALIDATION_PERSIST_PATH", "")
        ).strip()
        if persistent_record:
            persistent_path = Path(persistent_record).expanduser().resolve()
            persistent_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = persistent_path.with_suffix(
                persistent_path.suffix + ".tmp"
            )
            temporary.write_text(
                json.dumps(
                    self.direction_validation, ensure_ascii=False, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, persistent_path)
            self.event(
                "direction_validation_persisted", path=str(persistent_path)
            )

    def wait_gateway_and_dispatch_confirmation(self) -> None:
        if self.automatic_inspection_enabled:
            print(
                "\n[reviewed-all] 人工审核固定观测点自动任务已就绪。"
                "请保护人员确认实体急停可用，并仅在导航控制台解除软件急停、解锁运动。"
                "系统检测到解锁状态后将自动放行第一个目标；无需选点或输入派发口令。",
                flush=True,
            )
        else:
            print(
                "\n[reviewed-all] 方向门禁通过，当前软件急停已锁定。"
                "请做最后场地确认，然后在导航控制台依次‘解除急停’和‘解锁运动’。\n"
                f"确认保护人员同意执行完整双桌任务后，在本终端输入：{DISPATCH_ACK}",
                flush=True,
            )
            if input("最终导航派发确认 > ").strip() != DISPATCH_ACK:
                raise OrchestrationError("final double-table dispatch was not confirmed")
        summary_path = self.session_transport_summary_path()
        deadline = time.monotonic() + (
            self.args.automatic_dispatch_ready_timeout_sec
            if self.automatic_inspection_enabled
            else 20.0
        )
        last: dict[str, Any] = {}
        operator_state: dict[str, Any] = {}
        last_operator_probe = 0.0
        while time.monotonic() < deadline:
            last = read_json(summary_path) or {}
            now = time.monotonic()
            if self.automatic_inspection_enabled and now - last_operator_probe >= 2.0:
                try:
                    operator_state = self.read_remote_operator_state()
                except OrchestrationError:
                    operator_state = {}
                last_operator_probe = now
            operator_ready = (
                not self.automatic_inspection_enabled
                or operator_state
                == {"emergency_stop": False, "auto_enable": True}
            )
            if (
                last.get("gateway_ready") is True
                and last.get("dispatch_ready") is True
                and last.get("publisher_audit", {}).get(
                    "forbidden_owned_publishers"
                )
                == []
                and operator_ready
            ):
                break
            time.sleep(0.25)
        else:
            raise OrchestrationError(
                "official gateway did not become dispatch-ready: "
                + json.dumps(
                    {"transport": last, "operator_state": operator_state},
                    ensure_ascii=False,
                )[-3000:]
            )
        self.dispatch_enable_file.write_text(LIVE_ACK + "\n", encoding="utf-8")
        self.dispatch_created = True
        self.event(
            "inspection_dispatch_enabled",
            transport=last,
            automatic=self.automatic_inspection_enabled,
            operator_state=operator_state,
        )
        print(
            "[reviewed-all] 导航任务已放行：按审核队列逐点导航→细检/同步/停留 10 秒。",
            flush=True,
        )

    def session_transport_summary_path(self) -> Path:
        return (
            self.complete_output_dir
            / "session_navigation_branch"
            / "transport_summary.json"
        )

    def monitor_reviewed_mission(self) -> None:
        assert self.complete_stack is not None
        while True:
            for component in (
                self.complete_stack,
                self.terminal1,
                self.terminal2,
                self.terminal3,
                self.terminal4,
            ):
                if component is not None and component.poll() is not None:
                    if component is self.complete_stack and component.poll() == 0:
                        return
                    raise OrchestrationError(
                        f"{component.name} exited during mission (rc={component.poll()})"
                    )
            transport = read_json(self.session_transport_summary_path()) or {}
            if transport.get("mission_complete") is True:
                print(
                    "[reviewed-all] 本次配置的全部细检视角已完成；开始安全关闭。",
                    flush=True,
                )
                self.event("double_table_mission_complete", transport=transport)
                return
            time.sleep(0.5)

    def stop_complete_stack(self) -> None:
        if self.complete_stack is None:
            return
        if self.complete_stack.poll() is None:
            try:
                os.killpg(self.complete_stack.process.pid, signal.SIGINT)
                self.complete_stack.process.wait(timeout=180.0)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.complete_stack.process.pid, signal.SIGTERM)
                    self.complete_stack.process.wait(timeout=15.0)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    os.killpg(self.complete_stack.process.pid, signal.SIGKILL)
                    self.complete_stack.process.wait(timeout=10.0)
        self.complete_stack_report = read_json(
            self.complete_output_dir / "complete_stack_summary.json"
        ) or {}

    def cleanup(self) -> None:
        if self.dispatch_enable_file.exists():
            self.dispatch_enable_file.unlink(missing_ok=True)
            time.sleep(1.25)
        self.request_remote_estop()
        self.stop_complete_stack()
        super().cleanup()

    def write_combined_summary(self) -> None:
        payload = {
            "schema_version": "dream/g1-reviewed-all-from-perception-host/v1",
            "outcome": self.outcome,
            "error": self.error or None,
            "navigation_host": self.args.nav_host,
            "nx_host": self.args.nx_host,
            "all_commands_originated_on_perception_host": True,
            "dispatch_created_after_safety_arming": self.dispatch_created,
            "automatic_inspection_enabled": self.automatic_inspection_enabled,
            "direction_validation": self.direction_validation or None,
            "complete_stack_output_dir": str(self.complete_output_dir),
            "complete_stack_summary": self.complete_stack_report,
            "navigation_runtime_summary": read_json(self.summary_path),
        }
        path = self.output_dir.parent / "combined_summary.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[reviewed-all] combined report: {path}", flush=True)

    def print_dry_run_reviewed(self) -> None:
        print("[reviewed-all] DRY RUN: no process is started and no dispatch file is created.")
        if self.reuse_existing_terminal1:
            print("[reviewed-all] terminal 1: reuse existing current 2-D map session")
        elif self.reuse_existing_nx_mapping:
            print(
                "[reviewed-all] terminal 1: restore relays only; preserve the "
                "healthy existing NX LiDAR/FAST-LIO map"
            )
        else:
            print("[reviewed-all] terminal 1 SSH:")
            print("  " + " ".join(map(shlex.quote, self.ssh_command(self.terminal1_remote_command(), tty=True, forward_agent=True))))
        print("[reviewed-all] official terminal 2 SSH:")
        print("  " + " ".join(map(shlex.quote, self.ssh_command(self.terminal2_remote_command()))))
        print("[reviewed-all] complete stack:")
        print("  bash tools/run_g1_reviewed_navigation_inspection_twin.sh")
        if self.stale_terminal2_nodes:
            print(
                "[reviewed-all] live start will replace stale terminal 2 only: "
                + ",".join(self.stale_terminal2_nodes)
            )
        print("[reviewed-all] terminal 3/4 start only after complete-stack readiness.")

    def run_reviewed(self) -> int:
        if self.args.dry_run:
            self.preflight_checks()
            self.print_dry_run_reviewed()
            return 0
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.dispatch_enable_file.parent.mkdir(parents=True, exist_ok=True)
        self.events_handle = self.events_path.open("a", encoding="utf-8", buffering=1)
        try:
            self._write_runtime_status("preflight")
            self.preflight_checks()
            if (
                self.args.require_existing_terminal1_test_map
                and not self.reuse_existing_terminal1
            ):
                raise OrchestrationError(
                    "UNREVIEWED_2D_MAP_TEST requires an already-running terminal 1; "
                    "refusing to cold-start and replace the previous 2-D map"
                )
            self.replace_stale_terminal2()
            if not self.reuse_existing_terminal1 and self.reuse_existing_nx_mapping:
                self.prepare_terminal1_reuse_runtime()
            if self.reuse_existing_terminal1:
                try:
                    self.verify_existing_terminal1()
                except OrchestrationError:
                    if not self.args.allow_stale_terminal1_restart_test:
                        raise
                    self.recover_stale_terminal1_for_test()
                    self.start_terminal1()
            elif self.reuse_existing_nx_mapping:
                self.start_terminal1_preserving_existing_mapping()
            else:
                self.start_terminal1()
            self.start_terminal2()
            if self.automatic_inspection_enabled:
                self.acknowledge_automatic_route_contract()
            elif not self.args.allow_unreviewed_2d_map_test:
                self.wait_route_scan_confirmation()
            self.start_complete_stack()
            self.wait_complete_stack_ready()
            if (
                self.args.allow_unreviewed_2d_map_test
                and not self.automatic_inspection_enabled
            ):
                self.wait_route_scan_confirmation()
            self.start_terminal3()
            self.start_terminal4()
            self.arm_token_gate()
            self.wait_for_token_pose_ready()
            self.validate_direction_for_reviewed_flow()
            self.wait_gateway_and_dispatch_confirmation()
            self._write_runtime_status("double_table_mission_active")
            self.monitor_reviewed_mission()
            self.outcome = "completed"
            return 0
        except KeyboardInterrupt:
            self.outcome = "interrupted"
            self.error = "operator_interrupt"
            return 130
        except Exception as exc:
            self.outcome = "failed"
            self.error = str(exc)
            print(f"[reviewed-all] FAIL-CLOSED: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            self.cleanup()
            self.write_summary()
            self.complete_stack_report = read_json(
                self.complete_output_dir / "complete_stack_summary.json"
            ) or self.complete_stack_report
            self.write_combined_summary()
            if self.events_handle is not None:
                self.events_handle.close()
                self.events_handle = None


def main() -> int:
    try:
        return ReviewedAllFromPerceptionHost(parse_args()).run_reviewed()
    except OrchestrationError as exc:
        print(f"[reviewed-all] FAIL-CLOSED: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
