#!/usr/bin/env python3
"""Start the non-interactive reviewed VLA placement after relay_4 is reached.

The watcher never publishes a navigation or SONIC command itself.  It waits for
the audited 9882 queue result, asks the existing sequential relay to lend its
action port, and invokes VLA's g1/navigation-place-coke/v1 adapter.  The VLA
adapter owns all body/hand motion and must explicitly restore the same relay.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any
from urllib.request import urlopen
import uuid


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def append_event(path: Path, event: str, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {"recorded_at": now_iso(), "event": event, **fields},
                ensure_ascii=False,
            )
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())


def run_checked(command: list[str], *, timeout: float = 30.0) -> str:
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return completed.stdout + completed.stderr


class PlaceHandoff:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = args.output_dir.expanduser().resolve()
        self.status_path = self.output_dir / "place_handoff_status.json"
        self.events_path = self.output_dir / "place_handoff_events.jsonl"
        self.triggered = False

    def write_status(self, state: str, **fields: Any) -> None:
        atomic_json(
            self.status_path,
            {
                "schema_version": "dream/g1-vla-place-replay-handoff/v1",
                "updated_at": now_iso(),
                "state": state,
                "target_id": "relay_4",
                "watcher_direct_sonic_connection": False,
                "motion_authority": "vla_navigation_place_adapter",
                "nx_sonic_stopped": False,
                **fields,
            },
        )

    def web_status(self) -> dict[str, Any]:
        with urlopen(self.args.status_url, timeout=3.0) as response:
            value = json.loads(response.read().decode("utf-8"))
        if not isinstance(value, dict):
            raise RuntimeError("9882 status is not a JSON object")
        return value

    @staticmethod
    def relay4_reached(status: dict[str, Any]) -> bool:
        completed = status.get("last_completed_reviewed_goal") or {}
        return bool(
            completed.get("object_id") == "relay_4"
            and str(status.get("reviewed_queue_state") or "") == "completed"
            and status.get("goal_in_flight") is False
            and status.get("goal_reached") is True
            and str(status.get("navigation_task_state") or "")
            in {"reached", "queue_completed"}
        )

    def ssh(self, remote: str, *, timeout: float = 30.0) -> str:
        return run_checked(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=6",
                "-i",
                str(self.args.identity),
                f"{self.args.vla_user}@{self.args.vla_host}",
                remote,
            ],
            timeout=timeout,
        )

    def prepare_remote(self) -> str:
        root = self.args.vla_root
        bridge = f"{root}/g1_navigation_vla_bridge"
        remote = f"""
set -Eeuo pipefail
if pgrep -af '[/]g1_groot_n17_inference/rtc_inference.py' >/dev/null; then
  echo 'ERROR: VLA pick client is still active; refusing place takeover' >&2
  exit 21
fi
cd {shlex.quote(bridge)}
./run_navigation_place_coke.sh check
mapfile -t relays < <(pgrep -af '[s]equential_navigation_action_relay.py' || true)
[[ "${{#relays[@]}}" -eq 1 ]] || {{
  echo "ERROR: expected exactly one sequential action relay, found ${{#relays[@]}}" >&2
  exit 22
}}
for pattern in \
  '[/]g1_navigation_vla_bridge/vla_keyboard_task_adapter.py' \
  '[/]g1_navigation_vla_bridge/vla_completion_evidence_adapter.py' \
  '[/]g1_navigation_vla_bridge/vla_topic_bridge.py'; do
  pids=$(pgrep -f "$pattern" || true)
  [[ -z "$pids" ]] || kill -INT $pids
done
for _ in $(seq 1 50); do
  if ! pgrep -af '[/]g1_navigation_vla_bridge/(vla_keyboard_task_adapter|vla_completion_evidence_adapter|vla_topic_bridge).py' >/dev/null; then break; fi
  sleep 0.1
done
pgrep -af '[/]g1_navigation_vla_bridge/(vla_keyboard_task_adapter|vla_completion_evidence_adapter|vla_topic_bridge).py' >/dev/null && {{
  echo 'ERROR: pick handoff helper services did not stop' >&2
  exit 23
}}
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=50 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=0
timeout 8 ros2 topic pub --once /nav_done std_msgs/msg/Bool '{{data: true}}' >/dev/null
for _ in $(seq 1 50); do
  if ! ss -lntH | awk '{{print $4}}' | grep -Eq '(^|:)(5556)$'; then break; fi
  sleep 0.1
done
if ss -lntH | awk '{{print $4}}' | grep -Eq '(^|:)(5556)$'; then
  echo 'ERROR: sequential relay did not release VLA workstation 5556' >&2
  ss -lntp | awk '$4 ~ /:5556$/ {{print}}' >&2 || true
  exit 24
fi
mapfile -t relays_after < <(pgrep -af '[s]equential_navigation_action_relay.py' || true)
[[ "${{#relays_after[@]}}" -eq 1 ]]
echo NAVIGATION_PLACE_PORT_LENT relay_pid="${{relays_after[0]%% *}}"
"""
        return self.ssh(remote, timeout=60.0)

    @staticmethod
    def final_json(output: str) -> dict[str, Any]:
        for line in reversed(output.splitlines()):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
        raise RuntimeError("VLA place adapter returned no final JSON result")

    def run_automatic_place(
        self, *, task_id: str, command_id: str, navigation_command_id: str
    ) -> tuple[int, str]:
        bridge = f"{self.args.vla_root}/g1_navigation_vla_bridge"
        remote = (
            f"cd {shlex.quote(bridge)} && "
            "export NAVIGATION_PLACE_CONTROL_ACK="
            "NAVIGATION_STOPPED_SONIC_STAND_COKE_HELD && "
            f"NX_HOST={shlex.quote(self.args.nx_host)} "
            f"NX_USER={shlex.quote(self.args.nx_user)} "
            f"WORKSTATION_HOST={shlex.quote(self.args.vla_host)} "
            "./run_navigation_place_coke.sh start "
            f"--task-id {shlex.quote(task_id)} "
            f"--command-id {shlex.quote(command_id)} "
            f"--navigation-command-id {shlex.quote(navigation_command_id)}"
        )
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=6",
            "-i",
            str(self.args.identity),
            f"{self.args.vla_user}@{self.args.vla_host}",
            remote,
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines: list[str] = []
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line.rstrip("\n"))
            append_event(self.events_path, "VLA_PLACE_OUTPUT", line=line.rstrip("\n"))
        return process.wait(), "\n".join(lines)

    def execute(self) -> int:
        self.write_status("waiting_relay4")
        deadline = time.monotonic() + self.args.duration_sec
        while time.monotonic() < deadline:
            status = self.web_status()
            if self.relay4_reached(status):
                self.triggered = True
                append_event(
                    self.events_path,
                    "RELAY4_REACHED",
                    accepted_pose=status.get("accepted_pose"),
                    last_completed=status.get("last_completed_reviewed_goal"),
                )
                break
            time.sleep(self.args.poll_sec)
        if not self.triggered:
            self.write_status("timed_out_waiting_relay4")
            return 2
        if not self.args.real_motion_authorized:
            self.write_status("blocked_missing_real_motion_authorization")
            return 3
        try:
            completed = self.web_status().get("last_completed_reviewed_goal") or {}
            reached_wall_time = float(completed.get("goal_reached_wall_time") or time.time())
            task_id = self.args.task_id or (
                "fixed-map-vla-demo-" + datetime.now().strftime("%Y%m%d-%H%M%S")
            )
            command_id = "vla-place-" + uuid.uuid4().hex[:12]
            navigation_command_id = f"nav-relay4-{int(reached_wall_time * 1000)}"
            offline = self.prepare_remote()
            append_event(self.events_path, "REMOTE_PREFLIGHT_PASS", output=offline[-4000:])
            self.write_status(
                "executing_automatic_place",
                contract_version="g1/navigation-place-coke/v1",
                task_id=task_id,
                command_id=command_id,
                navigation_command_id=navigation_command_id,
                required_enters=0,
            )
            append_event(
                self.events_path,
                "AUTOMATIC_PLACE_STARTED",
                task_id=task_id,
                command_id=command_id,
                navigation_command_id=navigation_command_id,
            )
            return_code, output = self.run_automatic_place(
                task_id=task_id,
                command_id=command_id,
                navigation_command_id=navigation_command_id,
            )
            result = self.final_json(output)
            result_path = self.output_dir / "place_result.json"
            atomic_json(result_path, result)
            valid_identity = bool(
                result.get("contract_version") == "g1/navigation-place-coke/v1"
                and result.get("task_id") == task_id
                and result.get("command_id") == command_id
                and result.get("navigation_command_id") == navigation_command_id
            )
            successful = bool(
                return_code == 0
                and valid_identity
                and result.get("operation") == "place"
                and result.get("success") is True
                and result.get("released") is True
                and result.get("holding") is None
                and result.get("policy_stopped") is True
                and result.get("navigation_port_ready") is True
                and result.get("visual_verification_required") is True
            )
            if not successful:
                raise RuntimeError(
                    f"invalid VLA place result rc={return_code}: {result}"
                )
            self.write_status(
                "succeeded_visual_verification_required",
                contract_version="g1/navigation-place-coke/v1",
                task_id=task_id,
                command_id=command_id,
                navigation_command_id=navigation_command_id,
                result=result,
                result_path=str(result_path),
            )
            append_event(self.events_path, "AUTOMATIC_PLACE_SUCCEEDED", result=result)
            return 0
        except Exception as exc:
            self.write_status("failed", error=str(exc))
            append_event(self.events_path, "PLACE_REPLAY_FAILED", error=str(exc))
            return 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status-url", default="http://127.0.0.1:9882/status.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--vla-host", default="192.168.0.194")
    parser.add_argument("--vla-user", default="lgj_4090")
    parser.add_argument(
        "--identity", default="/home/fq/.ssh/id_ed25519", type=Path
    )
    parser.add_argument(
        "--vla-root", default="/home/lgj_4090/文档/sonic_wbc"
    )
    parser.add_argument("--nx-host", default="192.168.0.240")
    parser.add_argument("--nx-user", default="dev")
    parser.add_argument("--task-id", default="")
    parser.add_argument("--poll-sec", type=float, default=0.5)
    parser.add_argument("--duration-sec", type=float, default=7200.0)
    parser.add_argument("--real-motion-authorized", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(PlaceHandoff(parse_args()).execute())
