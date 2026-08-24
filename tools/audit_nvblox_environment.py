#!/usr/bin/env python3
"""Audit the pinned Isaac ROS nvblox environment without mutating it."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


EXPECTED = {
    "isaac_ros_common": "fcf4d9e17f8f0a7f47f1d22d6a18421ce3768c01",
    "isaac_ros_nvblox": "7908a183acf84f4f1ab3fda7b6d6caf3eefc1f78",
    "nvblox_core": "669ff1071529ed3c7e811ab584572753eb82b71b",
}


def command(*values: str) -> tuple[int, str]:
    process = subprocess.run(
        values, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    return process.returncode, process.stdout.strip()


def git_head(path: Path) -> str | None:
    status, output = command("git", "-C", str(path), "rev-parse", "HEAD")
    return output if status == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/home/dream/isaac_ros_ws"))
    parser.add_argument(
        "--messages-workspace",
        type=Path,
        default=Path("/home/dream/isaac_ros_nvblox_msgs_ws"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        "isaac_ros_common": args.workspace / "src/isaac_ros_common",
        "isaac_ros_nvblox": args.workspace / "src/isaac_ros_nvblox",
        "nvblox_core": args.workspace / "src/isaac_ros_nvblox/nvblox_ros/nvblox_core",
    }
    commits = {name: git_head(path) for name, path in paths.items()}
    commit_match = {name: commits[name] == expected for name, expected in EXPECTED.items()}
    nvidia_status, nvidia_output = command(
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"
    )
    docker = shutil.which("docker")
    docker_status, docker_output = (
        command(docker, "info") if docker is not None else (127, "docker executable missing")
    )
    messages_prefix = args.messages_workspace / "install/nvblox_msgs"
    messages_ready = (
        (messages_prefix / "share/nvblox_msgs/msg/Mesh.idl").is_file()
        or (messages_prefix / "share/nvblox_msgs/msg/Mesh.msg").is_file()
    )
    blockers = []
    if not all(commit_match.values()):
        blockers.append("pinned_source_commit_mismatch")
    if nvidia_status != 0:
        blockers.append("nvidia_gpu_unavailable")
    if docker_status != 0:
        blockers.append("official_isaac_ros_container_runtime_unavailable")
    if not messages_ready:
        blockers.append("nvblox_msgs_host_overlay_missing")
    report: dict[str, Any] = {
        "schema_version": "dream/nvblox-environment-audit/v1",
        "status": "PASS" if not blockers else "BLOCKED",
        "platform": platform.platform(),
        "workspace": str(args.workspace),
        "release": "release-3.2",
        "expected_commits": EXPECTED,
        "observed_commits": commits,
        "commit_match": commit_match,
        "gpu_probe": {"status": nvidia_status, "output": nvidia_output},
        "docker_probe": {
            "executable": docker,
            "status": docker_status,
            "output": docker_output,
        },
        "nvblox_msgs_host_overlay": {
            "path": str(messages_prefix),
            "ready": messages_ready,
        },
        "blockers": blockers,
        "claims": {
            "full_nvblox_built": False,
            "full_nvblox_executed": False,
            "official_message_schema_built": messages_ready,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.output}")
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
