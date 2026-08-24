#!/usr/bin/env python3
"""Fail-closed preflight for the offline FoundationPose stage."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from dream.twin.recording import G1MappingRecording  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", required=True, type=Path)
    parser.add_argument("--asset-registry", required=True, type=Path)
    parser.add_argument("--asset-id", default="coke_can_v1")
    parser.add_argument("--mask-dir", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    missing: list[str] = []
    notes: list[str] = []
    recording_report = G1MappingRecording(args.recording).audit(max_frames=3)
    if not recording_report["valid"]:
        missing.append("valid RGB-D + K + map_T_camera recording")
    registry = AssetRegistry.load(args.asset_registry)
    asset = registry.get(args.asset_id)
    if asset.registration_mesh is None or not asset.registration_mesh.is_file():
        missing.append("metric registration_mesh")
    if asset.canonical_size_m is None:
        missing.append("physically measured canonical_size_m")
    if args.mask_dir is None:
        missing.append("initial object mask directory")
    elif not args.mask_dir.is_dir() or not any(args.mask_dir.glob("*.png")):
        missing.append("PNG initial masks in mask directory")
    docker_cli = shutil.which("docker")
    ros2_cli = shutil.which("ros2")
    python_module = bool(
        importlib.util.find_spec("foundationpose")
        or importlib.util.find_spec("isaac_ros_foundationpose")
    )
    ros2_package = False
    if ros2_cli:
        probe = subprocess.run(
            [ros2_cli, "pkg", "prefix", "isaac_ros_foundationpose"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        ros2_package = probe.returncode == 0
    docker_images: list[str] = []
    if docker_cli:
        probe = subprocess.run(
            [docker_cli, "images", "--format", "{{.Repository}}:{{.Tag}}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if probe.returncode == 0:
            docker_images = [
                line
                for line in probe.stdout.splitlines()
                if "foundationpose" in line.lower()
            ]
    runtime_candidates = {
        "docker_cli": docker_cli,
        "foundationpose_docker_images": docker_images,
        "ros2_cli": ros2_cli,
        "isaac_ros_foundationpose_package": ros2_package,
        "foundationpose_python_module": python_module,
    }
    if not (python_module or ros2_package or docker_images):
        missing.append("FoundationPose runtime (NGC/Isaac ROS or isolated package)")
    notes.append(
        "This preflight does not accept a diagnostic fixture as a pose result."
    )
    report = {
        "schema_version": "dream/foundationpose-preflight/v1",
        "ready": not missing,
        "missing": missing,
        "notes": notes,
        "runtime_candidates": runtime_candidates,
        "asset_readiness": asset.readiness,
        "recording_prefix_audit": recording_report,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
