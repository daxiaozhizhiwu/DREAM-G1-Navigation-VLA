#!/usr/bin/env python3
"""Exercise the fixed-map bridge/gateway handshake on an isolated DDS domain.

No planner, operator console, Token adapter, NX process, goal dispatch file, or
motion publisher is started.  The generated map and pose are temporary fixtures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
HANDOFF_ROOT = Path(
    os.environ.get(
        "G1_NAV_HANDOFF_ROOT",
        "/opt/dream-workspace/navigation_handoff_packages/G1建图导航交接包_20260813",
    )
)
G1PILOT_SETUP = HANDOFF_ROOT / "runtime/g1pilot_ros/install-humble/setup.bash"
EXTERNAL_SETUP = HANDOFF_ROOT / (
    "supplements/external_navigation_interface_from_194_20260813/"
    "install-humble/setup.bash"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixtures(root: Path) -> dict[str, Path]:
    pgm = root / "clean_map.pgm"
    pixels = np.full((100, 100), 254, dtype=np.uint8)
    pixels[[0, -1], :] = 0
    pixels[:, [0, -1]] = 0
    Image.fromarray(pixels).save(pgm)
    map_yaml = root / "clean_map.yaml"
    metadata = {
        "image": pgm.name,
        "mode": "trinary",
        "resolution": 0.05,
        "origin": [0.0, 0.0, 0.0],
        "negate": 0,
        "occupied_thresh": 0.65,
        "free_thresh": 0.25,
    }
    map_yaml.write_text(yaml.safe_dump(metadata), encoding="utf-8")
    sidecar = root / "clean_map.g1map.json"
    sidecar.write_text(
        json.dumps(
            {"format": "g1pilot-editable-map-v1", "anchor_pose": [0.0, 0.0, 0.0]}
        ),
        encoding="utf-8",
    )
    bundle = root / "bundle.json"
    bundle.write_text(json.dumps({"bundle_id": "isolated-smoke-bundle"}), encoding="utf-8")
    viewpoints = root / "viewpoints.yaml"
    viewpoints.write_text(
        yaml.safe_dump(
            {
                "schema_version": "dream/navigation-map-inspection-viewpoints/v2",
                "frame_id": "navigation_map",
                "bundle_id": "isolated-smoke-bundle",
                "bundle_path": str(bundle),
                "bundle_sha256": digest(bundle),
                "navigation_map": {
                    "map_id": "isolated-smoke-map",
                    "content_sha256": digest(pgm),
                    "frame_id": "map",
                    "frame_semantics": "isolated-smoke-only",
                    "yaml": str(map_yaml),
                    "pgm": str(pgm),
                    "resolution_m": 0.05,
                    "origin": [0.0, 0.0, 0.0],
                    "mode": "trinary",
                    "negate": 0,
                    "occupied_thresh": 0.65,
                    "free_thresh": 0.25,
                    "g1map": str(sidecar),
                    "g1map_sha256": digest(sidecar),
                    "g1map_format": "g1pilot-editable-map-v1",
                    "g1map_anchor_pose": [0.0, 0.0, 0.0],
                },
                "requirements": {"table_1": 1, "table_2": 1},
                "operator_reviewed": True,
                "viewpoints": {
                    "table_1": [
                        {"viewpoint_id": "t1a", "navigation_goal_xyt": [1.5, 1.5, 0.0], "fixed_orientation": True},
                    ],
                    "table_2": [
                        {"viewpoint_id": "t2a", "navigation_goal_xyt": [1.5, 2.5, 0.0], "fixed_orientation": True}
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    alignment = root / "alignment.json"
    alignment.write_text(
        json.dumps(
            {
                "schema_version": "dream/reviewed-navigation-map-alignment/v1",
                "operator_reviewed": True,
                "navigation_map_sha256": digest(pgm),
                "navigation_map_sidecar_sha256": digest(sidecar),
                "reviewed_bundle_sha256": digest(bundle),
                "reviewed_map_T_navigation_map": np.eye(4).tolist(),
            }
        ),
        encoding="utf-8",
    )
    relocalization = root / "relocalization.json"
    relocalization.write_text(
        json.dumps(
            {
                "state": "committed",
                "verify_successes": 5,
                "verify_history": [
                    {"ok": True, "drift": {"translation_m": 0.01, "yaw_deg": 0.2}}
                    for _ in range(5)
                ],
                "lidar_occupancy_crosscheck": {
                    "required": True,
                    "ok": True,
                    "target_frame": "navigation_map",
                    "target_from_reviewed_alignment_sha256": digest(alignment),
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "yaml": map_yaml,
        "viewpoints": viewpoints,
        "alignment": alignment,
        "relocalization": relocalization,
        "status": root / "bridge_status.json",
        "dispatch": root / "absent.dispatch",
    }


def stop(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=5.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-id", type=int, default=198)
    parser.add_argument("--timeout-sec", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.domain_id == 50:
        raise ValueError("isolated smoke must not use robot domain 50")
    for setup in (G1PILOT_SETUP, EXTERNAL_SETUP):
        if not setup.is_file():
            raise FileNotFoundError(f"local navigation overlay is missing: {setup}")
    environment = os.environ.copy()
    environment.update(
        {
            "ROS_DOMAIN_ID": str(args.domain_id),
            "ROS_LOCALHOST_ONLY": "1",
            "ROS_DISABLE_DAEMON": "1",
            "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
            "G1_FIXED_BRIDGE_ISOLATED_SMOKE": "ISOLATED_NO_ROBOT_TRANSPORT",
        }
    )
    os.environ.update(
        {
            key: environment[key]
            for key in (
                "ROS_DOMAIN_ID",
                "ROS_LOCALHOST_ONLY",
                "ROS_DISABLE_DAEMON",
                "RMW_IMPLEMENTATION",
            )
        }
    )
    # Import ROS only after the isolated domain/RMW environment is fixed.
    import rclpy
    from nav_msgs.msg import Odometry

    gateway = bridge = None
    rclpy.init(args=None)
    node = rclpy.create_node("g1_fixed_bridge_isolated_pose_fixture")
    publisher = node.create_publisher(Odometry, "/g1_reviewed/localization/pose_fixed", 10)
    report: dict[str, object] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="g1_fixed_bridge_smoke.") as temporary:
            paths = write_fixtures(Path(temporary))
            gateway = subprocess.Popen(
                [
                    "/bin/bash",
                    "-lc",
                    'set +u; source "$1"; source "$2"; '
                    "exec ros2 run g1_external_navigation perception_navigation_gateway",
                    "g1-fixed-map-isolated-smoke",
                    str(G1PILOT_SETUP),
                    str(EXTERNAL_SETUP),
                ],
                cwd=ROOT,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            bridge = subprocess.Popen(
                [
                    "/usr/bin/python3", str(ROOT / "tools/g1_fixed_map_navigation_bridge.py"),
                    "--map-yaml", str(paths["yaml"]),
                    "--reviewed-viewpoints", str(paths["viewpoints"]),
                    "--reference-alignment", str(paths["alignment"]),
                    "--relocalization-result", str(paths["relocalization"]),
                    "--reviewed-pose-topic", "/g1_reviewed/localization/pose_fixed",
                    "--localization-session-id", "isolated-smoke-session",
                    "--dispatch-enable-file", str(paths["dispatch"]),
                    "--status-output", str(paths["status"]),
                    "--maximum-goals", "1",
                ],
                cwd=ROOT,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + float(args.timeout_sec)
            latest: dict[str, object] = {}
            while time.monotonic() < deadline:
                if gateway.poll() is not None or bridge.poll() is not None:
                    break
                message = Odometry()
                message.header.frame_id = "map"
                message.header.stamp = node.get_clock().now().to_msg()
                message.pose.pose.position.x = 2.0
                message.pose.pose.position.y = 2.0
                message.pose.pose.orientation.w = 1.0
                publisher.publish(message)
                rclpy.spin_once(node, timeout_sec=0.02)
                if paths["status"].is_file():
                    latest = json.loads(paths["status"].read_text(encoding="utf-8"))
                    gateway_status = latest.get("gateway_status_payload") or {}
                    if (
                        latest.get("map_contract_confirmed") is True
                        and gateway_status.get("localization_valid") is True
                        and latest.get("pose_fresh") is True
                        and latest.get("dispatch_enabled") is False
                    ):
                        report = {
                            "status": "PASS",
                            "domain_id": args.domain_id,
                            "isolated_no_robot_transport": True,
                            "map_contract_confirmed": True,
                            "localization_valid": True,
                            "gateway_ready": latest.get("gateway_ready"),
                            "dispatch_enabled": False,
                            "motion_publisher_started": False,
                        }
                        break
                time.sleep(0.08)
            if not report:
                report = {
                    "status": "FAIL",
                    "domain_id": args.domain_id,
                    "gateway_returncode": gateway.poll(),
                    "bridge_returncode": bridge.poll(),
                    "latest": latest,
                }
    finally:
        stop(bridge)
        stop(gateway)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    if report.get("status") == "FAIL":
        for name, process in (("gateway", gateway), ("bridge", bridge)):
            if process is not None and process.stdout is not None:
                report[f"{name}_output_tail"] = process.stdout.read()[-4000:]
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        destination = args.output.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
