#!/usr/bin/env python3
"""Replay saved real-G1 RGB-D frames through the production FoundationPose service.

This is an offline perception-only harness. It starts no ROS controller, opens
no camera, connects to no robot, and publishes only loopback ZMQ RGB-D/state
streams. Historical frame timestamps are rebased to the current host clock;
the saved RGB, depth, intrinsics and base pose remain unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from typing import Any

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
FP_PYTHON = Path("/home/dream/miniforge3/envs/foundationpose/bin/python")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def request_health(endpoint: str) -> dict[str, Any]:
    context = zmq.Context.instance()
    query = context.socket(zmq.REQ)
    query.setsockopt(zmq.LINGER, 0)
    query.setsockopt(zmq.SNDTIMEO, 1000)
    query.setsockopt(zmq.RCVTIMEO, 1000)
    query.connect(endpoint)
    try:
        query.send(b"health")
        value = query.recv_json()
        return value if isinstance(value, dict) else {}
    finally:
        query.close(linger=0)


def rebase_header(header: dict[str, Any], now_ns: int) -> dict[str, Any]:
    value = json.loads(json.dumps(header))
    sec, nanosec = divmod(now_ns, 1_000_000_000)
    stamp = {"sec": int(sec), "nanosec": int(nanosec)}
    value["rgb_stamp"] = stamp
    value["depth_stamp"] = stamp
    value["sent_time"] = now_ns * 1.0e-9
    value["host_tcp_received_ns"] = now_ns
    value["host_receiver_decode_started_ns"] = now_ns
    value["host_receiver_decode_finished_ns"] = now_ns
    value["synthetic"] = False
    camera_info = value.get("camera_info")
    if isinstance(camera_info, dict):
        camera_info["stamp"] = stamp
        camera_info["stamp_sec"] = now_ns * 1.0e-9
    if value.get("base_pose_matrix") is not None:
        value["base_pose_stamp_sec"] = now_ns * 1.0e-9
        value["rgb_odom_delta_sec"] = 0.0
    return value


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def evaluate_states(
    states: list[dict[str, Any]],
    expected_count: int,
    support_z_m: float,
    input_duration_sec: float,
    input_frame_count: int,
) -> dict[str, Any]:
    by_object: dict[str, list[dict[str, Any]]] = {}
    for state in states:
        object_id = str(state.get("object_id") or "")
        if object_id:
            by_object.setdefault(object_id, []).append(state)
    tracking_counts: Counter[str] = Counter(
        str(item.get("tracking_state") or "") for item in states
    )
    tracking = int(tracking_counts.get("TRACKING", 0))
    tracking_ratio = tracking / max(1, len(states))
    object_reports: dict[str, Any] = {}
    all_tracking_steps: list[float] = []
    all_consecutive_tracking_steps: list[float] = []
    for object_id, rows in by_object.items():
        source_sequences = [int(row.get("seq") or 0) for row in rows]
        tracking_positions = [
            [float(value) for value in row["position_m"][:3]]
            for row in rows
            if row.get("tracking_state") == "TRACKING"
            and isinstance(row.get("position_m"), list)
            and len(row["position_m"]) >= 3
        ]
        steps = [
            math.dist(before, after)
            for before, after in zip(tracking_positions, tracking_positions[1:])
        ]
        consecutive_steps = [
            math.dist(before["position_m"], after["position_m"])
            for before, after in zip(rows, rows[1:])
            if before.get("tracking_state") == "TRACKING"
            and after.get("tracking_state") == "TRACKING"
            and int(after.get("seq") or 0) - int(before.get("seq") or 0) <= 2
            and isinstance(before.get("position_m"), list)
            and isinstance(after.get("position_m"), list)
        ]
        all_tracking_steps.extend(steps)
        all_consecutive_tracking_steps.extend(consecutive_steps)
        positions = [
            [float(value) for value in row["position_m"][:3]]
            for row in rows
            if isinstance(row.get("position_m"), list)
            and len(row["position_m"]) >= 3
        ]
        object_reports[object_id] = {
            "state_count": len(rows),
            "tracking_count": sum(
                row.get("tracking_state") == "TRACKING" for row in rows
            ),
            "final_tracking_state": str(rows[-1].get("tracking_state") or ""),
            "position_span_xyz_m": (
                [
                    max(position[index] for position in positions)
                    - min(position[index] for position in positions)
                    for index in range(3)
                ]
                if positions
                else [0.0, 0.0, 0.0]
            ),
            "minimum_z_m": (
                min(position[2] for position in positions) if positions else None
            ),
            "tracking_step_m": distribution(steps),
            "consecutive_tracking_step_m": distribution(consecutive_steps),
            "source_seq_range": [
                min(source_sequences),
                max(source_sequences),
            ],
            "maximum_source_seq_gap": max(
                (
                    after - before
                    for before, after in zip(
                        source_sequences, source_sequences[1:]
                    )
                ),
                default=0,
            ),
        }
    estimated_state_hz = len(states) / max(1.0e-6, input_duration_sec)
    state_coverage = len(states) / max(
        1, expected_count * input_frame_count
    )
    checks = {
        "object_count": len(by_object) == expected_count,
        "minimum_state_volume": len(states) >= max(50, expected_count * 100),
        "tracking_ratio": tracking_ratio >= 0.80,
        "tracking_step_p95": bool(
            all_tracking_steps
            and float(np.percentile(all_tracking_steps, 95)) <= 0.05
        ),
        "consecutive_tracking_step_max": bool(
            all_consecutive_tracking_steps
            and max(all_consecutive_tracking_steps) <= 0.10
        ),
        "support_penetration": all(
            report["minimum_z_m"] is not None
            and float(report["minimum_z_m"]) >= support_z_m - 0.08
            for report in object_reports.values()
        ),
        "stream_rate": estimated_state_hz >= expected_count * 5.0,
        "state_coverage": state_coverage >= 0.75,
        "maximum_source_seq_gap": all(
            report["maximum_source_seq_gap"] <= 80
            for report in object_reports.values()
        ),
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "state_count": len(states),
        "tracking_states": dict(tracking_counts),
        "tracking_ratio": tracking_ratio,
        "estimated_state_hz": estimated_state_hz,
        "state_coverage": state_coverage,
        "tracking_step_m": distribution(all_tracking_steps),
        "consecutive_tracking_step_m": distribution(
            all_consecutive_tracking_steps
        ),
        "objects": object_reports,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--dynamic-target-dir", required=True, type=Path)
    parser.add_argument("--robot-camera-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-object-count", type=int, default=2)
    parser.add_argument("--publish-hz", type=float, default=10.0)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--maximum-frames", type=int, default=0)
    parser.add_argument("--startup-timeout-sec", type=float, default=90.0)
    parser.add_argument("--support-z-m", type=float, default=0.79)
    parser.add_argument("--support-center-x-m", type=float, default=-0.735)
    parser.add_argument("--support-center-y-m", type=float, default=-0.02)
    parser.add_argument("--support-radius-m", type=float, default=0.45)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing existing output: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    frames = sorted(args.frames_dir.expanduser().resolve().glob("frame_*"))
    frames = [path for path in frames if (path / "meta.json").is_file()]
    frames = frames[:: max(1, int(args.frame_step))]
    if args.maximum_frames > 0:
        frames = frames[: args.maximum_frames]
    if not frames:
        raise ValueError("no complete saved RGB-D frames")
    frame_port, estimate_port, state_port, health_port = [free_port() for _ in range(4)]
    frame_endpoint = f"tcp://127.0.0.1:{frame_port}"
    estimate_endpoint = f"tcp://127.0.0.1:{estimate_port}"
    state_endpoint = f"tcp://127.0.0.1:{state_port}"
    health_endpoint = f"tcp://127.0.0.1:{health_port}"
    command = [
        str(FP_PYTHON),
        str(ROOT / "tools/run_g1_foundationpose_operation_service.py"),
        "--frame-subscribe-endpoint", frame_endpoint,
        "--estimate-bind-endpoint", estimate_endpoint,
        "--state-bind-endpoint", state_endpoint,
        "--health-bind-endpoint", health_endpoint,
        "--output-dir", str(args.output_dir / "foundationpose"),
        "--robot-camera-config", str(args.robot_camera_config.expanduser().resolve()),
        "--dynamic-target-dir", str(args.dynamic_target_dir.expanduser().resolve()),
        "--maximum-dynamic-targets", "32",
        "--maximum-targets-per-frame", "3",
        "--expected-width", "640",
        "--expected-height", "360",
        "--idle-timeout-sec", "60",
        "--registration-iterations", "6",
        "--tracking-iterations", "2",
        "--bootstrap-current-red-instances",
        "--bootstrap-level-camera-from-red-axes",
        "--enable-red-coke-mask-recovery",
        "--minimum-red-mask-axis-ratio", "2.0",
        "--minimum-red-mask-pixels", "1500",
        "--color-tracking-maximum-association-px", "100",
        "--color-recovery-maximum-association-px", "90",
        "--color-recovery-confirmation-frames", "3",
        "--current-red-bootstrap-confirmation-frames", "3",
        "--current-red-bootstrap-minimum-separation-px", "100",
        "--current-red-bootstrap-maximum-centroid-jitter-px", "20",
        "--disable-depth-recovery",
        "--anchor-reference-to-first-pose",
        "--anchor-reference-planar-only",
        "--run-local-rgbd-visual-odometry",
        "--support-contact-surface-z-m", str(args.support_z_m),
        "--support-contact-center-xy-m",
        str(args.support_center_x_m), str(args.support_center_y_m),
        "--support-contact-radius-m", str(args.support_radius_m),
        "--support-contact-release-height-m", "0.02",
        "--support-contact-release-rise-m", "0.004",
        "--support-contact-confirmation-frames", "5",
        "--state-symmetry-equivalence", "axial_z",
        "--state-minimum-distinct-object-separation-m", "0.055",
        "--state-maximum-upright-tilt-deg", "0",
        "--state-maximum-linear-speed-mps", "2.0",
        "--state-maximum-angular-speed-deg-s", "720",
        "--state-translation-slack-m", "0.025",
        "--state-angular-slack-deg", "10",
        "--state-jump-confirmation-frames", "5",
        "--state-reacquire-translation-m", "0.06",
        "--state-reacquire-angular-deg", "30",
        "--maximum-camera-depth-residual-m", "0.08",
        "--allow-unvalidated-camera-extrinsic",
    ]
    atomic_json(args.output_dir / "command.json", command)
    log = (args.output_dir / "service.log").open("x", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    context = zmq.Context.instance()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.bind(frame_endpoint)
    states_socket = context.socket(zmq.SUB)
    states_socket.setsockopt(zmq.SUBSCRIBE, b"")
    states_socket.setsockopt(zmq.LINGER, 0)
    states_socket.connect(state_endpoint)
    states: list[dict[str, Any]] = []
    try:
        deadline = time.monotonic() + args.startup_timeout_sec
        health: dict[str, Any] = {}
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"FoundationPose exited early: {process.returncode}")
            try:
                health = request_health(health_endpoint)
                if health.get("ready") is True and int(health.get("target_count") or 0) == args.expected_object_count:
                    break
            except zmq.ZMQError:
                pass
            time.sleep(0.25)
        else:
            raise TimeoutError(f"FoundationPose startup timeout; health={health}")
        time.sleep(1.0)
        first_meta = json.loads((frames[0] / "meta.json").read_text(encoding="utf-8"))
        last_meta = json.loads((frames[-1] / "meta.json").read_text(encoding="utf-8"))
        original_duration = max(
            1.0,
            float(last_meta.get("sent_time") or 0.0)
            - float(first_meta.get("sent_time") or 0.0),
        )
        period = 1.0 / max(0.1, float(args.publish_hz))
        for index, frame in enumerate(frames):
            if process.poll() is not None:
                raise RuntimeError(f"FoundationPose exited during replay: {process.returncode}")
            started = time.monotonic()
            header = json.loads((frame / "meta.json").read_text(encoding="utf-8"))
            header = rebase_header(header, time.time_ns())
            publisher.send_multipart(
                [
                    json.dumps(header, separators=(",", ":")).encode("utf-8"),
                    (frame / "rgb.png").read_bytes(),
                    (frame / "depth.png").read_bytes(),
                ]
            )
            while states_socket.poll(timeout=0):
                value = states_socket.recv_json()
                if isinstance(value, dict):
                    states.append(value)
            if index % 100 == 0:
                print(
                    f"replay frame {index + 1}/{len(frames)} states={len(states)}",
                    flush=True,
                )
            remaining = period - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
        try:
            final_health = request_health(health_endpoint)
        except zmq.ZMQError:
            final_health = {}
        for _ in range(5):
            publisher.send_multipart(
                [json.dumps({"message_type": "EOS"}).encode("utf-8"), b"", b""]
            )
            time.sleep(0.1)
        drain_deadline = time.monotonic() + 3.0
        while time.monotonic() < drain_deadline:
            if states_socket.poll(timeout=100):
                value = states_socket.recv_json()
                if isinstance(value, dict):
                    states.append(value)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=30)
        log.close()
        evaluation = evaluate_states(
            states,
            args.expected_object_count,
            args.support_z_m,
            original_duration,
            len(frames),
        )
        report = {
            "schema_version": "dream/g1-foundationpose-saved-rgbd-replay/v1",
            "status": evaluation["status"],
            "motion_command_published": False,
            "robot_or_camera_connected": False,
            "frames_dir": str(args.frames_dir.expanduser().resolve()),
            "frame_count": len(frames),
            "original_duration_sec": original_duration,
            "publish_hz": args.publish_hz,
            "dynamic_target_dir": str(args.dynamic_target_dir.expanduser().resolve()),
            "service_exit_status": process.returncode,
            "service_completed_with_report": (
                args.output_dir / "foundationpose/report.json"
            ).is_file(),
            "startup_health": health,
            "final_health": final_health,
            "evaluation": evaluation,
        }
        atomic_json(args.output_dir / "replay_report.json", report)
        with (args.output_dir / "object_states.jsonl").open("x", encoding="utf-8") as stream:
            for state in states:
                stream.write(json.dumps(state, ensure_ascii=False) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0 if report["status"] == "PASS" else 1
    finally:
        publisher.close(linger=0)
        states_socket.close(linger=0)
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
        if not log.closed:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
