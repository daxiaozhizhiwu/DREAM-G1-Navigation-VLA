#!/usr/bin/env python3
"""Publish a synthetic G1 state synchronized to the RGB-D room-scan clock."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from dream.twin.g1_state import RootPose  # noqa: E402
from dream.twin.room_scan_demo import room_scan_pose  # noqa: E402
from run_g1_state_replay import mock_state  # noqa: E402


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "maximum": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "maximum": float(np.max(array)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock-subscribe-endpoint", required=True)
    parser.add_argument("--bind-endpoint", required=True)
    parser.add_argument("--publish-hz", type=float, default=30.0)
    parser.add_argument("--duration-sec", type=float, default=180.0)
    parser.add_argument("--maximum-clock-extrapolation-sec", type=float, default=0.20)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.publish_hz <= 0.0 or args.publish_hz > 100.0:
        parser.error("--publish-hz must be within (0, 100]")
    if args.maximum_clock_extrapolation_sec < 0.0:
        parser.error("--maximum-clock-extrapolation-sec must be non-negative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    return args


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = zmq.Context()
    clock = context.socket(zmq.SUB)
    clock.setsockopt(zmq.SUBSCRIBE, b"")
    clock.setsockopt(zmq.RCVHWM, 2)
    clock.setsockopt(zmq.CONFLATE, 1)
    clock.setsockopt(zmq.LINGER, 0)
    clock.connect(args.clock_subscribe_endpoint)
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.SNDHWM, 2)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.bind(args.bind_endpoint)
    poller = zmq.Poller()
    poller.register(clock, zmq.POLLIN)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    latest_clock: dict[str, Any] | None = None
    latest_clock_received = 0.0
    received = 0
    rejected = 0
    published = 0
    root_samples: list[np.ndarray] = []
    extrapolations_ms: list[float] = []
    first_publish_monotonic: float | None = None
    last_publish_monotonic: float | None = None
    started = time.monotonic()
    next_publish = started
    record_path = args.output_dir / "g1_states.jsonl"
    try:
        with record_path.open("x", encoding="utf-8") as record:
            while not stopped["value"] and time.monotonic() - started < args.duration_sec:
                ready = dict(poller.poll(timeout=2))
                if clock in ready:
                    try:
                        message = clock.recv_json()
                        if message.get("schema_version") != "dream/room-scan-clock/v1":
                            raise ValueError("unsupported room scan clock schema")
                        latest_clock = message
                        latest_clock_received = time.monotonic()
                        received += 1
                    except Exception:
                        rejected += 1
                now = time.monotonic()
                if latest_clock is None or now < next_publish:
                    time.sleep(min(0.002, max(0.0, next_publish - now)))
                    continue
                extrapolation = min(
                    args.maximum_clock_extrapolation_sec,
                    max(0.0, now - latest_clock_received),
                )
                elapsed = float(latest_clock["source_wall_elapsed_sec"]) + extrapolation
                pose = room_scan_pose(elapsed)
                stamp_ns = time.time_ns()
                base = mock_state(published, stamp_ns, elapsed)
                root = RootPose(
                    frame_id="mock_map",
                    position_m=pose.root_position_m,
                    quaternion_xyzw=pose.root_quaternion_xyzw,
                    source="mock",
                    stamp_ns=stamp_ns,
                )
                state = replace(
                    base,
                    root_pose=root,
                    imu_quaternion_xyzw=root.quaternion_xyzw,
                )
                payload = state.to_dict()
                publisher.send_json(payload)
                if first_publish_monotonic is None:
                    first_publish_monotonic = now
                last_publish_monotonic = now
                record.write(json.dumps(payload, separators=(",", ":")) + "\n")
                if published % 30 == 0:
                    record.flush()
                root_samples.append(np.asarray(root.position_m, dtype=np.float64))
                extrapolations_ms.append(extrapolation * 1000.0)
                published += 1
                next_publish += 1.0 / args.publish_hz
                if next_publish < now - 0.5:
                    next_publish = now
    finally:
        clock.close(linger=0)
        publisher.close(linger=0)
        context.term()
    path_length = 0.0
    span = np.zeros(3, dtype=np.float64)
    if len(root_samples) >= 2:
        stacked = np.stack(root_samples)
        path_length = float(np.linalg.norm(np.diff(stacked, axis=0), axis=1).sum())
        span = np.ptp(stacked, axis=0)
    report = {
        "schema_version": "dream/g1-room-scan-state-report/v1",
        "status": "PASS" if received > 0 and published > 0 and rejected == 0 else "FAIL",
        "state_source": "synthetic_mock",
        "clock_source": "omnigibson_rgbd_source",
        "received_clock_messages": received,
        "rejected_clock_messages": rejected,
        "published_states": published,
        "measured_publish_hz": (
            None
            if first_publish_monotonic is None or last_publish_monotonic is None
            else max(0, published - 1)
            / max(last_publish_monotonic - first_publish_monotonic, 1.0e-9)
        ),
        "root_path_length_m": path_length,
        "root_position_span_m": span.astype(float).tolist(),
        "clock_extrapolation_ms": distribution(extrapolations_ms),
        "maximum_clock_extrapolation_sec": args.maximum_clock_extrapolation_sec,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
