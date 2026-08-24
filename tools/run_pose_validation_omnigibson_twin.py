#!/usr/bin/env python3
"""Render an independent OmniGibson twin driven only by estimated poses."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch as th
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.pose_validation_demo import (  # noqa: E402
    BOTTLE_PARTS,
    CAMERA_POSITION_M,
    ESTIMATE_SCHEMA_VERSION,
    TWIN_ACK_SCHEMA_VERSION,
    bottle_part_world_pose,
    camera_quaternion_opengl_xyzw,
    pose_components,
    pose_matrix,
    primitive_object_configs,
)
from dream.twin.schemas import ObjectTwinState  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimate-subscribe-endpoint", default="tcp://127.0.0.1:4472")
    parser.add_argument("--ack-bind-endpoint", default="tcp://127.0.0.1:4473")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--viewer-width", type=int, default=640)
    parser.add_argument("--viewer-height", type=int, default=900)
    parser.add_argument("--viewer-render-hz", type=float, default=30.0)
    parser.add_argument("--post-eos-hold-sec", type=float, default=3.0)
    args = parser.parse_args()
    if args.viewer_render_hz <= 0.0 or args.viewer_render_hz > 120.0:
        parser.error("--viewer-render-hz must be within (0, 120]")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    return args


def make_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "render": {
            "viewer_width": args.viewer_width,
            "viewer_height": args.viewer_height,
        },
        "scene": {"type": "Scene"},
        "objects": primitive_object_configs(),
    }


def main() -> int:
    args = parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("set OMNI_KIT_ACCEPT_EULA=YES only after the operator accepts the EULA")
    import omnigibson as og
    from omnigibson.macros import gm

    gm.HEADLESS = False
    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = og.Environment(configs=make_cfg(args))
    import carb

    objects = {obj.name: obj for obj in env.scene.objects}
    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RaytracedLighting")
    settings.set("/rtx/post/dlss/execMode", 2)
    settings.set("/rtx/reflections/enabled", False)
    settings.set("/rtx/indirectDiffuse/enabled", False)
    settings.set("/rtx/flow/enabled", False)
    if og.sim.viewer_camera is not None:
        og.sim.viewer_camera.set_position_orientation(
            position=th.tensor(CAMERA_POSITION_M, dtype=th.float32),
            orientation=th.tensor(camera_quaternion_opengl_xyzw(), dtype=th.float32),
            frame="world",
        )
    for _ in range(10):
        og.sim.render()

    context = zmq.Context()
    estimate_socket = context.socket(zmq.SUB)
    estimate_socket.setsockopt(zmq.SUBSCRIBE, b"")
    estimate_socket.setsockopt(zmq.RCVHWM, 100)
    estimate_socket.setsockopt(zmq.LINGER, 0)
    estimate_socket.connect(args.estimate_subscribe_endpoint)
    ack_socket = context.socket(zmq.PUB)
    ack_socket.setsockopt(zmq.SNDHWM, 1000)
    ack_socket.setsockopt(zmq.LINGER, 0)
    ack_socket.bind(args.ack_bind_endpoint)
    poller = zmq.Poller()
    poller.register(estimate_socket, zmq.POLLIN)

    stop = {"value": False}

    def request_stop(_signum: int, _frame: Any) -> None:
        stop["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    ack_path = args.output_dir / "acks.jsonl"
    applied = 0
    rejected = 0
    render_ms: list[float] = []
    started = time.monotonic()
    next_render = started
    eos_at: float | None = None
    last_camera_lock = 0.0
    with ack_path.open("x", encoding="utf-8") as ack_stream:
        try:
            while not stop["value"]:
                now = time.monotonic()
                if eos_at is not None and now - eos_at >= args.post_eos_hold_sec:
                    break
                ready = dict(poller.poll(timeout=0))
                if estimate_socket in ready:
                    while True:
                        try:
                            payload = estimate_socket.recv_json(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if payload.get("message_type") == "EOS":
                            eos_at = time.monotonic()
                            continue
                        received_ns = time.time_ns()
                        error: str | None = None
                        try:
                            if payload.get("schema_version") != ESTIMATE_SCHEMA_VERSION:
                                raise ValueError("unsupported estimate schema")
                            state = ObjectTwinState.from_dict(payload["state"])
                            root_pose = pose_matrix(state.position_m, state.quaternion_xyzw)
                            for part in BOTTLE_PARTS:
                                transform = bottle_part_world_pose(root_pose, part)
                                position, quaternion = pose_components(transform)
                                objects[f"{state.object_id}_{part.suffix}"].set_position_orientation(
                                    position=th.tensor(position, dtype=th.float32),
                                    orientation=th.tensor(quaternion, dtype=th.float32),
                                    frame="world",
                                )
                            applied += 1
                        except Exception as exc:
                            rejected += 1
                            error = f"{type(exc).__name__}: {exc}"
                        ack = {
                            "schema_version": TWIN_ACK_SCHEMA_VERSION,
                            "message_type": "TWIN_ACK",
                            "source_frame_seq": payload.get("source_frame_seq"),
                            "sensor_stamp_ns": payload.get("sensor_stamp_ns"),
                            "estimate_finished_ns": payload.get("inference_finished_ns"),
                            "received_ns": received_ns,
                            "applied_ns": time.time_ns(),
                            "status": "APPLIED" if error is None else "REJECTED",
                            "error": error,
                            "pose_source": "estimate_only",
                            "ground_truth_consumed": False,
                        }
                        ack_socket.send_json(ack)
                        ack_stream.write(json.dumps(ack, separators=(",", ":"), sort_keys=True) + "\n")
                        if (applied + rejected) % 5 == 0:
                            ack_stream.flush()
                now = time.monotonic()
                if now >= next_render:
                    render_started = time.perf_counter_ns()
                    og.sim.render()
                    render_ms.append((time.perf_counter_ns() - render_started) * 1.0e-6)
                    next_render += 1.0 / args.viewer_render_hz
                    if next_render < time.monotonic() - 1.0 / args.viewer_render_hz:
                        next_render = time.monotonic()
                else:
                    time.sleep(min(0.002, next_render - now))
                if time.monotonic() - last_camera_lock >= 1.0 and og.sim.viewer_camera is not None:
                    og.sim.viewer_camera.set_position_orientation(
                        position=th.tensor(CAMERA_POSITION_M, dtype=th.float32),
                        orientation=th.tensor(camera_quaternion_opengl_xyzw(), dtype=th.float32),
                        frame="world",
                    )
                    last_camera_lock = time.monotonic()
        finally:
            ack_stream.flush()
            estimate_socket.close(linger=0)
            ack_socket.close(linger=0)
            context.term()
            elapsed = time.monotonic() - started
            array = np.asarray(render_ms, dtype=np.float64)
            report = {
                "schema_version": "dream/foundationpose-sim-twin-report/v1",
                "applied": applied,
                "rejected": rejected,
                "elapsed_wall_sec": elapsed,
                "measured_viewer_fps": None if elapsed <= 0.0 else len(render_ms) / elapsed,
                "render_ms": {
                    "count": len(render_ms),
                    "median": None if not render_ms else float(np.median(array)),
                    "p95": None if not render_ms else float(np.percentile(array, 95)),
                    "max": None if not render_ms else float(np.max(array)),
                },
                "pose_source": "foundationpose_estimate_only",
                "ground_truth_consumed": False,
            }
            (args.output_dir / "twin_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            og.shutdown()
    return 0 if applied > 0 and rejected == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
