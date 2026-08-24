#!/usr/bin/env python3
"""Render three identical twin objects driven only by estimated track poses."""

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

from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    IDENTICAL_ESTIMATE_SCHEMA_VERSION,
    IDENTICAL_TWIN_ACK_SCHEMA_VERSION,
    TRACK_IDS,
    identical_primitive_object_configs,
)
from dream.twin.coke_can_validation_demo import coke_can_object_configs  # noqa: E402
from dream.twin.pose_validation_demo import (  # noqa: E402
    BOTTLE_PARTS,
    CAMERA_POSITION_M,
    bottle_part_world_pose,
    camera_quaternion_opengl_xyzw,
    pose_components,
    pose_matrix,
)
from dream.twin.schemas import ObjectTwinState  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimate-subscribe-endpoint", default="tcp://127.0.0.1:4492")
    parser.add_argument("--ack-bind-endpoint", default="tcp://127.0.0.1:4493")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--viewer-width", type=int, default=640)
    parser.add_argument("--viewer-height", type=int, default=900)
    parser.add_argument("--viewer-render-hz", type=float, default=20.0)
    parser.add_argument("--post-eos-hold-sec", type=float, default=3.0)
    parser.add_argument(
        "--asset-profile",
        choices=("temporary_proxy", "coke_can_v1"),
        default="temporary_proxy",
    )
    parser.add_argument("--visual-usd", type=Path)
    args = parser.parse_args()
    if args.viewer_render_hz <= 0.0 or args.viewer_render_hz > 120.0:
        parser.error("--viewer-render-hz must be within (0, 120]")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if args.asset_profile == "coke_can_v1" and args.visual_usd is None:
        parser.error("--visual-usd is required for coke_can_v1")
    return args


def make_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "render": {"viewer_width": args.viewer_width, "viewer_height": args.viewer_height},
        "scene": {"type": "Scene"},
        "objects": (
            coke_can_object_configs(TRACK_IDS, args.visual_usd)
            if args.asset_profile == "coke_can_v1"
            else identical_primitive_object_configs(TRACK_IDS)
        ),
    }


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


def main() -> int:
    args = parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("set OMNI_KIT_ACCEPT_EULA=YES only after accepting the NVIDIA EULA")
    import omnigibson as og
    from omnigibson.macros import gm

    gm.HEADLESS = False
    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = og.Environment(configs=make_cfg(args))
    import carb

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RaytracedLighting")
    settings.set("/rtx/post/dlss/execMode", 2)
    settings.set("/rtx/reflections/enabled", False)
    settings.set("/rtx/indirectDiffuse/enabled", False)
    settings.set("/rtx/flow/enabled", False)
    objects = {obj.name: obj for obj in env.scene.objects}
    if og.sim.viewer_camera is not None:
        og.sim.viewer_camera.set_position_orientation(
            position=th.tensor(CAMERA_POSITION_M, dtype=th.float32),
            orientation=th.tensor(camera_quaternion_opengl_xyzw(), dtype=th.float32),
            frame="world",
        )
    for _ in range(10):
        og.sim.render()

    context = zmq.Context()
    estimates = context.socket(zmq.SUB)
    estimates.setsockopt(zmq.SUBSCRIBE, b"")
    estimates.setsockopt(zmq.RCVHWM, 1000)
    estimates.setsockopt(zmq.LINGER, 0)
    estimates.connect(args.estimate_subscribe_endpoint)
    acks = context.socket(zmq.PUB)
    acks.setsockopt(zmq.SNDHWM, 1000)
    acks.setsockopt(zmq.LINGER, 0)
    acks.bind(args.ack_bind_endpoint)
    poller = zmq.Poller()
    poller.register(estimates, zmq.POLLIN)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    ack_path = args.output_dir / "acks.jsonl"
    applied = 0
    rejected = 0
    applied_by_track = {track_id: 0 for track_id in TRACK_IDS}
    render_ms: list[float] = []
    started = time.monotonic()
    next_render = started
    eos_at: float | None = None
    last_camera_lock = 0.0
    with ack_path.open("x", encoding="utf-8") as stream:
        try:
            while not stopped["value"]:
                now = time.monotonic()
                if eos_at is not None and now - eos_at >= args.post_eos_hold_sec:
                    break
                ready = dict(poller.poll(timeout=0))
                if estimates in ready:
                    while True:
                        try:
                            payload = estimates.recv_json(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if payload.get("message_type") == "EOS":
                            eos_at = time.monotonic()
                            continue
                        received_ns = time.time_ns()
                        error: str | None = None
                        track_id: str | None = None
                        try:
                            if payload.get("schema_version") != IDENTICAL_ESTIMATE_SCHEMA_VERSION:
                                raise ValueError("unsupported identical-estimate schema")
                            state = ObjectTwinState.from_dict(payload["state"])
                            track_id = state.object_id
                            if track_id not in TRACK_IDS:
                                raise ValueError(f"unknown persistent track: {track_id}")
                            if args.asset_profile == "coke_can_v1":
                                objects[track_id].set_position_orientation(
                                    position=th.tensor(state.position_m, dtype=th.float32),
                                    orientation=th.tensor(
                                        state.quaternion_xyzw, dtype=th.float32
                                    ),
                                    frame="world",
                                )
                            else:
                                root_pose = pose_matrix(
                                    state.position_m, state.quaternion_xyzw
                                )
                                for part in BOTTLE_PARTS:
                                    transform = bottle_part_world_pose(root_pose, part)
                                    position, quaternion = pose_components(transform)
                                    objects[f"{track_id}_{part.suffix}"].set_position_orientation(
                                        position=th.tensor(position, dtype=th.float32),
                                        orientation=th.tensor(quaternion, dtype=th.float32),
                                        frame="world",
                                    )
                            applied += 1
                            applied_by_track[track_id] += 1
                        except Exception as exc:
                            rejected += 1
                            error = f"{type(exc).__name__}: {exc}"
                        applied_ns = time.time_ns()
                        ack = {
                            "schema_version": IDENTICAL_TWIN_ACK_SCHEMA_VERSION,
                            "message_type": "TWIN_ACK",
                            "estimate_seq": payload.get("estimate_seq"),
                            "source_frame_seq": payload.get("source_frame_seq"),
                            "track_id": track_id,
                            "sensor_stamp_ns": payload.get("sensor_stamp_ns"),
                            "estimate_finished_ns": payload.get("inference_finished_ns"),
                            "received_ns": received_ns,
                            "applied_ns": applied_ns,
                            "status": "APPLIED" if error is None else "REJECTED",
                            "error": error,
                            "pose_source": "foundationpose_estimate_only",
                            "ground_truth_consumed": False,
                        }
                        acks.send_json(ack)
                        stream.write(json.dumps(ack, separators=(",", ":"), sort_keys=True) + "\n")
                        if (applied + rejected) % 10 == 0:
                            stream.flush()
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
            stream.flush()
            estimates.close(linger=0)
            acks.close(linger=0)
            context.term()
            elapsed = time.monotonic() - started
            report = {
                "schema_version": "dream/foundationpose-identical-twin-report/v1",
                "applied": applied,
                "applied_by_track": applied_by_track,
                "rejected": rejected,
                "elapsed_wall_sec": elapsed,
                "measured_viewer_fps": None if elapsed <= 0 else len(render_ms) / elapsed,
                "render_ms": distribution(render_ms),
                "objects_share_exact_geometry_color_and_class": True,
                "pose_source": "foundationpose_estimate_only",
                "ground_truth_consumed": False,
                "asset_profile": args.asset_profile,
                "visual_usd": (
                    None
                    if args.visual_usd is None
                    else str(args.visual_usd.expanduser().resolve())
                ),
            }
            (args.output_dir / "twin_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(json.dumps(report, indent=2, sort_keys=True), flush=True)
            og.shutdown()
    return 0 if applied > 0 and rejected == 0 and all(applied_by_track.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
