#!/usr/bin/env python3
"""Render the isolated tabletop source scene and publish RGB-D plus one mask.

Object ground truth is written and published on a separate evaluation-only
channel.  The FoundationPose process never subscribes to that channel.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch as th
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.pose_validation_demo import (  # noqa: E402
    BOTTLE_PARTS,
    BOTTLE_SPECS,
    CAMERA_POSITION_M,
    GROUND_TRUTH_SCHEMA_VERSION,
    PHASE_DURATION_SEC,
    RGBD_SCHEMA_VERSION,
    bottle_part_world_pose,
    camera_quaternion_opengl_xyzw,
    encode_rgbd_parts,
    pose_components,
    primitive_object_configs,
    scenario_state,
    world_T_camera_cv,
)


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, th.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-bind-endpoint", default="tcp://127.0.0.1:4470")
    parser.add_argument("--ground-truth-bind-endpoint", default="tcp://127.0.0.1:4471")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--pre-sequence-hold-sec", type=float, default=5.0)
    parser.add_argument("--post-hold-sec", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--window-title", default="RGB-D Source Simulator")
    args = parser.parse_args()
    if args.rate_hz <= 0.0 or args.rate_hz > 30.0:
        parser.error("--rate-hz must be within (0, 30]")
    if args.image_width < 320 or args.image_height < 240:
        parser.error("RGB-D resolution is too small")
    if args.pre_sequence_hold_sec < 0.0 or args.post_hold_sec < 0.0:
        parser.error("hold durations must be non-negative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    return args


def make_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "env": {
            "external_sensors": [
                {
                    "sensor_type": "VisionSensor",
                    "name": "pose_validation_cam",
                    "modalities": ["rgb", "depth_linear", "seg_semantic"],
                    "sensor_kwargs": {
                        "image_height": args.image_height,
                        "image_width": args.image_width,
                        "focal_length": 18.0,
                        "clipping_range": [0.1, 4.0],
                    },
                    "position": list(CAMERA_POSITION_M),
                    "orientation": list(camera_quaternion_opengl_xyzw()),
                    "pose_frame": "world",
                    "include_in_obs": False,
                }
            ]
        },
        "render": {
            "viewer_width": args.image_width,
            "viewer_height": args.image_height,
        },
        "scene": {"type": "Scene"},
        "objects": primitive_object_configs(),
    }


def set_bottle_poses(objects: dict[str, Any], root_poses: dict[str, np.ndarray]) -> None:
    for spec in BOTTLE_SPECS:
        root_pose = root_poses[spec.object_id]
        for part in BOTTLE_PARTS:
            transform = bottle_part_world_pose(root_pose, part)
            position, quaternion = pose_components(transform)
            objects[f"{spec.object_id}_{part.suffix}"].set_position_orientation(
                position=th.tensor(position, dtype=th.float32),
                orientation=th.tensor(quaternion, dtype=th.float32),
                frame="world",
            )


def source_display(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    *,
    active_object: str,
    elapsed_sec: float,
    rate_hz: float,
) -> np.ndarray:
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    highlighted = rgb_bgr.copy()
    highlighted[mask] = (
        0.35 * highlighted[mask] + 0.65 * np.array([40, 220, 255], dtype=np.float32)
    ).astype(np.uint8)
    valid = depth > 0.0
    clipped = np.zeros_like(depth, dtype=np.float32)
    clipped[valid] = np.clip((depth[valid] - 0.4) / 1.8, 0.0, 1.0)
    depth_u8 = np.rint((1.0 - clipped) * 255.0).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
    depth_vis[~valid] = 0
    cv2.putText(
        highlighted,
        "SOURCE RGB + oracle initialization mask (yellow)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        highlighted,
        f"active: {active_object}   t={elapsed_sec:05.1f}s   capture={rate_hz:4.1f} Hz",
        (12, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        depth_vis,
        "SOURCE metric depth (m)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([highlighted, depth_vis])


def main() -> int:
    args = parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("set OMNI_KIT_ACCEPT_EULA=YES only after the operator accepts the EULA")

    import omnigibson as og
    from omnigibson.macros import gm
    from omnigibson.utils.constants import semantic_class_name_to_id

    gm.HEADLESS = True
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
    sensor = env.external_sensors["pose_validation_cam"]
    objects = {obj.name: obj for obj in env.scene.objects}
    for _ in range(12):
        og.sim.render()
        sensor.get_obs()

    semantic_ids = semantic_class_name_to_id()
    context = zmq.Context()
    frame_socket = context.socket(zmq.PUB)
    frame_socket.setsockopt(zmq.SNDHWM, 2)
    frame_socket.setsockopt(zmq.LINGER, 0)
    frame_socket.bind(args.frame_bind_endpoint)
    gt_socket = context.socket(zmq.PUB)
    gt_socket.setsockopt(zmq.SNDHWM, 100)
    gt_socket.setsockopt(zmq.LINGER, 0)
    gt_socket.bind(args.ground_truth_bind_endpoint)

    stop = {"value": False}

    def request_stop(_signum: int, _frame: Any) -> None:
        stop["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    gt_path = args.output_dir / "ground_truth.jsonl"
    started = time.monotonic()
    next_frame = started
    frame_count = 0
    capture_periods: list[float] = []
    mask_pixel_counts: list[int] = []
    valid_depth_ratios: list[float] = []
    previous_capture_ns: int | None = None
    total_duration = (
        args.pre_sequence_hold_sec
        + len(BOTTLE_SPECS) * PHASE_DURATION_SEC
        + args.post_hold_sec
    )
    cv2.namedWindow(args.window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window_title, args.image_width, args.image_height * 2)
    try:
        with gt_path.open("x", encoding="utf-8") as gt_stream:
            while not stop["value"]:
                elapsed = time.monotonic() - started
                if elapsed >= total_duration:
                    break
                if args.max_frames > 0 and frame_count >= args.max_frames:
                    break
                sequence_elapsed = max(0.0, elapsed - args.pre_sequence_hold_sec)
                active, root_poses, _ = scenario_state(sequence_elapsed)
                set_bottle_poses(objects, root_poses)
                og.sim.render()
                obs, _ = sensor.get_obs()
                rgb = as_numpy(obs["rgb"])
                if rgb.shape[-1] == 4:
                    rgb = rgb[..., :3]
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                depth = as_numpy(obs["depth_linear"]).squeeze().astype(np.float32)
                depth[~np.isfinite(depth)] = 0.0
                depth[(depth < 0.1) | (depth > 4.0)] = 0.0
                segmentation = as_numpy(obs["seg_semantic"]).squeeze()
                mask = segmentation == semantic_ids[active.semantic_class]
                mask_pixels = int(np.count_nonzero(mask))
                valid_depth_ratio = float(np.count_nonzero(depth)) / float(depth.size)
                mask_pixel_counts.append(mask_pixels)
                valid_depth_ratios.append(valid_depth_ratio)
                if mask_pixels < 80:
                    raise RuntimeError(
                        f"active-object semantic mask is too small for {active.object_id}: "
                        f"{mask_pixels} pixels"
                    )
                stamp_ns = time.time_ns()
                if previous_capture_ns is not None:
                    capture_periods.append((stamp_ns - previous_capture_ns) * 1.0e-9)
                previous_capture_ns = stamp_ns
                measured_rate = (
                    0.0 if not capture_periods else 1.0 / max(np.median(capture_periods[-30:]), 1.0e-6)
                )
                root_pose = root_poses[active.object_id]
                header = {
                    "message_type": "FRAME",
                    "seq": frame_count,
                    "stamp_ns": stamp_ns,
                    "elapsed_sec": sequence_elapsed,
                    "source_wall_elapsed_sec": elapsed,
                    "active_object_id": active.object_id,
                    "semantic_class": active.semantic_class,
                    "camera_K": as_numpy(sensor.intrinsic_matrix).astype(float).tolist(),
                    "world_T_camera": world_T_camera_cv().astype(float).tolist(),
                    "width": args.image_width,
                    "height": args.image_height,
                    "mask_source": "omnigibson_oracle_semantic_initialization_and_visibility_audit",
                    "ground_truth_endpoint_exposed_to_estimator": False,
                }
                frame_socket.send_multipart(encode_rgbd_parts(header, rgb, depth, mask))
                gt = {
                    "schema_version": GROUND_TRUTH_SCHEMA_VERSION,
                    "message_type": "GROUND_TRUTH",
                    "source_frame_seq": frame_count,
                    "stamp_ns": stamp_ns,
                    "object_id": active.object_id,
                    "world_T_object": root_pose.astype(float).tolist(),
                    "evaluation_only": True,
                    "used_by_pose_estimator": False,
                }
                gt_socket.send_json(gt)
                gt_stream.write(json.dumps(gt, separators=(",", ":"), sort_keys=True) + "\n")
                if frame_count % 5 == 0:
                    gt_stream.flush()
                display = source_display(
                    rgb,
                    depth,
                    mask,
                    active_object=active.object_id,
                    elapsed_sec=sequence_elapsed,
                    rate_hz=measured_rate,
                )
                cv2.imshow(args.window_title, display)
                cv2.waitKey(1)
                if frame_count in {0, 5, 165, 325}:
                    cv2.imwrite(str(args.output_dir / f"source_frame_{frame_count:04d}.png"), display)
                frame_count += 1
                next_frame += 1.0 / args.rate_hz
                remaining = next_frame - time.monotonic()
                if remaining > 0.0:
                    time.sleep(remaining)

            eos = {
                "schema_version": RGBD_SCHEMA_VERSION,
                "message_type": "EOS",
                "seq": frame_count,
                "stamp_ns": time.time_ns(),
            }
            for _ in range(3):
                frame_socket.send_multipart(
                    [json.dumps(eos).encode("utf-8"), b"", b"", b""]
                )
                gt_socket.send_json({**eos, "schema_version": GROUND_TRUTH_SCHEMA_VERSION})
                time.sleep(0.05)
    finally:
        cv2.destroyAllWindows()
        frame_socket.close(linger=0)
        gt_socket.close(linger=0)
        context.term()
        elapsed_wall = time.monotonic() - started
        rates = [1.0 / item for item in capture_periods if item > 0.0]
        report = {
            "schema_version": "dream/foundationpose-sim-source-report/v1",
            "frames": frame_count,
            "elapsed_wall_sec": elapsed_wall,
            "configured_rate_hz": args.rate_hz,
            "measured_capture_rate_hz_median": None if not rates else float(np.median(rates)),
            "measured_capture_rate_hz_p95": None if not rates else float(np.percentile(rates, 95)),
            "mask_pixels_min": None if not mask_pixel_counts else int(min(mask_pixel_counts)),
            "mask_pixels_median": (
                None if not mask_pixel_counts else float(np.median(mask_pixel_counts))
            ),
            "valid_depth_ratio_min": (
                None if not valid_depth_ratios else float(min(valid_depth_ratios))
            ),
            "valid_depth_ratio_median": (
                None if not valid_depth_ratios else float(np.median(valid_depth_ratios))
            ),
            "pre_sequence_hold_sec": args.pre_sequence_hold_sec,
            "source_scene": "isolated_table_three_asymmetric_bottle_proxies",
            "camera_pitch_description": "approximately 30 degrees downward from horizontal",
            "ground_truth_used_by_estimator": False,
            "mask_scope": "oracle semantic mask; pose-only validation",
            "output_dir": str(args.output_dir.resolve()),
        }
        (args.output_dir / "source_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        # OmniKit shutdown may terminate the Python process before statements
        # after it run, so all validation artifacts are committed above.
        og.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
