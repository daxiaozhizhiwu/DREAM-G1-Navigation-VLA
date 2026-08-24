#!/usr/bin/env python3
"""Publish RGB-D from three identical bottles with no identity or pose oracle."""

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

from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    IDENTICAL_GROUND_TRUTH_SCHEMA_VERSION,
    IDENTICAL_RGBD_SCHEMA_VERSION,
    IDENTICAL_SOURCE_SPECS,
    SOURCE_TRUTH_IDS,
    depth_instance_proposals,
    encode_identity_free_rgbd,
    identical_primitive_object_configs,
    identical_scenario_state,
)
from dream.twin.coke_can_validation_demo import (  # noqa: E402
    COKE_CAN_ASSET_ID,
    COKE_CAN_PHASE_DURATION_SEC,
    coke_can_object_configs,
    coke_can_scenario_state,
)
from dream.twin.pose_validation_demo import (  # noqa: E402
    BOTTLE_PARTS,
    CAMERA_POSITION_M,
    bottle_part_world_pose,
    camera_quaternion_opengl_xyzw,
    pose_components,
    world_T_camera_cv,
)
from dream.twin.room_scan_demo import (  # noqa: E402
    ROOM_OPERATION_START_SEC,
    full_room_object_configs,
    room_scan_pose,
)


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, th.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-bind-endpoint", default="tcp://127.0.0.1:4490")
    parser.add_argument("--ground-truth-bind-endpoint", default="tcp://127.0.0.1:4491")
    parser.add_argument(
        "--scan-clock-bind-endpoint",
        default="",
        help="Optional source-clock endpoint used to synchronize the mock G1 root.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--pre-sequence-hold-sec", type=float, default=8.0)
    parser.add_argument("--post-hold-sec", type=float, default=3.0)
    parser.add_argument(
        "--stream-start-delay-sec",
        type=float,
        default=0.0,
        help=(
            "Open and render the source window before publishing RGB-D. This "
            "lets a recorder capture the online map growing from an empty state."
        ),
    )
    parser.add_argument(
        "--visibility-blackout-sec",
        type=float,
        default=1.5,
        help=(
            "Per-object simulation-only sensor-visibility blackout beginning at "
            "phase second 8; the pose is not sent to estimator/twin."
        ),
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--scene-profile",
        choices=("tabletop", "room_scan"),
        default="tabletop",
    )
    parser.add_argument(
        "--asset-profile",
        choices=("temporary_proxy", "coke_can_v1"),
        default="temporary_proxy",
    )
    parser.add_argument("--visual-usd", type=Path)
    parser.add_argument(
        "--window-title", default="RGB-D Source Simulator - identical bottles, no IDs"
    )
    args = parser.parse_args()
    if args.rate_hz <= 0.0 or args.rate_hz > 30.0:
        parser.error("--rate-hz must be within (0, 30]")
    if args.visibility_blackout_sec < 0.0 or args.visibility_blackout_sec > 3.0:
        parser.error("--visibility-blackout-sec must be within [0, 3]")
    if args.stream_start_delay_sec < 0.0 or args.stream_start_delay_sec > 30.0:
        parser.error("--stream-start-delay-sec must be within [0, 30]")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if args.asset_profile == "coke_can_v1" and args.visual_usd is None:
        parser.error("--visual-usd is required for coke_can_v1")
    return args


def make_cfg(args: argparse.Namespace) -> dict[str, Any]:
    if args.scene_profile == "room_scan":
        initial_camera = room_scan_pose(0.0)
        camera_position = initial_camera.world_T_camera_cv[:3, 3].astype(float).tolist()
        camera_orientation = list(initial_camera.camera_quaternion_opengl_xyzw)
        clipping_max_m = 6.0
    else:
        camera_position = list(CAMERA_POSITION_M)
        camera_orientation = list(camera_quaternion_opengl_xyzw())
        clipping_max_m = 4.0
    object_configs = (
        coke_can_object_configs(SOURCE_TRUTH_IDS, args.visual_usd)
        if args.asset_profile == "coke_can_v1"
        else identical_primitive_object_configs(SOURCE_TRUTH_IDS)
    )
    if args.scene_profile == "room_scan":
        object_configs = [*object_configs, *full_room_object_configs()]
    return {
        "env": {
            "external_sensors": [
                {
                    "sensor_type": "VisionSensor",
                    "name": "identity_free_rgbd_cam",
                    "modalities": ["rgb", "depth_linear"],
                    "sensor_kwargs": {
                        "image_height": args.image_height,
                        "image_width": args.image_width,
                        "focal_length": 18.0,
                        "clipping_range": [0.1, clipping_max_m],
                    },
                    "position": camera_position,
                    "orientation": camera_orientation,
                    "pose_frame": "world",
                    "include_in_obs": False,
                }
            ]
        },
        "render": {"viewer_width": args.image_width, "viewer_height": args.image_height},
        "scene": {"type": "Scene"},
        "objects": object_configs,
    }


def set_sensor_pose(sensor: Any, args: argparse.Namespace, elapsed_sec: float) -> np.ndarray:
    if args.scene_profile != "room_scan":
        return world_T_camera_cv()
    pose = room_scan_pose(elapsed_sec)
    sensor.set_position_orientation(
        position=th.tensor(pose.world_T_camera_cv[:3, 3], dtype=th.float32),
        orientation=th.tensor(pose.camera_quaternion_opengl_xyzw, dtype=th.float32),
        frame="world",
    )
    return pose.world_T_camera_cv


def set_hidden_source_poses(
    objects: dict[str, Any],
    poses: dict[str, np.ndarray],
    *,
    asset_profile: str,
) -> None:
    if asset_profile == "coke_can_v1":
        for object_id, transform in poses.items():
            position, quaternion = pose_components(transform)
            objects[object_id].set_position_orientation(
                position=th.tensor(position, dtype=th.float32),
                orientation=th.tensor(quaternion, dtype=th.float32),
                frame="world",
            )
        return
    for spec in IDENTICAL_SOURCE_SPECS:
        for part in BOTTLE_PARTS:
            transform = bottle_part_world_pose(poses[spec.object_id], part)
            position, quaternion = pose_components(transform)
            objects[f"{spec.object_id}_{part.suffix}"].set_position_orientation(
                position=th.tensor(position, dtype=th.float32),
                orientation=th.tensor(quaternion, dtype=th.float32),
                frame="world",
            )


def make_display(rgb: np.ndarray, depth: np.ndarray, elapsed: float, rate_hz: float) -> np.ndarray:
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    valid = depth > 0.0
    normalized = np.zeros_like(depth, dtype=np.float32)
    normalized[valid] = np.clip((depth[valid] - 0.4) / 1.8, 0.0, 1.0)
    depth_vis = cv2.applyColorMap(
        np.rint((1.0 - normalized) * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    depth_vis[~valid] = 0
    for image, text in (
        (rgb_bgr, "SOURCE RGB: identical appearance; no object ID / mask / pose"),
        (depth_vis, "SOURCE metric depth (m): instance discovery is downstream"),
    ):
        cv2.putText(
            image,
            text,
            (10, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.51,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        rgb_bgr,
        f"t={elapsed:05.1f}s  capture={rate_hz:4.1f} Hz",
        (10, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([rgb_bgr, depth_vis])


def save_atomic_operation_frame(
    output_dir: Path,
    *,
    seq: int,
    stamp_ns: int,
    rgb: np.ndarray,
    depth_m: np.ndarray,
    camera_K: np.ndarray,
    world_T_camera: np.ndarray,
) -> dict[str, Any]:
    """Freeze one identity-free RGB-D frame in the live receiver layout.

    The Coke bootstrap and live G1 path consume an atomic ``latest.json``
    pointer whose target contains RGB, millimetre depth, intrinsics and pose
    metadata from exactly one capture.  Writing the same layout in simulation
    exercises that production boundary without exposing simulator object IDs,
    masks or poses.
    """

    recent = output_dir / "relay_recent"
    frame_dir = recent / f"frame_{int(seq):08d}_{int(stamp_ns)}"
    frame_dir.mkdir(parents=True, exist_ok=False)
    rgb_bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    depth_mm = np.rint(
        np.clip(np.asarray(depth_m, dtype=np.float32), 0.0, 65.535) * 1000.0
    ).astype(np.uint16)
    rgb_path = frame_dir / "rgb.png"
    depth_path = frame_dir / "depth.png"
    intrinsics_path = frame_dir / "intrinsics.npy"
    metadata_path = frame_dir / "meta.json"
    if not cv2.imwrite(str(rgb_path), rgb_bgr):
        raise RuntimeError(f"failed to save operation RGB: {rgb_path}")
    if not cv2.imwrite(str(depth_path), depth_mm):
        raise RuntimeError(f"failed to save operation depth: {depth_path}")
    np.save(intrinsics_path, np.asarray(camera_K, dtype=np.float64), allow_pickle=False)
    metadata = {
        "schema_version": "dream/simulated-operation-rgbd-frame/v1",
        "seq": int(seq),
        "stamp_ns": int(stamp_ns),
        "rgb_stamp": int(stamp_ns),
        "depth_stamp": int(stamp_ns),
        "frame_id": "map",
        "world_T_camera": np.asarray(world_T_camera, dtype=np.float64).tolist(),
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "frame_contains_object_id": False,
        "frame_contains_instance_mask": False,
        "frame_contains_object_pose": False,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    pointer = {
        "schema_version": "dream/atomic-rgbd-frame-pointer/v1",
        "frame_dir": str(frame_dir.resolve()),
        "seq": int(seq),
        "stamp_ns": int(stamp_ns),
    }
    recent.mkdir(parents=True, exist_ok=True)
    temporary = recent / f".latest.{os.getpid()}.tmp"
    temporary.write_text(
        json.dumps(pointer, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, recent / "latest.json")
    return {**pointer, "metadata": metadata}


def production_shaped_operation_header(
    *,
    seq: int,
    stamp_ns: int,
    sequence_elapsed_sec: float,
    source_wall_elapsed_sec: float,
    camera_K: np.ndarray,
    world_T_camera: np.ndarray,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Build the identity-free simulator/G1 operation transport boundary."""

    stamp_sec = int(stamp_ns // 1_000_000_000)
    stamp_nanosec = int(stamp_ns % 1_000_000_000)
    intrinsics = np.asarray(camera_K, dtype=np.float64).reshape(3, 3)
    camera_pose = np.asarray(world_T_camera, dtype=np.float64).reshape(4, 4)
    return {
        "message_type": "FRAME",
        "seq": int(seq),
        "stamp_ns": int(stamp_ns),
        "elapsed_sec": float(sequence_elapsed_sec),
        "source_wall_elapsed_sec": float(source_wall_elapsed_sec),
        "camera_K": intrinsics.astype(float).tolist(),
        "world_T_camera": camera_pose.astype(float).tolist(),
        "width": int(width),
        "height": int(height),
        "identity_contract": "no object id, instance mask, semantic label, or object pose",
        # Production-shaped operation fields let the real G1 FoundationPose
        # service consume this simulator without a privileged adapter.  The
        # synthetic rig deliberately uses map_T_base == map_T_camera with the
        # separately labelled identity camera extrinsic; no object identity,
        # mask, or pose is introduced here.
        "magic": "G1RGBD_COMPRESSED_V1",
        "capture_mode": "manipulation_stream",
        "capture_request_id": "simulation_offline_mainline",
        "operation_stream_active": True,
        "is_mapping_keyframe": False,
        "synthetic": True,
        "sent_time": stamp_ns * 1.0e-9,
        "rgb_stamp": {"sec": stamp_sec, "nanosec": stamp_nanosec},
        "depth_stamp": {"sec": stamp_sec, "nanosec": stamp_nanosec},
        "rgb_frame_id": "simulated_g1_color_optical_frame",
        "depth_frame_id": "simulated_g1_color_optical_frame",
        "camera_info": {
            "width": int(width),
            "height": int(height),
            "k": intrinsics.reshape(-1).astype(float).tolist(),
        },
        "base_pose_matrix": camera_pose.astype(float).tolist(),
        "base_pose_stamp_sec": stamp_ns * 1.0e-9,
        "base_pose_frame_id": "map",
        "base_pose_child_frame_id": "simulated_camera_as_base",
        "rgb_odom_delta_sec": 0.0,
        "source_topics": {
            "rgb": "simulation/identity_free/rgb",
            "depth": "simulation/identity_free/depth",
            "camera_info": "simulation/identity_free/camera_info",
        },
    }


def main() -> int:
    args = parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("set OMNI_KIT_ACCEPT_EULA=YES only after accepting the EULA")
    import omnigibson as og
    from omnigibson.macros import gm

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
    sensor = env.external_sensors["identity_free_rgbd_cam"]
    objects = {obj.name: obj for obj in env.scene.objects}
    for _ in range(12):
        og.sim.render()
        sensor.get_obs()

    context = zmq.Context()
    frames = context.socket(zmq.PUB)
    frames.setsockopt(zmq.SNDHWM, 2)
    frames.setsockopt(zmq.LINGER, 0)
    frames.bind(args.frame_bind_endpoint)
    truth_socket = context.socket(zmq.PUB)
    truth_socket.setsockopt(zmq.SNDHWM, 100)
    truth_socket.setsockopt(zmq.LINGER, 0)
    truth_socket.bind(args.ground_truth_bind_endpoint)
    clock_socket = None
    if args.scan_clock_bind_endpoint:
        clock_socket = context.socket(zmq.PUB)
        clock_socket.setsockopt(zmq.SNDHWM, 2)
        clock_socket.setsockopt(zmq.LINGER, 0)
        clock_socket.bind(args.scan_clock_bind_endpoint)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    gt_path = args.output_dir / "ground_truth.jsonl"
    started = time.monotonic()
    next_frame = started
    previous_ns: int | None = None
    periods: list[float] = []
    valid_depth_ratios: list[float] = []
    frame_count = 0
    visibility_blackout_frames = 0
    camera_positions: list[np.ndarray] = []
    scan_clock_messages = 0
    operation_frame: dict[str, Any] | None = None
    clipping_max_m = 6.0 if args.scene_profile == "room_scan" else 4.0
    sequence_duration = (
        len(SOURCE_TRUTH_IDS) * COKE_CAN_PHASE_DURATION_SEC
        if args.asset_profile == "coke_can_v1"
        else 48.0
    )
    total_duration = args.pre_sequence_hold_sec + sequence_duration + args.post_hold_sec
    cv2.namedWindow(args.window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window_title, args.image_width, args.image_height * 2)
    try:
        if args.stream_start_delay_sec > 0.0:
            delay_started = time.monotonic()
            initial_poses = (
                coke_can_scenario_state(0.0)
                if args.asset_profile == "coke_can_v1"
                else identical_scenario_state(0.0)
            )
            set_hidden_source_poses(
                objects, initial_poses, asset_profile=args.asset_profile
            )
            set_sensor_pose(sensor, args, 0.0)
            while (
                not stopped["value"]
                and time.monotonic() - delay_started < args.stream_start_delay_sec
            ):
                og.sim.render()
                waiting_obs, _ = sensor.get_obs()
                waiting_rgb = as_numpy(waiting_obs["rgb"])
                if waiting_rgb.shape[-1] == 4:
                    waiting_rgb = waiting_rgb[..., :3]
                waiting_depth = as_numpy(waiting_obs["depth_linear"]).squeeze()
                waiting_display = make_display(
                    np.clip(waiting_rgb, 0, 255).astype(np.uint8),
                    waiting_depth.astype(np.float32),
                    0.0,
                    0.0,
                )
                remaining_delay = max(
                    0.0,
                    args.stream_start_delay_sec
                    - (time.monotonic() - delay_started),
                )
                cv2.putText(
                    waiting_display,
                    f"RGB-D/TF stream starts in {remaining_delay:04.1f}s; nvblox map is empty",
                    (10, 78),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (30, 30, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(args.window_title, waiting_display)
                cv2.waitKey(1)
                time.sleep(0.03)
            started = time.monotonic()
            next_frame = started
        with gt_path.open("x", encoding="utf-8") as gt_stream:
            while not stopped["value"]:
                wall_elapsed = time.monotonic() - started
                if wall_elapsed >= total_duration:
                    break
                if args.max_frames and frame_count >= args.max_frames:
                    break
                sequence_elapsed = max(0.0, wall_elapsed - args.pre_sequence_hold_sec)
                hidden_poses = (
                    coke_can_scenario_state(sequence_elapsed)
                    if args.asset_profile == "coke_can_v1"
                    else identical_scenario_state(sequence_elapsed)
                )
                set_hidden_source_poses(
                    objects, hidden_poses, asset_profile=args.asset_profile
                )
                world_T_camera = set_sensor_pose(sensor, args, wall_elapsed)
                camera_positions.append(world_T_camera[:3, 3].copy())
                blackout_active = False
                if args.asset_profile == "coke_can_v1" and args.visibility_blackout_sec > 0.0:
                    active_index = min(
                        len(SOURCE_TRUTH_IDS) - 1,
                        int(sequence_elapsed // COKE_CAN_PHASE_DURATION_SEC),
                    )
                    phase_time = sequence_elapsed - active_index * COKE_CAN_PHASE_DURATION_SEC
                    blackout_active = 8.0 <= phase_time < 8.0 + args.visibility_blackout_sec
                    active_id = SOURCE_TRUTH_IDS[active_index]
                    for object_id in SOURCE_TRUTH_IDS:
                        objects[object_id].visible = not (
                            blackout_active and object_id == active_id
                        )
                    visibility_blackout_frames += int(blackout_active)
                og.sim.render()
                obs, _ = sensor.get_obs()
                rgb = as_numpy(obs["rgb"])
                if rgb.shape[-1] == 4:
                    rgb = rgb[..., :3]
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                depth = as_numpy(obs["depth_linear"]).squeeze().astype(np.float32)
                depth[~np.isfinite(depth)] = 0.0
                depth[(depth < 0.1) | (depth > clipping_max_m)] = 0.0
                valid_depth_ratios.append(float(np.count_nonzero(depth)) / depth.size)
                stamp_ns = time.time_ns()
                if previous_ns is not None:
                    periods.append((stamp_ns - previous_ns) * 1e-9)
                previous_ns = stamp_ns
                measured_rate = 0.0 if not periods else 1.0 / max(np.median(periods[-30:]), 1e-6)
                camera_K = as_numpy(sensor.intrinsic_matrix).astype(float)
                header = production_shaped_operation_header(
                    seq=frame_count,
                    stamp_ns=stamp_ns,
                    sequence_elapsed_sec=sequence_elapsed,
                    source_wall_elapsed_sec=wall_elapsed,
                    camera_K=camera_K,
                    world_T_camera=world_T_camera,
                    width=args.image_width,
                    height=args.image_height,
                )
                if (
                    args.scene_profile == "room_scan"
                    and wall_elapsed < float(ROOM_OPERATION_START_SEC)
                ):
                    header["capture_mode"] = "mapping_keyframe"
                    header["capture_request_id"] = ""
                    header["operation_stream_active"] = False
                    header["is_mapping_keyframe"] = True
                frames.send_multipart(encode_identity_free_rgbd(header, rgb, depth))
                operation_start_wall_sec = (
                    float(ROOM_OPERATION_START_SEC)
                    if args.scene_profile == "room_scan"
                    else 0.0
                )
                if operation_frame is None and wall_elapsed >= operation_start_wall_sec:
                    operation_frame = save_atomic_operation_frame(
                        args.output_dir,
                        seq=frame_count,
                        stamp_ns=stamp_ns,
                        rgb=rgb,
                        depth_m=depth,
                        camera_K=np.asarray(header["camera_K"], dtype=np.float64),
                        world_T_camera=world_T_camera,
                    )
                if clock_socket is not None:
                    scan_pose = room_scan_pose(wall_elapsed)
                    clock_socket.send_json(
                        {
                            "schema_version": "dream/room-scan-clock/v1",
                            "message_type": "ROOM_SCAN_CLOCK",
                            "seq": frame_count,
                            "stamp_ns": stamp_ns,
                            "source_wall_elapsed_sec": wall_elapsed,
                            "phase": scan_pose.phase,
                            "root_position_m": list(scan_pose.root_position_m),
                            "root_quaternion_xyzw": list(
                                scan_pose.root_quaternion_xyzw
                            ),
                        }
                    )
                    scan_clock_messages += 1
                if frame_count == 0:
                    cv2.imwrite(
                        str(args.output_dir / "source_rgb_0000.png"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    )
                    cv2.imwrite(
                        str(args.output_dir / "source_depth_0000.png"),
                        np.rint(np.clip(depth, 0.0, 65.535) * 1000.0).astype(
                            np.uint16
                        ),
                    )
                    proposals = depth_instance_proposals(
                        depth,
                        np.asarray(header["camera_K"], dtype=np.float64),
                        np.asarray(header["world_T_camera"], dtype=np.float64),
                    )
                    for proposal_index, proposal in enumerate(proposals, start=1):
                        cv2.imwrite(
                            str(
                                args.output_dir
                                / f"source_instance_mask_{proposal_index:03d}.png"
                            ),
                            proposal.mask.astype(np.uint8) * 255,
                        )
                gt = {
                    "schema_version": IDENTICAL_GROUND_TRUTH_SCHEMA_VERSION,
                    "message_type": "GROUND_TRUTH",
                    "source_frame_seq": frame_count,
                    "stamp_ns": stamp_ns,
                    "objects": [
                        {
                            "source_truth_id": truth_id,
                            "world_T_object": hidden_poses[truth_id].astype(float).tolist(),
                        }
                        for truth_id in SOURCE_TRUTH_IDS
                    ],
                    "evaluation_only": True,
                    "used_by_estimator": False,
                }
                truth_socket.send_json(gt)
                gt_stream.write(json.dumps(gt, separators=(",", ":"), sort_keys=True) + "\n")
                if frame_count % 5 == 0:
                    gt_stream.flush()
                display = make_display(rgb, depth, sequence_elapsed, measured_rate)
                cv2.imshow(args.window_title, display)
                cv2.waitKey(1)
                if frame_count in {0, 160, 320, 480}:
                    cv2.imwrite(str(args.output_dir / f"source_frame_{frame_count:04d}.png"), display)
                frame_count += 1
                next_frame += 1.0 / args.rate_hz
                remaining = next_frame - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
            eos = {
                "schema_version": IDENTICAL_RGBD_SCHEMA_VERSION,
                "message_type": "EOS",
                "seq": frame_count,
                "stamp_ns": time.time_ns(),
            }
            for _ in range(3):
                frames.send_multipart([json.dumps(eos).encode(), b"", b""])
                truth_socket.send_json(
                    {**eos, "schema_version": IDENTICAL_GROUND_TRUTH_SCHEMA_VERSION}
                )
                time.sleep(0.05)
    finally:
        cv2.destroyAllWindows()
        frames.close(linger=0)
        truth_socket.close(linger=0)
        if clock_socket is not None:
            clock_socket.close(linger=0)
        context.term()
        elapsed = time.monotonic() - started
        rates = [1.0 / value for value in periods if value > 0]
        report = {
            "schema_version": "dream/foundationpose-identical-source-report/v1",
            "frames": frame_count,
            "elapsed_wall_sec": elapsed,
            "configured_rate_hz": args.rate_hz,
            "stream_start_delay_sec": args.stream_start_delay_sec,
            "capture_rate_hz_median": None if not rates else float(np.median(rates)),
            "valid_depth_ratio_median": (
                None if not valid_depth_ratios else float(np.median(valid_depth_ratios))
            ),
            "objects": 3,
            "asset_profile": args.asset_profile,
            "scene_profile": args.scene_profile,
            "room_operation_start_sec": (
                ROOM_OPERATION_START_SEC
                if args.scene_profile == "room_scan"
                else None
            ),
            "head_camera_pose_source": (
                "shared_room_scan_trajectory"
                if args.scene_profile == "room_scan"
                else "fixed_world_pose"
            ),
            "head_camera_path_length_m": (
                0.0
                if len(camera_positions) < 2
                else float(
                    np.linalg.norm(np.diff(np.stack(camera_positions), axis=0), axis=1).sum()
                )
            ),
            "scan_clock_messages": scan_clock_messages,
            "asset_id": (
                COKE_CAN_ASSET_ID
                if args.asset_profile == "coke_can_v1"
                else "identical_bottle_temporary_metric_proxy"
            ),
            "visual_usd": (
                None
                if args.visual_usd is None
                else str(args.visual_usd.expanduser().resolve())
            ),
            "all_instances_same_geometry": True,
            "all_instances_same_color": True,
            "all_instances_same_semantic_class": True,
            "frame_contains_object_id": False,
            "frame_contains_instance_mask": False,
            "frame_contains_object_pose": False,
            "visibility_blackout_frames": visibility_blackout_frames,
            "visibility_blackout_sec_per_object": args.visibility_blackout_sec,
            "visibility_blackout_contract": (
                "simulation-only missing visual evidence; pose remains isolated in evaluation truth"
            ),
            "ground_truth_used_by_estimator": False,
            "operation_bootstrap_frame": operation_frame,
        }
        (args.output_dir / "source_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        og.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
