#!/usr/bin/env python3
"""Publish nvblox RGB-D with tracked dynamic objects removed from depth."""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import json
from pathlib import Path
import signal
import sys
import time
from typing import Any

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
import trimesh
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.coke_target_bootstrap import (  # noqa: E402
    exclude_masks_from_depth,
    projected_mesh_mask,
)
from g1_rgbd_compressed_receiver import (  # noqa: E402
    make_camera_info_msg,
    make_depth_msg,
    make_image_msg,
    make_qos,
)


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-subscribe-endpoint", default="tcp://127.0.0.1:56122")
    parser.add_argument("--estimate-subscribe-endpoint", default="tcp://127.0.0.1:56124")
    parser.add_argument("--target-config", required=True, type=Path)
    parser.add_argument("--publish-prefix", default="/g1_nvblox_filtered")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dilation-px", type=int, default=5)
    parser.add_argument("--maximum-mask-ratio", type=float, default=0.35)
    parser.add_argument("--maximum-pending-frames", type=int, default=8)
    parser.add_argument("--idle-timeout-sec", type=float, default=60.0)
    parser.add_argument("--qos-reliability", choices=["best_effort", "reliable"], default="best_effort")
    parser.add_argument("--qos-depth", type=int, default=1)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if args.dilation_px < 0:
        parser.error("--dilation-px cannot be negative")
    if not 0.0 < args.maximum_mask_ratio < 1.0:
        parser.error("--maximum-mask-ratio must be within (0, 1)")
    if args.maximum_pending_frames < 1:
        parser.error("--maximum-pending-frames must be positive")
    return args


def load_targets(path: Path) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    source = path.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    targets = payload.get("targets") if isinstance(payload, dict) else None
    if not isinstance(targets, list) or not targets:
        raise ValueError("target config has no targets list")
    object_ids: list[str] = []
    vertices: dict[str, np.ndarray] = {}
    mesh_cache: dict[Path, np.ndarray] = {}
    for value in targets:
        if not isinstance(value, dict):
            raise ValueError("target config entry must be an object")
        object_id = str(value.get("object_id") or "")
        if not object_id or object_id in vertices:
            raise ValueError(f"invalid or duplicate target object_id: {object_id!r}")
        raw_mesh = Path(str(value.get("mesh_path") or "")).expanduser()
        mesh_path = raw_mesh if raw_mesh.is_absolute() else source.parent / raw_mesh
        mesh_path = mesh_path.resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(f"target registration mesh not found: {mesh_path}")
        if mesh_path not in mesh_cache:
            loaded = trimesh.load(mesh_path, force="mesh", process=False)
            mesh_cache[mesh_path] = np.asarray(loaded.vertices, dtype=np.float64)
        object_ids.append(object_id)
        vertices[object_id] = mesh_cache[mesh_path]
    return tuple(object_ids), vertices


class FilterPublisher(Node):
    def __init__(self, prefix: str, reliability: str, qos_depth: int) -> None:
        super().__init__("g1_dynamic_object_depth_filter")
        qos = make_qos(reliability, qos_depth)
        root = prefix.rstrip("/")
        self.rgb = self.create_publisher(Image, f"{root}/color/image_raw", qos)
        self.depth = self.create_publisher(Image, f"{root}/depth/image_rect_raw", qos)
        self.info = self.create_publisher(CameraInfo, f"{root}/color/camera_info", qos)
        self.depth_info = self.create_publisher(CameraInfo, f"{root}/depth/camera_info", qos)

    def publish(self, header: dict[str, Any], rgb: np.ndarray, depth_mm: np.ndarray) -> None:
        self.rgb.publish(make_image_msg(rgb, header))
        self.depth.publish(make_depth_msg(depth_mm, header))
        self.info.publish(make_camera_info_msg(header))
        self.depth_info.publish(
            make_camera_info_msg(
                header,
                stamp_key="depth_stamp",
                frame_id_key="depth_frame_id",
            )
        )


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    object_ids, mesh_vertices = load_targets(args.target_config)
    required = set(object_ids)
    rclpy.init()
    node = FilterPublisher(args.publish_prefix, args.qos_reliability, args.qos_depth)
    context = zmq.Context()
    frames = context.socket(zmq.SUB)
    frames.setsockopt(zmq.SUBSCRIBE, b"")
    frames.setsockopt(zmq.RCVHWM, args.maximum_pending_frames)
    frames.setsockopt(zmq.LINGER, 0)
    frames.connect(args.frame_subscribe_endpoint)
    estimates = context.socket(zmq.SUB)
    estimates.setsockopt(zmq.SUBSCRIBE, b"")
    estimates.setsockopt(zmq.RCVHWM, args.maximum_pending_frames * max(1, len(object_ids)))
    estimates.setsockopt(zmq.LINGER, 0)
    estimates.connect(args.estimate_subscribe_endpoint)
    poller = zmq.Poller()
    poller.register(frames, zmq.POLLIN)
    poller.register(estimates, zmq.POLLIN)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    pending_frames: OrderedDict[int, tuple[dict[str, Any], bytes, bytes, int]] = OrderedDict()
    poses_by_seq: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    received_frames = 0
    received_estimates = 0
    published_frames = 0
    rejected_estimates = 0
    evicted_incomplete_frames = 0
    projection_failures = 0
    masked_pixels: list[float] = []
    removed_valid_pixels: list[float] = []
    estimate_wait_ms: list[float] = []
    publish_ms: list[float] = []
    per_object_estimates: dict[str, int] = defaultdict(int)
    events_path = args.output_dir / "frames.jsonl"
    errors_path = args.output_dir / "errors.jsonl"
    started = time.monotonic()
    last_input = started

    def evict_if_needed() -> None:
        nonlocal evicted_incomplete_frames
        while len(pending_frames) > args.maximum_pending_frames:
            seq, _value = pending_frames.popitem(last=False)
            poses_by_seq.pop(seq, None)
            evicted_incomplete_frames += 1
        # Late PUB/SUB estimates can arrive after their depth frame was evicted.
        # Keep the side buffer bounded instead of retaining unusable poses.
        while len(poses_by_seq) > args.maximum_pending_frames * 2:
            stale = [seq for seq in poses_by_seq if seq not in pending_frames]
            if not stale:
                break
            poses_by_seq.pop(min(stale), None)

    with events_path.open("x", encoding="utf-8") as event_stream, errors_path.open(
        "x", encoding="utf-8"
    ) as error_stream:
        try:
            while not stopped["value"]:
                ready = dict(poller.poll(20))
                now = time.monotonic()
                if not ready and now - last_input >= args.idle_timeout_sec:
                    break
                if frames in ready:
                    while True:
                        try:
                            parts = frames.recv_multipart(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if len(parts) != 3:
                            continue
                        header = json.loads(parts[0].decode("utf-8"))
                        if header.get("capture_mode") != "manipulation_stream":
                            continue
                        seq = int(header.get("seq", -1))
                        if seq < 0:
                            continue
                        pending_frames[seq] = (header, parts[1], parts[2], time.time_ns())
                        pending_frames.move_to_end(seq)
                        received_frames += 1
                        last_input = now
                    evict_if_needed()
                if estimates in ready:
                    while True:
                        try:
                            payload = estimates.recv_json(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if payload.get("schema_version") != "dream/foundationpose-g1-estimate/v1":
                            rejected_estimates += 1
                            continue
                        seq = int(payload.get("source_frame_seq", -1))
                        object_id = str(payload.get("object_id") or "")
                        pose = payload.get("camera_T_object")
                        if seq < 0 or object_id not in required or pose is None:
                            rejected_estimates += 1
                            continue
                        try:
                            poses_by_seq[seq][object_id] = np.asarray(pose, dtype=np.float64)
                        except Exception:
                            rejected_estimates += 1
                            continue
                        received_estimates += 1
                        per_object_estimates[object_id] += 1
                        last_input = now

                complete = [
                    seq
                    for seq in pending_frames
                    if required.issubset(poses_by_seq.get(seq, {}))
                ]
                for seq in complete:
                    header, rgb_payload, depth_payload, frame_received_ns = pending_frames.pop(seq)
                    poses = poses_by_seq.pop(seq)
                    try:
                        process_started = time.perf_counter_ns()
                        rgb_bgr = cv2.imdecode(
                            np.frombuffer(rgb_payload, dtype=np.uint8), cv2.IMREAD_COLOR
                        )
                        depth_mm = cv2.imdecode(
                            np.frombuffer(depth_payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED
                        )
                        if rgb_bgr is None or depth_mm is None or depth_mm.ndim != 2:
                            raise ValueError("failed to decode synchronized RGB-D frame")
                        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
                        info = header.get("camera_info") or {}
                        camera_K = np.asarray(info.get("k") or (), dtype=np.float64).reshape(3, 3)
                        masks = [
                            projected_mesh_mask(
                                mesh_vertices[object_id],
                                poses[object_id],
                                camera_K,
                                depth_mm.shape,
                                dilation_px=args.dilation_px,
                            )
                            for object_id in object_ids
                        ]
                        union_pixels = int(np.count_nonzero(np.logical_or.reduce(masks)))
                        mask_ratio = union_pixels / float(depth_mm.size)
                        if mask_ratio <= 0.0 or mask_ratio > args.maximum_mask_ratio:
                            raise ValueError(
                                f"dynamic mask ratio {mask_ratio:.6f} outside (0, {args.maximum_mask_ratio}]"
                            )
                        filtered_depth, metrics = exclude_masks_from_depth(depth_mm, masks)
                        node.publish(header, rgb, filtered_depth)
                        rclpy.spin_once(node, timeout_sec=0.0)
                        published_ns = time.time_ns()
                        published_frames += 1
                        masked_pixels.append(float(metrics["union_pixels"]))
                        removed_valid_pixels.append(
                            float(metrics["removed_valid_depth_pixels"])
                        )
                        estimate_wait_ms.append(
                            max(0.0, (published_ns - frame_received_ns) * 1.0e-6)
                        )
                        publish_ms.append(
                            (time.perf_counter_ns() - process_started) * 1.0e-6
                        )
                        event_stream.write(
                            json.dumps(
                                {
                                    "source_frame_seq": seq,
                                    "status": "PUBLISHED",
                                    "object_ids": list(object_ids),
                                    "mask_ratio": mask_ratio,
                                    "published_ns": published_ns,
                                    **metrics,
                                },
                                separators=(",", ":"),
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        if published_frames % 5 == 0:
                            event_stream.flush()
                    except Exception as exc:
                        projection_failures += 1
                        error_stream.write(
                            json.dumps(
                                {
                                    "source_frame_seq": seq,
                                    "error_type": type(exc).__name__,
                                    "error": str(exc),
                                    "stamp_ns": time.time_ns(),
                                },
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        error_stream.flush()
        finally:
            frames.close(linger=0)
            estimates.close(linger=0)
            context.term()
            node.destroy_node()
            rclpy.shutdown()

    elapsed = time.monotonic() - started
    report = {
        "schema_version": "dream/dynamic-object-depth-filter-report/v1",
        "status": "PASS" if published_frames > 0 and projection_failures == 0 else "FAIL",
        "scope": "dynamic visual-object exclusion before static nvblox integration",
        "target_config": str(args.target_config.expanduser().resolve()),
        "object_ids": list(object_ids),
        "frame_subscribe_endpoint": args.frame_subscribe_endpoint,
        "estimate_subscribe_endpoint": args.estimate_subscribe_endpoint,
        "publish_prefix": args.publish_prefix,
        "received_frames": received_frames,
        "received_estimates": received_estimates,
        "per_object_estimates": dict(per_object_estimates),
        "published_filtered_frames": published_frames,
        "filtered_publish_hz": published_frames / max(elapsed, 1.0e-9),
        "rejected_estimates": rejected_estimates,
        "projection_failures": projection_failures,
        "evicted_incomplete_frames": evicted_incomplete_frames,
        "remaining_incomplete_frames": len(pending_frames),
        "masked_pixels": distribution(masked_pixels),
        "removed_valid_depth_pixels": distribution(removed_valid_pixels),
        "frame_to_filtered_publish_ms": distribution(estimate_wait_ms),
        "filter_publish_ms": distribution(publish_ms),
        "mask_authority": "FoundationPose camera_T_object plus metric registration mesh projection",
        "missing_pose_policy": "do_not_publish_that_depth_frame_to_nvblox",
        "raw_rgbd_to_foundationpose_unchanged": True,
        "ground_truth_consumed": False,
        "elapsed_wall_sec": elapsed,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
