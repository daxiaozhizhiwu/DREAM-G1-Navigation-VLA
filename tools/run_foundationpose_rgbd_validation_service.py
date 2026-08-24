#!/usr/bin/env python3
"""Run official FoundationPose on the controlled simulator RGB-D stream.

This validation service intentionally has no ground-truth input argument.  It
uses an oracle semantic mask only for each active object's initialization,
then runs FoundationPose tracking from RGB-D.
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

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.pose_validation_demo import (  # noqa: E402
    BOTTLE_SPECS,
    ESTIMATE_SCHEMA_VERSION,
    RGBD_SCHEMA_VERSION,
    decode_rgbd_parts,
    pose_components,
)
from dream.twin.schemas import ObjectTwinState, TrackingState  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundationpose-root", required=True, type=Path)
    parser.add_argument("--asset-dir", required=True, type=Path)
    parser.add_argument("--frame-subscribe-endpoint", default="tcp://127.0.0.1:4470")
    parser.add_argument("--estimate-bind-endpoint", default="tcp://127.0.0.1:4472")
    parser.add_argument("--health-bind-endpoint", default="tcp://127.0.0.1:4479")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--registration-iterations", type=int, default=4)
    parser.add_argument("--tracking-iterations", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    if args.registration_iterations < 1 or args.tracking_iterations < 1:
        parser.error("FoundationPose iteration counts must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    return args


def stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def main() -> int:
    args = parse_args()
    fp_root = args.foundationpose_root.expanduser().resolve()
    build_dir = fp_root / "mycpp" / "build"
    if not (fp_root / "estimater.py").is_file():
        raise FileNotFoundError(f"FoundationPose repository missing: {fp_root}")
    for path in (fp_root, build_dir):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    for spec in BOTTLE_SPECS:
        mesh_path = args.asset_dir / f"{spec.object_id}.obj"
        if not mesh_path.is_file():
            raise FileNotFoundError(f"registration mesh missing: {mesh_path}")

    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    import nvdiffrast.torch as dr
    import torch
    import trimesh
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
    from Utils import set_logging_format, set_seed

    set_logging_format()
    set_seed(0)
    model_load_started = time.perf_counter_ns()
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    estimators: dict[str, Any] = {}
    for spec in BOTTLE_SPECS:
        mesh = trimesh.load(args.asset_dir / f"{spec.object_id}.obj", force="mesh")
        estimators[spec.object_id] = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            debug_dir=str(args.output_dir / f"debug_{spec.object_id}"),
            debug=0,
            glctx=glctx,
        )
    model_load_ms = (time.perf_counter_ns() - model_load_started) * 1.0e-6

    context = zmq.Context()
    frame_socket = context.socket(zmq.SUB)
    frame_socket.setsockopt(zmq.SUBSCRIBE, b"")
    frame_socket.setsockopt(zmq.RCVHWM, 3)
    frame_socket.setsockopt(zmq.LINGER, 0)
    frame_socket.connect(args.frame_subscribe_endpoint)
    estimate_socket = context.socket(zmq.PUB)
    estimate_socket.setsockopt(zmq.SNDHWM, 100)
    estimate_socket.setsockopt(zmq.LINGER, 0)
    estimate_socket.bind(args.estimate_bind_endpoint)
    health_socket = context.socket(zmq.REP)
    health_socket.setsockopt(zmq.LINGER, 0)
    health_socket.bind(args.health_bind_endpoint)
    poller = zmq.Poller()
    poller.register(frame_socket, zmq.POLLIN)
    poller.register(health_socket, zmq.POLLIN)

    stop = {"value": False}

    def request_stop(_signum: int, _frame: Any) -> None:
        stop["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    initialized: set[str] = set()
    initial_mask_pixels: dict[str, int] = {}
    inference_ms: list[float] = []
    registration_ms: list[float] = []
    tracking_ms: list[float] = []
    source_to_estimate_ms: list[float] = []
    estimates = 0
    drained_frames = 0
    failed_frames = 0
    eos_received = False
    estimate_path = args.output_dir / "estimates.jsonl"
    error_path = args.output_dir / "errors.jsonl"
    started = time.monotonic()
    with estimate_path.open("x", encoding="utf-8") as estimate_stream, error_path.open(
        "x", encoding="utf-8"
    ) as error_stream:
        try:
            while not stop["value"] and not eos_received:
                ready = dict(poller.poll(200))
                if health_socket in ready:
                    _ = health_socket.recv()
                    health_socket.send_json(
                        {
                            "ready": True,
                            "runtime": "NVlabs/FoundationPose research repository",
                            "model_load_ms": model_load_ms,
                            "ground_truth_input": False,
                            "gpu": torch.cuda.get_device_name(0),
                        }
                    )
                if frame_socket not in ready:
                    continue
                parts = frame_socket.recv_multipart()
                # Keep latency bounded by processing the newest complete frame.
                while True:
                    try:
                        newer = frame_socket.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    parts = newer
                    drained_frames += 1
                header = json.loads(parts[0].decode("utf-8"))
                if header.get("message_type") == "EOS":
                    eos_received = True
                    break
                if header.get("schema_version") != RGBD_SCHEMA_VERSION:
                    raise ValueError(f"unexpected RGB-D schema: {header.get('schema_version')}")
                header, rgb, depth, mask = decode_rgbd_parts(parts)
                object_id = str(header["active_object_id"])
                spec = next(item for item in BOTTLE_SPECS if item.object_id == object_id)
                estimator = estimators[object_id]
                mode = "register" if object_id not in initialized else "track"
                started_ns = time.time_ns()
                inference_started = time.perf_counter_ns()
                try:
                    if mode == "register":
                        pixels = int(np.count_nonzero(mask))
                        if pixels < 80:
                            raise ValueError(f"initial mask too small: {pixels} pixels")
                        initial_mask_pixels[object_id] = pixels
                        camera_T_object = estimator.register(
                            K=np.asarray(header["camera_K"], dtype=np.float64),
                            rgb=rgb,
                            depth=depth,
                            ob_mask=mask,
                            iteration=args.registration_iterations,
                        )
                        initialized.add(object_id)
                    else:
                        camera_T_object = estimator.track_one(
                            rgb=rgb,
                            depth=depth,
                            K=np.asarray(header["camera_K"], dtype=np.float64),
                            iteration=args.tracking_iterations,
                        )
                    inference_finished = time.perf_counter_ns()
                    finished_ns = time.time_ns()
                    duration_ms = (inference_finished - inference_started) * 1.0e-6
                    inference_ms.append(duration_ms)
                    (registration_ms if mode == "register" else tracking_ms).append(duration_ms)
                    world_T_object = (
                        np.asarray(header["world_T_camera"], dtype=np.float64)
                        @ np.asarray(camera_T_object, dtype=np.float64)
                    )
                    position, quaternion = pose_components(world_T_object)
                    visible_ratio = min(
                        1.0,
                        float(np.count_nonzero(mask))
                        / max(1, initial_mask_pixels.get(object_id, int(np.count_nonzero(mask)))),
                    )
                    covariance = np.zeros((6, 6), dtype=np.float64)
                    covariance[0, 0] = covariance[1, 1] = covariance[2, 2] = 0.02**2
                    covariance[3, 3] = covariance[4, 4] = covariance[5, 5] = np.deg2rad(10.0) ** 2
                    state = ObjectTwinState(
                        seq=estimates,
                        stamp_ns=int(header["stamp_ns"]),
                        frame_id="world",
                        object_id=object_id,
                        semantic_class=spec.semantic_class,
                        asset_id=f"{object_id}_temporary_metric_proxy",
                        position_m=tuple(position),
                        quaternion_xyzw=tuple(quaternion),
                        covariance_6x6=tuple(covariance.reshape(-1).astype(float)),
                        tracking_state=TrackingState.TRACKING,
                        quality=0.0,
                        visible_ratio=visible_ratio,
                        source="foundationpose_research_sim_validation",
                        parent_id="validation_table",
                    )
                    source_latency = max(0.0, (finished_ns - int(header["stamp_ns"])) * 1.0e-6)
                    source_to_estimate_ms.append(source_latency)
                    payload = {
                        "schema_version": ESTIMATE_SCHEMA_VERSION,
                        "message_type": "ESTIMATE",
                        "source_frame_seq": int(header["seq"]),
                        "sensor_stamp_ns": int(header["stamp_ns"]),
                        "inference_started_ns": started_ns,
                        "inference_finished_ns": finished_ns,
                        "inference_duration_ms": duration_ms,
                        "source_to_estimate_ms": source_latency,
                        "mode": mode,
                        "camera_T_object": np.asarray(camera_T_object).astype(float).tolist(),
                        "state": state.to_dict(),
                        "runtime": "NVlabs/FoundationPose research repository",
                        "runtime_commit": "a1b694b83e633c2cb6115b9063d940a687759392",
                        "mask_scope": "oracle semantic mask used for registration; tracking uses RGB-D",
                        "quality_calibrated": False,
                        "covariance_scope": "fixed conservative heuristic, not learned uncertainty",
                        "ground_truth_consumed": False,
                    }
                    estimate_socket.send_json(payload)
                    estimate_stream.write(
                        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
                    )
                    if estimates % 5 == 0:
                        estimate_stream.flush()
                    estimates += 1
                except Exception as exc:
                    failed_frames += 1
                    initialized.discard(object_id)
                    record = {
                        "source_frame_seq": int(header["seq"]),
                        "object_id": object_id,
                        "mode": mode,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "stamp_ns": time.time_ns(),
                    }
                    error_stream.write(json.dumps(record, sort_keys=True) + "\n")
                    error_stream.flush()
                if args.max_frames > 0 and estimates >= args.max_frames:
                    break
        finally:
            eos = {
                "schema_version": ESTIMATE_SCHEMA_VERSION,
                "message_type": "EOS",
                "estimates": estimates,
                "stamp_ns": time.time_ns(),
            }
            for _ in range(3):
                estimate_socket.send_json(eos)
                time.sleep(0.03)
            frame_socket.close(linger=0)
            estimate_socket.close(linger=0)
            health_socket.close(linger=0)
            context.term()

    report = {
        "schema_version": "dream/foundationpose-sim-service-report/v1",
        "runtime": "NVlabs/FoundationPose research repository",
        "runtime_commit": "a1b694b83e633c2cb6115b9063d940a687759392",
        "gpu": torch.cuda.get_device_name(0),
        "model_load_ms": model_load_ms,
        "registration_iterations": args.registration_iterations,
        "tracking_iterations": args.tracking_iterations,
        "estimates": estimates,
        "failed_frames": failed_frames,
        "drained_stale_frames": drained_frames,
        "initialized_objects": sorted(initialized),
        "inference_ms": stats(inference_ms),
        "registration_ms": stats(registration_ms),
        "tracking_ms": stats(tracking_ms),
        "source_to_estimate_ms": stats(source_to_estimate_ms),
        "elapsed_wall_sec": time.monotonic() - started,
        "ground_truth_consumed": False,
        "mask_scope": "oracle semantic mask for pose-only simulation validation",
        "production_deployment_claim": False,
        "output_dir": str(args.output_dir.resolve()),
    }
    (args.output_dir / "service_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if estimates > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
