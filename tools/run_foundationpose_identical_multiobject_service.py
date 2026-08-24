#!/usr/bin/env python3
"""Track three identical bottles without source-provided identities or masks."""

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

from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    IDENTICAL_ASSET_ID,
    IDENTICAL_ESTIMATE_SCHEMA_VERSION,
    IDENTICAL_RGBD_SCHEMA_VERSION,
    IDENTICAL_SEMANTIC_CLASS,
    TRACK_IDS,
    associate_tracks,
    bootstrap_track_assignment,
    decode_identity_free_rgbd,
    depth_instance_proposals,
)
from dream.twin.pose_validation_demo import pose_components  # noqa: E402
from dream.twin.schemas import ObjectTwinState, TrackingState  # noqa: E402


FORBIDDEN_ORACLE_FIELDS = {
    "active_object_id",
    "object_id",
    "world_T_object",
    "instance_mask",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundationpose-root", required=True, type=Path)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--frame-subscribe-endpoint", default="tcp://127.0.0.1:4490")
    parser.add_argument("--estimate-bind-endpoint", default="tcp://127.0.0.1:4492")
    parser.add_argument("--health-bind-endpoint", default="tcp://127.0.0.1:4494")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--registration-iterations", type=int, default=4)
    parser.add_argument("--tracking-iterations", type=int, default=2)
    parser.add_argument("--reinitialize-gate-m", type=float, default=0.22)
    parser.add_argument(
        "--tracking-start-source-seq",
        type=int,
        default=0,
        help=(
            "Ignore earlier RGB-D frames and initialize operation tracking at this "
            "source sequence. This is a lifecycle boundary, not an object-pose input."
        ),
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--asset-id", default=IDENTICAL_ASSET_ID)
    parser.add_argument("--semantic-class", default=IDENTICAL_SEMANTIC_CLASS)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if args.registration_iterations < 1 or args.tracking_iterations < 1:
        parser.error("iteration counts must be positive")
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
    mesh_path = args.mesh.expanduser().resolve()
    build_dir = fp_root / "mycpp/build"
    if not (fp_root / "estimater.py").is_file() or not mesh_path.is_file():
        raise FileNotFoundError("FoundationPose repository or identical mesh is missing")
    for path in (fp_root, build_dir):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import nvdiffrast.torch as dr
    import torch
    import trimesh
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
    from Utils import set_logging_format, set_seed

    set_logging_format()
    set_seed(0)
    loaded_started = time.perf_counter_ns()
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    mesh = trimesh.load(mesh_path, force="mesh")
    estimators = {
        track_id: FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            debug_dir=str(args.output_dir / f"debug_{track_id}"),
            debug=0,
            glctx=glctx,
        )
        for track_id in TRACK_IDS
    }
    model_load_ms = (time.perf_counter_ns() - loaded_started) * 1e-6

    context = zmq.Context()
    frames = context.socket(zmq.SUB)
    frames.setsockopt(zmq.SUBSCRIBE, b"")
    frames.setsockopt(zmq.RCVHWM, 3)
    frames.setsockopt(zmq.LINGER, 0)
    frames.connect(args.frame_subscribe_endpoint)
    estimates_socket = context.socket(zmq.PUB)
    estimates_socket.setsockopt(zmq.SNDHWM, 1000)
    estimates_socket.setsockopt(zmq.LINGER, 0)
    estimates_socket.bind(args.estimate_bind_endpoint)
    health = context.socket(zmq.REP)
    health.setsockopt(zmq.LINGER, 0)
    health.bind(args.health_bind_endpoint)
    poller = zmq.Poller()
    poller.register(frames, zmq.POLLIN)
    poller.register(health, zmq.POLLIN)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    initialized = False
    initial_pixels: dict[str, int] = {}
    estimate_count = 0
    processed_frames = 0
    drained_frames = 0
    pre_tracking_frames = 0
    failed_frames = 0
    incomplete_proposal_frames = 0
    reinitializations = 0
    reinitializations_after_occlusion = 0
    occluded_hold_estimates = 0
    last_visible_world_poses: dict[str, np.ndarray] = {}
    # Identity association is anchored by observed depth-component centroids,
    # not by FoundationPose translations.  This prevents estimator drift
    # during a long camera scan from moving an identity anchor onto a
    # neighboring identical can.
    last_visible_centroids: dict[str, np.ndarray] = {}
    occluded_tracks: set[str] = set()
    proposal_counts: list[float] = []
    proposal_ms: list[float] = []
    association_distances: list[float] = []
    registration_ms: list[float] = []
    tracking_ms: list[float] = []
    source_to_estimate_ms: list[float] = []
    observed_header_keys: set[str] = set()
    forbidden_seen: set[str] = set()
    eos_received = False
    started = time.monotonic()
    estimate_path = args.output_dir / "estimates.jsonl"
    association_path = args.output_dir / "associations.jsonl"
    error_path = args.output_dir / "errors.jsonl"
    with estimate_path.open("x", encoding="utf-8") as estimate_stream, association_path.open(
        "x", encoding="utf-8"
    ) as association_stream, error_path.open("x", encoding="utf-8") as error_stream:
        try:
            while not stopped["value"] and not eos_received:
                ready = dict(poller.poll(200))
                if health in ready:
                    _ = health.recv()
                    health.send_json(
                        {
                            "ready": True,
                            "runtime": "NVlabs/FoundationPose research repository",
                            "gpu": torch.cuda.get_device_name(0),
                            "model_load_ms": model_load_ms,
                            "object_identity_input": False,
                            "instance_mask_input": False,
                            "ground_truth_input": False,
                            "identity_method": "persistent observed-depth centroid anchors + FoundationPose",
                        }
                    )
                if frames not in ready:
                    continue
                parts = frames.recv_multipart()
                while True:
                    try:
                        newer = frames.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    parts = newer
                    drained_frames += 1
                raw_header = json.loads(parts[0].decode("utf-8"))
                if raw_header.get("message_type") == "EOS":
                    eos_received = True
                    break
                observed_header_keys.update(raw_header)
                forbidden_seen.update(FORBIDDEN_ORACLE_FIELDS.intersection(raw_header))
                if raw_header.get("schema_version") != IDENTICAL_RGBD_SCHEMA_VERSION:
                    raise ValueError(f"unexpected schema: {raw_header.get('schema_version')}")
                header, rgb, depth = decode_identity_free_rgbd(parts)
                if int(header["seq"]) < args.tracking_start_source_seq:
                    pre_tracking_frames += 1
                    continue
                proposal_started = time.perf_counter_ns()
                proposals = depth_instance_proposals(
                    depth,
                    np.asarray(header["camera_K"], dtype=np.float64),
                    np.asarray(header["world_T_camera"], dtype=np.float64),
                )
                proposal_ms.append((time.perf_counter_ns() - proposal_started) * 1e-6)
                if len(proposals) > len(TRACK_IDS):
                    proposals = sorted(proposals, key=lambda item: item.pixels, reverse=True)[
                        : len(TRACK_IDS)
                    ]
                    proposals = sorted(proposals, key=lambda item: item.centroid_world_m[0])
                proposal_counts.append(float(len(proposals)))
                if len(proposals) != len(TRACK_IDS):
                    incomplete_proposal_frames += 1
                frame_started_ns = time.time_ns()
                modes: dict[str, str] = {}
                world_poses: dict[str, np.ndarray] = {}
                assignments: dict[str, int] = {}
                distances: dict[str, float] = {}
                try:
                    K = np.asarray(header["camera_K"], dtype=np.float64)
                    world_T_camera = np.asarray(header["world_T_camera"], dtype=np.float64)
                    if not initialized:
                        assignments = bootstrap_track_assignment(proposals)
                        for track_id in TRACK_IDS:
                            proposal = proposals[assignments[track_id]]
                            inference_started = time.perf_counter_ns()
                            camera_T_object = estimators[track_id].register(
                                K=K,
                                rgb=rgb,
                                depth=depth,
                                ob_mask=proposal.mask,
                                iteration=args.registration_iterations,
                            )
                            registration_ms.append(
                                (time.perf_counter_ns() - inference_started) * 1e-6
                            )
                            world_poses[track_id] = world_T_camera @ np.asarray(camera_T_object)
                            last_visible_world_poses[track_id] = world_poses[track_id].copy()
                            last_visible_centroids[track_id] = np.asarray(
                                proposal.centroid_world_m, dtype=np.float64
                            )
                            initial_pixels[track_id] = proposal.pixels
                            modes[track_id] = "register"
                        initialized = True
                    else:
                        for track_id in TRACK_IDS:
                            inference_started = time.perf_counter_ns()
                            camera_T_object = estimators[track_id].track_one(
                                rgb=rgb,
                                depth=depth,
                                K=K,
                                iteration=args.tracking_iterations,
                            )
                            tracking_ms.append((time.perf_counter_ns() - inference_started) * 1e-6)
                            world_poses[track_id] = world_T_camera @ np.asarray(camera_T_object)
                            modes[track_id] = "track"
                        # Associate unlabeled components against the last
                        # accepted visible poses. FoundationPose output during a
                        # full visual blackout is not allowed to move the twin.
                        assignments, _anchor_distances = associate_tracks(
                            {
                                track_id: last_visible_centroids.get(
                                    track_id,
                                    last_visible_world_poses.get(track_id, pose)[
                                        :3, 3
                                    ],
                                )
                                for track_id, pose in world_poses.items()
                            },
                            proposals,
                        )
                        distances = {
                            track_id: float(
                                np.linalg.norm(
                                    world_poses[track_id][:3, 3]
                                    - np.asarray(
                                        proposals[index].centroid_world_m,
                                        dtype=np.float64,
                                    )
                                )
                            )
                            for track_id, index in assignments.items()
                        }
                        for track_id, distance in list(distances.items()):
                            recovered_from_occlusion = track_id in occluded_tracks
                            if (
                                not recovered_from_occlusion
                                and distance <= args.reinitialize_gate_m
                            ):
                                continue
                            proposal = proposals[assignments[track_id]]
                            inference_started = time.perf_counter_ns()
                            camera_T_object = estimators[track_id].register(
                                K=K,
                                rgb=rgb,
                                depth=depth,
                                ob_mask=proposal.mask,
                                iteration=args.registration_iterations,
                            )
                            registration_ms.append(
                                (time.perf_counter_ns() - inference_started) * 1e-6
                            )
                            world_poses[track_id] = world_T_camera @ np.asarray(camera_T_object)
                            modes[track_id] = (
                                "reinitialize_after_occlusion"
                                if recovered_from_occlusion
                                else "reinitialize"
                            )
                            reinitializations += 1
                            reinitializations_after_occlusion += int(
                                recovered_from_occlusion
                            )
                            occluded_tracks.discard(track_id)
                        missing_tracks = set(TRACK_IDS) - set(assignments)
                        for track_id in missing_tracks:
                            previous = last_visible_world_poses.get(track_id)
                            if previous is None:
                                raise RuntimeError(
                                    f"no accepted pose available for occluded track {track_id}"
                                )
                            world_poses[track_id] = previous.copy()
                            modes[track_id] = "hold_last_visible_while_occluded"
                            occluded_tracks.add(track_id)
                            occluded_hold_estimates += 1
                        for track_id in set(assignments):
                            last_visible_world_poses[track_id] = world_poses[
                                track_id
                            ].copy()
                            last_visible_centroids[track_id] = np.asarray(
                                proposals[assignments[track_id]].centroid_world_m,
                                dtype=np.float64,
                            )
                    if not distances and assignments:
                        for track_id, index in assignments.items():
                            distances[track_id] = float(
                                np.linalg.norm(
                                    world_poses[track_id][:3, 3]
                                    - np.asarray(proposals[index].centroid_world_m)
                                )
                            )
                    association_distances.extend(distances.values())
                    processed_frames += 1
                    for track_id in TRACK_IDS:
                        finished_ns = time.time_ns()
                        position, quaternion = pose_components(world_poses[track_id])
                        proposal_index = assignments.get(track_id)
                        proposal = (
                            proposals[proposal_index] if proposal_index is not None else None
                        )
                        visible_ratio = (
                            0.0
                            if proposal is None
                            else min(1.0, proposal.pixels / max(1, initial_pixels[track_id]))
                        )
                        covariance = np.zeros((6, 6), dtype=np.float64)
                        covariance[:3, :3] = np.eye(3) * 0.02**2
                        covariance[3:, 3:] = np.eye(3) * np.deg2rad(10.0) ** 2
                        state = ObjectTwinState(
                            seq=estimate_count,
                            stamp_ns=int(header["stamp_ns"]),
                            frame_id="world",
                            object_id=track_id,
                            semantic_class=args.semantic_class,
                            asset_id=args.asset_id,
                            position_m=tuple(position),
                            quaternion_xyzw=tuple(quaternion),
                            covariance_6x6=tuple(covariance.reshape(-1).astype(float)),
                            tracking_state=(
                                TrackingState.OCCLUDED
                                if proposal is None
                                else TrackingState.TRACKING
                            ),
                            quality=0.0,
                            visible_ratio=visible_ratio,
                            source="foundationpose_identical_rgbd_association",
                            parent_id="validation_table",
                        )
                        latency_ms = max(
                            0.0, (finished_ns - int(header["stamp_ns"])) * 1e-6
                        )
                        source_to_estimate_ms.append(latency_ms)
                        payload = {
                            "schema_version": IDENTICAL_ESTIMATE_SCHEMA_VERSION,
                            "message_type": "ESTIMATE",
                            "estimate_seq": estimate_count,
                            "source_frame_seq": int(header["seq"]),
                            "sensor_stamp_ns": int(header["stamp_ns"]),
                            "inference_batch_started_ns": frame_started_ns,
                            "inference_finished_ns": finished_ns,
                            "source_to_estimate_ms": latency_ms,
                            "mode": modes[track_id],
                            "state": state.to_dict(),
                            "association": {
                                "method": "hungarian_predicted_pose_to_unlabeled_depth_component",
                                "proposal_index": proposal_index,
                                "proposal_pixels": None if proposal is None else proposal.pixels,
                                "centroid_world_m": (
                                    None if proposal is None else proposal.centroid_world_m
                                ),
                                "distance_m": distances.get(track_id),
                            },
                            "object_identity_received_from_source": False,
                            "instance_mask_received_from_source": False,
                            "ground_truth_consumed": False,
                            "runtime": "NVlabs/FoundationPose research repository",
                            "runtime_commit": "a1b694b83e633c2cb6115b9063d940a687759392",
                        }
                        estimates_socket.send_json(payload)
                        estimate_stream.write(
                            json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
                        )
                        estimate_count += 1
                    association_stream.write(
                        json.dumps(
                            {
                                "source_frame_seq": int(header["seq"]),
                                "proposal_count": len(proposals),
                                "assignments": assignments,
                                "distances_m": distances,
                                "method": "depth_above_support_plane_then_hungarian",
                            },
                            separators=(",", ":"),
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    if processed_frames % 5 == 0:
                        estimate_stream.flush()
                        association_stream.flush()
                except Exception as exc:
                    failed_frames += 1
                    error = {
                        "source_frame_seq": int(header["seq"]),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "proposal_count": len(proposals),
                        "stamp_ns": time.time_ns(),
                    }
                    error_stream.write(json.dumps(error, sort_keys=True) + "\n")
                    error_stream.flush()
                    if not initialized:
                        initial_pixels.clear()
                if args.max_frames and processed_frames >= args.max_frames:
                    break
        finally:
            eos = {
                "schema_version": IDENTICAL_ESTIMATE_SCHEMA_VERSION,
                "message_type": "EOS",
                "estimates": estimate_count,
                "stamp_ns": time.time_ns(),
            }
            for _ in range(3):
                estimates_socket.send_json(eos)
                time.sleep(0.03)
            frames.close(linger=0)
            estimates_socket.close(linger=0)
            health.close(linger=0)
            context.term()

    report = {
        "schema_version": "dream/foundationpose-identical-service-report/v1",
        "runtime": "NVlabs/FoundationPose research repository",
        "runtime_commit": "a1b694b83e633c2cb6115b9063d940a687759392",
        "gpu": torch.cuda.get_device_name(0),
        "model_load_ms": model_load_ms,
        "processed_frames": processed_frames,
        "estimates": estimate_count,
        "failed_frames": failed_frames,
        "drained_stale_frames": drained_frames,
        "pre_tracking_frames_ignored": pre_tracking_frames,
        "tracking_start_source_seq": args.tracking_start_source_seq,
        "tracking_lifecycle_policy": (
            "initialize at operation boundary; mapping frames are not object-tracking inputs"
        ),
        "incomplete_proposal_frames": incomplete_proposal_frames,
        "reinitializations": reinitializations,
        "reinitializations_after_occlusion": reinitializations_after_occlusion,
        "occluded_hold_estimates": occluded_hold_estimates,
        "occlusion_policy": (
            "hold_last_accepted_visible_pose; force mask re-registration on recovery"
        ),
        "proposal_count": stats(proposal_counts),
        "proposal_ms": stats(proposal_ms),
        "association_distance_m": stats(association_distances),
        "registration_ms": stats(registration_ms),
        "tracking_ms_per_object": stats(tracking_ms),
        "source_to_estimate_ms": stats(source_to_estimate_ms),
        "observed_frame_header_keys": sorted(observed_header_keys),
        "forbidden_oracle_fields_seen": sorted(forbidden_seen),
        "object_identity_received_from_source": False,
        "instance_mask_received_from_source": False,
        "ground_truth_consumed": False,
        "asset_id": args.asset_id,
        "semantic_class": args.semantic_class,
        "identity_method": (
            "persistent observed-depth centroid anchors + Hungarian association + "
            "FoundationPose 6D tracking"
        ),
        "production_deployment_claim": False,
        "elapsed_wall_sec": time.monotonic() - started,
    }
    (args.output_dir / "service_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if initialized and estimate_count > 0 and not forbidden_seen else 2


if __name__ == "__main__":
    raise SystemExit(main())
