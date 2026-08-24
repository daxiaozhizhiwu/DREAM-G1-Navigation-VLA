#!/usr/bin/env python3
"""Publish timestamp-matched G1 RGB-D camera TF from the compressed frame header."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import copy
from pathlib import Path
from typing import Any

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.g1_camera import (  # noqa: E402
    load_g1_camera_extrinsic,
    reference_T_camera_from_rgbd_header,
)
from dream.twin.frame_conventions import validate_rigid_transform  # noqa: E402
from dream.twin.g1_ground_consistency import (  # noqa: E402
    GroundConsistencyConfig,
    audit_rgbd_ground_consistency,
)
from dream.twin.live_source_gate import require_live_source  # noqa: E402
from dream.twin.live_map_session import LiveMapSessionContract  # noqa: E402
from dream.twin.map_reference_alignment import (  # noqa: E402
    MapReferenceAlignment,
    map_pose_from_reference,
)
from dream.twin.timestamped_map_pose import (  # noqa: E402
    TimestampedMapPoseBuffer,
    drain_ready_pose_callbacks,
    timestamped_map_pose_from_odometry,
)


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-subscribe-endpoint", required=True)
    parser.add_argument("--robot-camera-config", required=True, type=Path)
    parser.add_argument("--allow-unvalidated-camera-extrinsic", action="store_true")
    parser.add_argument("--map-reference-alignment", type=Path)
    parser.add_argument("--allow-diagnostic-map-reference-alignment", action="store_true")
    parser.add_argument("--source", choices=["g1_d435i_tcp_read_only", "recorded_rgbd_replay"], required=True)
    parser.add_argument(
        "--live-map-session-contract",
        type=Path,
        help=(
            "Production contract: match every RGB frame to navigation map_T_base "
            "and compose map_T_camera directly."
        ),
    )
    parser.add_argument("--require-live", action="store_true")
    parser.add_argument("--max-rgb-base-pose-delta-ms", type=float, default=100.0)
    parser.add_argument("--camera-pose-topic", default="/g1_nvblox/camera_pose")
    parser.add_argument("--ground-consistency-gate", action="store_true")
    parser.add_argument("--ground-gate-required-passes", type=int, default=5)
    parser.add_argument("--ground-gate-maximum-frames", type=int, default=20)
    parser.add_argument("--ground-gate-maximum-tilt-deg", type=float, default=3.0)
    parser.add_argument("--ground-gate-maximum-rms-m", type=float, default=0.03)
    parser.add_argument("--ground-gate-expected-z-m", type=float, default=0.0)
    parser.add_argument("--ground-gate-maximum-height-error-m", type=float, default=0.15)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.ground_gate_required_passes < 1:
        parser.error("--ground-gate-required-passes must be positive")
    if args.ground_gate_maximum_frames < args.ground_gate_required_passes:
        parser.error("ground gate maximum frames cannot be smaller than required passes")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.require_live:
        require_live_source(args.source, allowed={"g1_d435i_tcp_read_only"})
    extrinsic = load_g1_camera_extrinsic(
        args.robot_camera_config,
        allow_unvalidated=args.allow_unvalidated_camera_extrinsic,
    )
    alignment = None
    if args.map_reference_alignment is not None:
        alignment = MapReferenceAlignment.load(args.map_reference_alignment)
        if alignment.readiness != "surveyed" and not args.allow_diagnostic_map_reference_alignment:
            raise ValueError("diagnostic map-reference alignment rejected")
    live_session = (
        None
        if args.live_map_session_contract is None
        else LiveMapSessionContract.load(args.live_map_session_contract)
    )
    if live_session is not None:
        if alignment is not None:
            raise ValueError(
                "live-map session and legacy map-reference alignment are mutually exclusive"
            )
        if extrinsic.base_frame_id != live_session.base_frame_id:
            raise ValueError(
                f"camera extrinsic base frame {extrinsic.base_frame_id!r} does not "
                f"match live session base frame {live_session.base_frame_id!r}"
            )

    import rclpy
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from scipy.spatial.transform import Rotation
    from tf2_ros import TransformBroadcaster

    rclpy.init()
    node = Node("g1_rgbd_pose_tf_bridge")
    navigation_pose_buffer = TimestampedMapPoseBuffer(maximum_samples=256)
    if live_session is not None:
        def on_navigation_pose(message: Any) -> None:
            try:
                navigation_pose_buffer.add(
                    timestamped_map_pose_from_odometry(
                        message, received_ns=time.time_ns()
                    )
                )
            except (TypeError, ValueError):
                return

        node.create_subscription(
            Odometry,
            live_session.navigation_pose_topic,
            on_navigation_pose,
            QoSProfile(
                # DDS retains only the newest live pose.  The application
                # buffer below owns the timestamped history.  Using a reliable
                # depth-100 middleware queue caused a deterministic ~10 s
                # startup backlog and false RGB/pose rejections.
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            ),
        )
    pose_publisher = node.create_publisher(PoseStamped, args.camera_pose_topic, 10)
    broadcaster = TransformBroadcaster(node)
    context = zmq.Context()
    frames = context.socket(zmq.SUB)
    frames.setsockopt(zmq.SUBSCRIBE, b"")
    frames.setsockopt(zmq.RCVHWM, 4)
    frames.setsockopt(zmq.LINGER, 0)
    frames.connect(args.frame_subscribe_endpoint)
    poller = zmq.Poller()
    poller.register(frames, zmq.POLLIN)
    stopped = {"value": False}
    received = 0
    published = 0
    rejected = 0
    startup_rejected = 0
    runtime_rejected = 0
    pose_delta_ms: list[float] = []
    ground_gate_open = not args.ground_consistency_gate
    ground_gate_terminal_failure = False
    ground_gate_attempts = 0
    ground_gate_consecutive_passes = 0
    ground_gate_passed_frames = 0
    ground_gate_failed_frames = 0
    effective_base_T_camera = extrinsic.base_T_camera.copy()
    ground_refinement_samples: list[dict[str, Any]] = []
    ground_refinement_report: dict[str, Any] | None = None
    effective_camera_config_path = args.output_dir / "effective_camera_config.yaml"
    errors = (args.output_dir / "errors.jsonl").open("x", encoding="utf-8")
    poses = (args.output_dir / "poses.jsonl").open("x", encoding="utf-8")
    ground_audits = (args.output_dir / "ground_consistency.jsonl").open(
        "x", encoding="utf-8"
    )

    def request_stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    started = time.monotonic()
    try:
        while rclpy.ok() and not stopped["value"]:
            ready = dict(poller.poll(100))
            if live_session is not None:
                drain_ready_pose_callbacks(
                    rclpy.spin_once,
                    node,
                    navigation_pose_buffer,
                )
            if frames not in ready:
                continue
            parts = frames.recv_multipart()
            received += 1
            try:
                if len(parts) != 3:
                    raise ValueError("compressed RGB-D packet must have header/rgb/depth frames")
                header = json.loads(parts[0].decode("utf-8"))
                if header.get("magic") != "G1RGBD_COMPRESSED_V1":
                    raise ValueError("unexpected RGB-D packet magic")
                stamp = header.get("rgb_stamp") or {}
                stamp_sec = int(stamp.get("sec", 0))
                stamp_nanosec = int(stamp.get("nanosec", 0))
                rgb_stamp_ns = stamp_sec * 1_000_000_000 + stamp_nanosec
                if live_session is not None:
                    if (
                        live_session.timestamp_policy
                        == "nearest_host_receive_time_fail_closed"
                    ):
                        match_stamp_ns = int(header["host_tcp_received_ns"])
                        timestamp_domain = "received"
                    else:
                        match_stamp_ns = rgb_stamp_ns
                        timestamp_domain = "header"
                    navigation_pose, delta_ns = navigation_pose_buffer.nearest(
                        match_stamp_ns,
                        maximum_delta_ns=int(
                            live_session.maximum_rgb_pose_delta_ms * 1.0e6
                        ),
                        expected_map_frame_id=live_session.map_frame_id,
                        expected_base_frame_id=live_session.base_frame_id,
                        timestamp_domain=timestamp_domain,
                    )
                    output_T_camera = validate_rigid_transform(
                        navigation_pose.map_T_base @ effective_base_T_camera,
                        "map_T_camera",
                    )
                    output_frame = live_session.map_frame_id
                    input_frame = navigation_pose.base_frame_id
                    delta_sec = delta_ns * 1.0e-9
                    transform_rule = (
                        f"timestamp_matched_{timestamp_domain}_navigation_"
                        "map_T_base_x_base_T_camera"
                    )
                else:
                    reference_T_camera, delta_sec = reference_T_camera_from_rgbd_header(
                        header,
                        extrinsic,
                        max_pose_delta_sec=args.max_rgb_base_pose_delta_ms * 1.0e-3,
                    )
                    input_frame = str(header.get("base_pose_frame_id") or "")
                    if not input_frame:
                        raise ValueError("base_pose_frame_id is missing")
                    output_frame = input_frame
                    output_T_camera = reference_T_camera
                    transform_rule = "reference_T_base_x_base_T_camera"
                    if alignment is not None and input_frame != "map":
                        output_T_camera, map_rule = map_pose_from_reference(
                            input_frame, reference_T_camera, alignment
                        )
                        output_frame = "map"
                        transform_rule = f"{map_rule}_x_base_T_camera"
                if args.ground_consistency_gate and not ground_gate_open:
                    if output_frame != "map":
                        raise ValueError(
                            "ground consistency gate requires a z-up map-frame camera pose"
                        )
                    import cv2

                    depth_mm = cv2.imdecode(
                        np.frombuffer(parts[2], dtype=np.uint8),
                        cv2.IMREAD_UNCHANGED,
                    )
                    if depth_mm is None or depth_mm.ndim != 2:
                        raise ValueError("ground gate could not decode uint16 depth PNG")
                    info = header.get("camera_info") or {}
                    intrinsics = np.asarray(
                        info.get("k") or [0.0] * 9, dtype=np.float64
                    ).reshape((3, 3))
                    raw_audit = audit_rgbd_ground_consistency(
                        depth_mm,
                        intrinsics,
                        output_T_camera,
                        config=GroundConsistencyConfig(
                            maximum_world_tilt_deg=args.ground_gate_maximum_tilt_deg,
                            maximum_plane_rms_m=args.ground_gate_maximum_rms_m,
                            expected_ground_z_m=args.ground_gate_expected_z_m,
                            maximum_ground_height_error_m=(
                                args.ground_gate_maximum_height_error_m
                            ),
                        ),
                    )
                    ground_gate_attempts += 1
                    # The camera is mounted on the articulated upper body, so
                    # base_footprint_T_camera can change between power/stance
                    # sessions.  Use the visible floor only for the observable
                    # roll/pitch/z part of this session's extrinsic.  Plane
                    # quality, height and the final strict gate are unchanged.
                    quality_blockers = set(raw_audit.get("blockers") or []) - {
                        "world_ground_tilt_too_large"
                    }
                    if live_session is not None and not quality_blockers:
                        ground_refinement_samples.append(
                            {
                                "seq": int(header.get("seq", -1)),
                                "map_T_base": navigation_pose.map_T_base.copy(),
                                "normal_camera": np.asarray(
                                    raw_audit["normal_camera"], dtype=np.float64
                                ),
                                "depth": depth_mm.copy(),
                                "intrinsics": intrinsics.copy(),
                                "raw_audit": raw_audit,
                            }
                        )
                    if (
                        live_session is not None
                        and len(ground_refinement_samples)
                        >= args.ground_gate_required_passes
                    ):
                        rotation_vectors = []
                        nominal_rotation = extrinsic.base_T_camera[:3, :3]
                        for sample in ground_refinement_samples:
                            source = nominal_rotation @ sample["normal_camera"]
                            source /= np.linalg.norm(source)
                            target = sample["map_T_base"][:3, :3].T @ np.asarray(
                                [0.0, 0.0, 1.0], dtype=np.float64
                            )
                            target /= np.linalg.norm(target)
                            axis = np.cross(source, target)
                            sine = float(np.linalg.norm(axis))
                            cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
                            if sine <= 1.0e-12:
                                rotation_vectors.append(np.zeros(3, dtype=np.float64))
                            else:
                                rotation_vectors.append(
                                    axis / sine * np.arctan2(sine, cosine)
                                )
                        correction_rotvec = np.median(
                            np.asarray(rotation_vectors), axis=0
                        )
                        candidate = extrinsic.base_T_camera.copy()
                        candidate[:3, :3] = (
                            Rotation.from_rotvec(correction_rotvec).as_matrix()
                            @ candidate[:3, :3]
                        )
                        initial_audits = []
                        for sample in ground_refinement_samples:
                            initial_audits.append(
                                audit_rgbd_ground_consistency(
                                    sample["depth"],
                                    sample["intrinsics"],
                                    sample["map_T_base"] @ candidate,
                                    config=GroundConsistencyConfig(
                                        maximum_world_tilt_deg=args.ground_gate_maximum_tilt_deg,
                                        maximum_plane_rms_m=args.ground_gate_maximum_rms_m,
                                        expected_ground_z_m=args.ground_gate_expected_z_m,
                                        maximum_ground_height_error_m=args.ground_gate_maximum_height_error_m,
                                    ),
                                )
                            )
                        z_adjustments = [
                            -float(audit["ground_z_m"])
                            / max(abs(float(sample["map_T_base"][2, 2])), 1.0e-6)
                            for sample, audit in zip(
                                ground_refinement_samples, initial_audits, strict=True
                            )
                        ]
                        candidate[2, 3] += float(np.median(z_adjustments))
                        corrected_audits = []
                        for sample in ground_refinement_samples:
                            corrected = audit_rgbd_ground_consistency(
                                sample["depth"],
                                sample["intrinsics"],
                                sample["map_T_base"] @ candidate,
                                config=GroundConsistencyConfig(
                                    maximum_world_tilt_deg=args.ground_gate_maximum_tilt_deg,
                                    maximum_plane_rms_m=args.ground_gate_maximum_rms_m,
                                    expected_ground_z_m=args.ground_gate_expected_z_m,
                                    maximum_ground_height_error_m=args.ground_gate_maximum_height_error_m,
                                ),
                            )
                            corrected.update(
                                {
                                    "seq": sample["seq"],
                                    "attempt": ground_gate_attempts,
                                    "runtime_extrinsic_refinement": True,
                                    "raw_world_tilt_deg": sample["raw_audit"].get(
                                        "world_tilt_deg"
                                    ),
                                }
                            )
                            corrected_audits.append(corrected)
                        recent = corrected_audits[-args.ground_gate_required_passes :]
                        if all(item["status"] == "PASS" for item in recent):
                            effective_base_T_camera = candidate
                            ground_gate_passed_frames = len(recent)
                            ground_gate_failed_frames = 0
                            ground_gate_consecutive_passes = len(recent)
                            ground_gate_open = True
                            import yaml

                            payload = yaml.safe_load(
                                args.robot_camera_config.read_text(encoding="utf-8")
                            ) or {}
                            payload = copy.deepcopy(payload)
                            payload.setdefault("extrinsics", {}).setdefault(
                                "base_to_camera", {}
                            )["matrix"] = candidate.astype(float).tolist()
                            payload.setdefault("calibration", {})[
                                "runtime_ground_refinement"
                            ] = {
                                "source": "live_synchronized_rgbd_and_map_T_base",
                                "sample_count": len(ground_refinement_samples),
                                "rotation_correction_deg": np.degrees(
                                    correction_rotvec
                                ).astype(float).tolist(),
                                "translation_z_correction_m": float(
                                    np.median(z_adjustments)
                                ),
                                "formal_acceptance": False,
                            }
                            effective_camera_config_path.write_text(
                                yaml.safe_dump(payload, sort_keys=False),
                                encoding="utf-8",
                            )
                            ground_refinement_report = payload["calibration"][
                                "runtime_ground_refinement"
                            ]
                            for corrected in recent:
                                ground_audits.write(
                                    json.dumps(corrected, sort_keys=True) + "\n"
                                )
                            ground_audits.flush()
                            output_T_camera = validate_rigid_transform(
                                navigation_pose.map_T_base @ effective_base_T_camera,
                                "map_T_camera",
                            )
                        elif ground_gate_attempts >= args.ground_gate_maximum_frames:
                            ground_gate_failed_frames = len(recent)
                    if not ground_gate_open and ground_gate_attempts >= args.ground_gate_maximum_frames:
                        ground_gate_terminal_failure = True
                        stopped["value"] = True
                        raise RuntimeError(
                            "ground consistency gate failed closed; RGB-D TF was not "
                            "published to nvblox"
                        )
                    elif not ground_gate_open:
                        # Do not publish an unvalidated TF. The associated depth
                        # frame will expire from nvblox without being integrated.
                        continue
                child_frame = str(header.get("rgb_frame_id") or "g1_color_optical_frame")
                position = output_T_camera[:3, 3]
                quaternion = Rotation.from_matrix(output_T_camera[:3, :3]).as_quat()
                transform = TransformStamped()
                transform.header.stamp.sec = stamp_sec
                transform.header.stamp.nanosec = stamp_nanosec
                transform.header.frame_id = output_frame
                transform.child_frame_id = child_frame
                transform.transform.translation.x = float(position[0])
                transform.transform.translation.y = float(position[1])
                transform.transform.translation.z = float(position[2])
                transform.transform.rotation.x = float(quaternion[0])
                transform.transform.rotation.y = float(quaternion[1])
                transform.transform.rotation.z = float(quaternion[2])
                transform.transform.rotation.w = float(quaternion[3])
                broadcaster.sendTransform(transform)
                pose = PoseStamped()
                pose.header = transform.header
                pose.pose.position.x = float(position[0])
                pose.pose.position.y = float(position[1])
                pose.pose.position.z = float(position[2])
                pose.pose.orientation = transform.transform.rotation
                pose_publisher.publish(pose)
                pose_delta_ms.append(delta_sec * 1000.0)
                published += 1
                poses.write(
                    json.dumps(
                        {
                            "seq": int(header.get("seq", -1)),
                            "stamp_ns": stamp_sec * 1_000_000_000 + stamp_nanosec,
                            "frame_id": output_frame,
                            "child_frame_id": child_frame,
                            "position_m": position.astype(float).tolist(),
                            "quaternion_xyzw": quaternion.astype(float).tolist(),
                            "rgb_base_pose_delta_ms": pose_delta_ms[-1],
                            "timestamp_policy": (
                                live_session.timestamp_policy
                                if live_session is not None
                                else "legacy_rgb_header"
                            ),
                            "source": args.source,
                            "transform_rule": transform_rule,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                poses.flush()
            except Exception as exc:
                rejected += 1
                if published == 0:
                    startup_rejected += 1
                    rejection_phase = "startup_before_first_valid_transform"
                else:
                    runtime_rejected += 1
                    rejection_phase = "runtime_after_first_valid_transform"
                errors.write(
                    json.dumps(
                        {
                            "received_index": received,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "phase": rejection_phase,
                            "stamp_ns": time.time_ns(),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                errors.flush()
    finally:
        elapsed = time.monotonic() - started
        poses.close()
        errors.close()
        ground_audits.close()
        frames.close(linger=0)
        context.term()
        node.destroy_node()
        rclpy.shutdown()
    report = {
        "schema_version": "dream/g1-rgbd-pose-tf-report/v1",
        "status": (
            "PASS"
            if published > 0
            and runtime_rejected == 0
            and ground_gate_open
            and not ground_gate_terminal_failure
            else "FAIL"
        ),
        "source": args.source,
        "require_live": args.require_live,
        "received_packets": received,
        "published_transforms": published,
        "rejected_packets": rejected,
        "startup_rejected_packets": startup_rejected,
        "runtime_rejected_packets": runtime_rejected,
        "rejection_policy": (
            "startup frames before the first timestamp-matched transform are "
            "audited but do not fail an otherwise clean live stream"
        ),
        "navigation_pose_samples_received": navigation_pose_buffer.total_added,
        "navigation_pose_subscription_qos": (
            None
            if live_session is None
            else {
                "reliability": "best_effort",
                "history": "keep_last",
                "depth": 1,
                "application_history_samples": 256,
            }
        ),
        "rgb_base_pose_delta_ms": distribution(pose_delta_ms),
        "camera_pose_topic": args.camera_pose_topic,
        "camera_extrinsic": extrinsic.to_dict(),
        "effective_camera_config": (
            str(effective_camera_config_path)
            if effective_camera_config_path.exists()
            else None
        ),
        "runtime_ground_extrinsic_refinement": ground_refinement_report,
        "map_reference_alignment": None if alignment is None else alignment.to_dict(),
        "live_map_session": None if live_session is None else live_session.to_dict(),
        "pose_authority": (
            "timestamp_matched_navigation_map_T_base"
            if live_session is not None
            else "legacy_rgbd_header_reference_pose"
        ),
        "ground_consistency_gate": {
            "enabled": args.ground_consistency_gate,
            "opened": ground_gate_open,
            "terminal_failure": ground_gate_terminal_failure,
            "required_consecutive_passes": args.ground_gate_required_passes,
            "maximum_frames": args.ground_gate_maximum_frames,
            "attempted_frames": ground_gate_attempts,
            "passed_frames": ground_gate_passed_frames,
            "failed_frames": ground_gate_failed_frames,
            "tf_published_before_gate_open": False,
            "audit_log": str(args.output_dir / "ground_consistency.jsonl"),
        },
        "elapsed_wall_sec": elapsed,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
