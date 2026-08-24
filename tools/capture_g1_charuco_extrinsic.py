#!/usr/bin/env python3
"""Interactively capture fixed-wall ChArUco observations for G1 hand-eye calibration.

This process is perception-only. It receives synchronized RGB-D and Faster-LIO
poses, validates the board and robot stability, and saves a sample when the
operator presses Space. It never publishes robot or navigation commands.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import socket as udp_socket
import time

import cv2
import numpy as np
import zmq


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def rotation_delta_deg(first: np.ndarray, second: np.ndarray) -> float:
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
    return float(math.degrees(math.acos(float(cosine))))


def yaw(matrix: np.ndarray) -> float:
    return float(math.atan2(matrix[1, 0], matrix[0, 0]))


def wrap_angle(value: float) -> float:
    return float(math.atan2(math.sin(value), math.cos(value)))


def pose_packet(packet: bytes) -> tuple[float, np.ndarray, str, str]:
    value = json.loads(packet.decode("utf-8"))
    stamp = value.get("stamp") or {}
    stamp_sec = float(stamp.get("sec", 0)) + float(stamp.get("nanosec", 0)) * 1e-9
    pose = value.get("pose") or {}
    position = pose.get("position") or {}
    orientation = pose.get("orientation") or {}
    x = float(orientation.get("x", 0.0))
    y = float(orientation.get("y", 0.0))
    z = float(orientation.get("z", 0.0))
    w = float(orientation.get("w", 1.0))
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1.0e-9:
        raise ValueError("zero odometry quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    rotation = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = [
        float(position.get("x", 0.0)),
        float(position.get("y", 0.0)),
        float(position.get("z", 0.0)),
    ]
    return (
        stamp_sec,
        matrix,
        str(value.get("frame_id") or ""),
        str(value.get("child_frame_id") or ""),
    )


def detect(
    image: np.ndarray,
    board: cv2.aruco.CharucoBoard,
    dictionary: cv2.aruco.Dictionary,
) -> tuple[list[np.ndarray], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    marker_corners, marker_ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(
        image
    )
    # OpenCV 4.11's Python binding does not accept ``None`` placeholders for
    # the optional output arrays, so let CharucoDetector perform its own
    # marker pass while retaining ArucoDetector's corners for the overlay.
    charuco_corners, charuco_ids, _, _ = cv2.aruco.CharucoDetector(
        board
    ).detectBoard(image)
    return marker_corners, marker_ids, charuco_corners, charuco_ids


def estimate_board_pose(
    board: cv2.aruco.CharucoBoard,
    corners: np.ndarray,
    ids: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> tuple[np.ndarray, float]:
    object_points = np.asarray(board.getChessboardCorners(), dtype=np.float64)[
        ids.reshape(-1)
    ]
    image_points = np.asarray(corners, dtype=np.float64).reshape((-1, 2))
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise ValueError("solvePnP failed")
    rotation, _ = cv2.Rodrigues(rvec)
    camera_t_board = np.eye(4, dtype=np.float64)
    camera_t_board[:3, :3] = rotation
    camera_t_board[:3, 3] = tvec.reshape(3)
    projected, _ = cv2.projectPoints(
        object_points, rvec, tvec, camera_matrix, distortion
    )
    residual = projected.reshape((-1, 2)) - image_points
    rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return camera_t_board, rms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subscribe-endpoint", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pose-udp-bind", default="0.0.0.0")
    parser.add_argument("--pose-udp-port", required=True, type=int)
    parser.add_argument("--required-samples", type=int, default=8)
    parser.add_argument("--window-title", default="G1 ChArUco Extrinsic Capture")
    parser.add_argument("--square-length-m", type=float, default=0.030)
    parser.add_argument("--marker-length-m", type=float, default=0.022)
    parser.add_argument("--stable-window-sec", type=float, default=0.8)
    parser.add_argument("--stable-translation-m", type=float, default=0.015)
    parser.add_argument("--stable-rotation-deg", type=float, default=1.5)
    parser.add_argument("--minimum-pose-translation-m", type=float, default=0.10)
    parser.add_argument("--minimum-pose-yaw-deg", type=float, default=8.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.required_samples < 6:
        raise ValueError("at least 6 samples are required")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    samples_dir = args.output_dir / "samples"
    samples_dir.mkdir()

    # Calib.io 4x6 board in the current photograph: six squares horizontally,
    # four vertically, marker IDs 0..11, and the pre-OpenCV-4.6 layout.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(
        (6, 4), args.square_length_m, args.marker_length_m, dictionary
    )
    board.setLegacyPattern(True)

    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.setsockopt(zmq.RCVHWM, 2)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(args.subscribe_endpoint)
    pose_socket = udp_socket.socket(udp_socket.AF_INET, udp_socket.SOCK_DGRAM)
    pose_socket.setsockopt(udp_socket.SOL_SOCKET, udp_socket.SO_REUSEADDR, 1)
    pose_socket.bind((args.pose_udp_bind, args.pose_udp_port))
    pose_socket.setblocking(False)

    cv2.namedWindow(args.window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window_title, 960, 540)
    pose_history: deque[tuple[float, np.ndarray]] = deque()
    pose_packets: deque[tuple[float, np.ndarray, str, str]] = deque(maxlen=400)
    accepted: list[dict[str, object]] = []
    latest: dict[str, object] | None = None
    started = time.time()
    aborted = False

    try:
        while len(accepted) < args.required_samples:
            while True:
                try:
                    raw_pose, _ = pose_socket.recvfrom(65535)
                except BlockingIOError:
                    break
                try:
                    pose_packets.append(pose_packet(raw_pose))
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue
            try:
                parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                while socket.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                    parts = socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    aborted = True
                    break
                time.sleep(0.005)
                continue
            if len(parts) < 3:
                continue
            header = json.loads(parts[0].decode("utf-8"))
            image = cv2.imdecode(np.frombuffer(parts[1], np.uint8), cv2.IMREAD_COLOR)
            depth = cv2.imdecode(np.frombuffer(parts[2], np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or depth is None:
                continue

            marker_corners, marker_ids, charuco_corners, charuco_ids = detect(
                image, board, dictionary
            )
            marker_count = 0 if marker_ids is None else len(marker_ids)
            corner_count = 0 if charuco_ids is None else len(charuco_ids)
            rgb_stamp = header.get("rgb_stamp") or {}
            rgb_stamp_sec = float(rgb_stamp.get("sec", 0)) + float(
                rgb_stamp.get("nanosec", 0)
            ) * 1e-9
            nearest_pose = None
            if pose_packets:
                nearest_pose = min(
                    pose_packets, key=lambda value: abs(value[0] - rgb_stamp_sec)
                )
            odom_delta = (
                None if nearest_pose is None else abs(nearest_pose[0] - rgb_stamp_sec)
            )
            base_pose = (
                np.asarray([], dtype=np.float64)
                if nearest_pose is None
                else nearest_pose[1]
            )
            pose_frame_id = "" if nearest_pose is None else nearest_pose[2]
            pose_child_frame_id = "" if nearest_pose is None else nearest_pose[3]
            pose_valid = bool(
                base_pose.shape == (4, 4)
                and np.all(np.isfinite(base_pose))
                and pose_frame_id == "map"
                and odom_delta is not None
                and float(odom_delta) <= 0.25
            )
            now = time.monotonic()
            if pose_valid:
                pose_history.append((now, base_pose.copy()))
            while pose_history and now - pose_history[0][0] > args.stable_window_sec:
                pose_history.popleft()
            stable = False
            if pose_valid and len(pose_history) >= 5:
                reference = pose_history[0][1]
                translation_span = max(
                    float(np.linalg.norm(value[:3, 3] - reference[:3, 3]))
                    for _, value in pose_history
                )
                rotation_span = max(
                    rotation_delta_deg(reference, value) for _, value in pose_history
                )
                stable = bool(
                    translation_span <= args.stable_translation_m
                    and rotation_span <= args.stable_rotation_deg
                )

            camera_info = header.get("camera_info") or {}
            camera_matrix = np.asarray(camera_info.get("k") or [], dtype=np.float64)
            if camera_matrix.size == 9:
                camera_matrix = camera_matrix.reshape((3, 3))
            distortion = np.asarray(camera_info.get("d") or [0.0] * 5, dtype=np.float64)
            pnp_ok = False
            camera_t_board = None
            reprojection_rms_px = None
            if corner_count >= 6 and camera_matrix.shape == (3, 3):
                try:
                    camera_t_board, reprojection_rms_px = estimate_board_pose(
                        board,
                        charuco_corners,
                        charuco_ids,
                        camera_matrix,
                        distortion,
                    )
                    pnp_ok = bool(reprojection_rms_px <= 1.0)
                except (cv2.error, ValueError):
                    pass

            # ChArUco is designed to remain usable with partial visibility.
            # Ten uniquely identified saddle points give a conservative PnP
            # while avoiding an impractical all-15-corners gate at oblique poses.
            sufficient_detection = marker_count >= 8 and corner_count >= 10
            ready = bool(sufficient_detection and pose_valid and stable and pnp_ok)
            diversity_ok = True
            nearest_translation = None
            nearest_yaw_deg = None
            if accepted and pose_valid:
                separations = []
                for sample in accepted:
                    previous = np.asarray(sample["base_pose_matrix"], dtype=np.float64)
                    translation = float(
                        np.linalg.norm(base_pose[:2, 3] - previous[:2, 3])
                    )
                    yaw_delta = abs(
                        math.degrees(wrap_angle(yaw(base_pose) - yaw(previous)))
                    )
                    separations.append((translation, yaw_delta))
                nearest_translation, nearest_yaw_deg = min(
                    separations, key=lambda value: value[0] + value[1] / 90.0
                )
                diversity_ok = bool(
                    nearest_translation >= args.minimum_pose_translation_m
                    or nearest_yaw_deg >= args.minimum_pose_yaw_deg
                )

            overlay = image.copy()
            if marker_ids is not None:
                cv2.aruco.drawDetectedMarkers(overlay, marker_corners, marker_ids)
            if charuco_ids is not None:
                cv2.aruco.drawDetectedCornersCharuco(
                    overlay, charuco_corners, charuco_ids, (255, 0, 255)
                )
            color = (0, 220, 0) if ready and diversity_ok else (0, 0, 255)
            lines = [
                f"READ-ONLY  samples {len(accepted)}/{args.required_samples}",
                f"markers {marker_count}/12  corners {corner_count}/15  map pose {'OK' if pose_valid else 'NO'}",
                f"robot {'STABLE' if stable else 'MOVING'}  reproj {reprojection_rms_px if reprojection_rms_px is not None else -1:.3f}px",
                "SPACE: capture when READY   Q/ESC: abort",
            ]
            if ready and not diversity_ok:
                lines.append("Move >=10 cm or rotate >=8 deg before next capture")
            elif ready:
                lines.append("READY - press SPACE")
            for index, line in enumerate(lines):
                cv2.putText(
                    overlay,
                    line,
                    (12, 28 + 28 * index),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    color if index in (0, 4) else (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imshow(args.window_title, overlay)
            latest = {
                "header": header,
                "image": image,
                "depth": depth,
                "base_pose": base_pose,
                "camera_matrix": camera_matrix,
                "distortion": distortion,
                "camera_t_board": camera_t_board,
                "reprojection_rms_px": reprojection_rms_px,
                "marker_count": marker_count,
                "corner_count": corner_count,
                "charuco_ids": None if charuco_ids is None else charuco_ids.copy(),
                "charuco_corners": None
                if charuco_corners is None
                else charuco_corners.copy(),
                "ready": ready,
                "diversity_ok": diversity_ok,
            }
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                aborted = True
                break
            if key != ord(" "):
                continue
            if not ready:
                print("[charuco] Capture rejected: wait for green READY.", flush=True)
                continue
            if not diversity_ok:
                print("[charuco] Capture rejected: pose is too similar to a saved pose.", flush=True)
                continue

            index = len(accepted) + 1
            sample_dir = samples_dir / f"sample_{index:02d}"
            sample_dir.mkdir()
            cv2.imwrite(str(sample_dir / "rgb.png"), image)
            cv2.imwrite(str(sample_dir / "depth.png"), depth)
            np.save(sample_dir / "intrinsics.npy", camera_matrix)
            np.save(sample_dir / "base_pose_matrix.npy", base_pose)
            np.save(sample_dir / "camera_T_board.npy", camera_t_board)
            np.save(sample_dir / "charuco_ids.npy", charuco_ids)
            np.save(sample_dir / "charuco_corners.npy", charuco_corners)
            sample = {
                "sample_index": index,
                "source_seq": header.get("seq"),
                "rgb_stamp": header.get("rgb_stamp"),
                "base_pose_stamp_sec": None if nearest_pose is None else nearest_pose[0],
                "base_pose_frame_id": pose_frame_id,
                "source_base_pose_child_frame_id": pose_child_frame_id,
                "normalized_base_frame_id": "base_footprint",
                "rgb_odom_delta_sec": odom_delta,
                "pose_transport": "domain50_localization_odom_udp_wall_timestamp",
                "base_pose_matrix": base_pose.tolist(),
                "camera_T_board": camera_t_board.tolist(),
                "marker_count": marker_count,
                "charuco_corner_count": corner_count,
                "reprojection_rms_px": reprojection_rms_px,
                "nearest_previous_translation_m": nearest_translation,
                "nearest_previous_yaw_deg": nearest_yaw_deg,
            }
            atomic_json(sample_dir / "sample.json", sample)
            accepted.append(sample)
            print(
                f"[charuco] Captured {index}/{args.required_samples}: "
                f"reprojection={reprojection_rms_px:.3f}px",
                flush=True,
            )
            pose_history.clear()
    finally:
        cv2.destroyAllWindows()
        pose_socket.close()
        socket.close(linger=0)
        context.term()

    translations = [
        np.asarray(value["base_pose_matrix"], dtype=np.float64)[:3, 3]
        for value in accepted
    ]
    yaws = [yaw(np.asarray(value["base_pose_matrix"], dtype=np.float64)) for value in accepted]
    translation_span = (
        0.0
        if not translations
        else max(
            float(np.linalg.norm(first[:2] - second[:2]))
            for first in translations
            for second in translations
        )
    )
    yaw_span = (
        0.0
        if not yaws
        else max(
            abs(math.degrees(wrap_angle(first - second)))
            for first in yaws
            for second in yaws
        )
    )
    complete = len(accepted) >= args.required_samples and not aborted
    report = {
        "schema_version": "dream/g1-charuco-extrinsic-capture/v1",
        "status": "CAPTURE_COMPLETE" if complete else "CAPTURE_ABORTED",
        "perception_only_no_motion_commands": True,
        "board": {
            "squares_x": 6,
            "squares_y": 4,
            "square_length_m": args.square_length_m,
            "marker_length_m": args.marker_length_m,
            "dictionary": "DICT_4X4_50_ids_0_to_11",
            "legacy_pattern": True,
        },
        "captured_samples": len(accepted),
        "required_samples": args.required_samples,
        "translation_span_xy_m": translation_span,
        "yaw_span_deg": yaw_span,
        "started_wall_time": started,
        "finished_wall_time": time.time(),
        "samples": accepted,
    }
    atomic_json(args.output_dir / "capture_report.json", report)
    print(f"[charuco] Report: {args.output_dir / 'capture_report.json'}", flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
