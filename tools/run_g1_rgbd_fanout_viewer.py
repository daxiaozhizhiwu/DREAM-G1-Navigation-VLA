#!/usr/bin/env python3
"""Responsive raw RGB-D viewer for the live operation fanout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import time

import cv2
import numpy as np
import zmq


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subscribe-endpoint", default="tcp://127.0.0.1:56122")
    parser.add_argument("--window-title", default="G1 RGB-D Live - raw FoundationPose input")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument(
        "--vlm-overlay-path",
        type=Path,
        help="Optional VLM/SAM instance overlay; shown when atomically materialized.",
    )
    parser.add_argument(
        "--demo-status-file",
        type=Path,
        help="Optional JSON phase/message record rendered into the live demo window.",
    )
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.report}")
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.setsockopt(zmq.RCVHWM, 2)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(args.subscribe_endpoint)
    stopped = {"value": False}

    def stop(_signum: int, _frame: object) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    cv2.namedWindow(args.window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window_title, 640, 720)
    frames = 0
    decode_failures = 0
    last_seq = None
    periods: list[float] = []
    previous = None
    started = time.monotonic()
    vlm_overlay = None
    vlm_overlay_mtime_ns = -1
    demo_phase = "rgbd_live"
    demo_message = "Waiting for VLM fine inspection"
    last_auxiliary_reload = 0.0
    try:
        while not stopped["value"]:
            if args.duration_sec > 0.0 and time.monotonic() - started >= args.duration_sec:
                break
            try:
                parts = socket.recv_multipart(flags=zmq.NOBLOCK)
                while socket.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                    parts = socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                cv2.waitKey(1)
                time.sleep(0.005)
                continue
            try:
                header = json.loads(parts[0].decode("utf-8"))
                rgb = cv2.imdecode(np.frombuffer(parts[1], dtype=np.uint8), cv2.IMREAD_COLOR)
                depth = cv2.imdecode(
                    np.frombuffer(parts[2], dtype=np.uint8), cv2.IMREAD_UNCHANGED
                )
                if rgb is None or depth is None or depth.ndim != 2:
                    raise ValueError("RGB-D decode failed")
                valid = depth > 0
                normalized = np.zeros(depth.shape, dtype=np.uint8)
                normalized[valid] = np.clip(
                    (1.0 - np.clip((depth[valid].astype(np.float32) - 300.0) / 2200.0, 0.0, 1.0))
                    * 255.0,
                    0.0,
                    255.0,
                ).astype(np.uint8)
                depth_view = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
                depth_view[~valid] = 0
                now = time.monotonic()
                if previous is not None:
                    periods.append(now - previous)
                previous = now
                hz = 0.0 if not periods else 1.0 / max(float(np.median(periods[-30:])), 1.0e-6)
                cv2.putText(
                    rgb,
                    f"RAW G1 RGB  seq={header.get('seq')}  {hz:.1f} Hz",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    depth_view,
                    "RAW metric depth; dynamic filtering is nvblox-only",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                if time.monotonic() - last_auxiliary_reload >= 0.25:
                    last_auxiliary_reload = time.monotonic()
                    if args.vlm_overlay_path is not None:
                        try:
                            mtime_ns = args.vlm_overlay_path.stat().st_mtime_ns
                            if mtime_ns != vlm_overlay_mtime_ns:
                                loaded = cv2.imread(
                                    str(args.vlm_overlay_path), cv2.IMREAD_COLOR
                                )
                                if loaded is not None:
                                    vlm_overlay = loaded
                                    vlm_overlay_mtime_ns = mtime_ns
                        except FileNotFoundError:
                            pass
                    if args.demo_status_file is not None:
                        try:
                            status = json.loads(
                                args.demo_status_file.read_text(encoding="utf-8")
                            )
                            demo_phase = str(status.get("phase") or demo_phase)
                            demo_message = str(status.get("message") or demo_message)
                        except (FileNotFoundError, json.JSONDecodeError, OSError):
                            pass
                lower = depth_view
                if vlm_overlay is not None:
                    lower = cv2.resize(
                        vlm_overlay, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA
                    )
                    cv2.putText(
                        lower,
                        "VLM + GroundingDINO + SAM2: verified Coke instances",
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (40, 255, 40),
                        2,
                        cv2.LINE_AA,
                    )
                    inset_width = 200
                    inset_height = int(round(depth_view.shape[0] * inset_width / depth_view.shape[1]))
                    inset = cv2.resize(depth_view, (inset_width, inset_height))
                    lower[-inset_height:, -inset_width:] = inset
                    cv2.rectangle(
                        lower,
                        (lower.shape[1] - inset_width, lower.shape[0] - inset_height),
                        (lower.shape[1] - 1, lower.shape[0] - 1),
                        (255, 255, 255),
                        1,
                    )
                banner = np.full((62, rgb.shape[1], 3), (22, 22, 22), dtype=np.uint8)
                cv2.putText(
                    banner,
                    f"DEMO PHASE: {demo_phase}",
                    (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (80, 230, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    banner,
                    demo_message[:88],
                    (10, 49),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(args.window_title, np.vstack((banner, rgb, lower)))
                cv2.waitKey(1)
                frames += 1
                last_seq = header.get("seq")
            except Exception:
                decode_failures += 1
    finally:
        cv2.destroyAllWindows()
        socket.close(linger=0)
        context.term()
    elapsed = time.monotonic() - started
    report = {
        "schema_version": "dream/g1-rgbd-fanout-viewer-report/v1",
        "status": "PASS" if frames > 0 and decode_failures == 0 else "FAIL",
        "source": "raw_g1_operation_rgbd_fanout",
        "frames": frames,
        "decode_failures": decode_failures,
        "last_seq": last_seq,
        "display_hz": frames / max(elapsed, 1.0e-9),
        "elapsed_wall_sec": elapsed,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
