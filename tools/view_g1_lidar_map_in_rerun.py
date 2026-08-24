#!/usr/bin/env python3
"""Watch a DREAM LiDAR PGM and display it with pose in Rerun."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import cv2
import numpy as np


RUNNING = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map-dir", required=True)
    parser.add_argument("--interval-sec", type=float, default=0.5)
    parser.add_argument("--web-port", type=int, default=8790)
    parser.add_argument("--grpc-port", type=int, default=9877)
    parser.add_argument("--viewer", choices=("native", "browser"), default="browser")
    parser.add_argument("--platform-label", default="G1")
    parser.add_argument("--map-label", default="MID-360 occupancy")
    return parser.parse_args()


def available_port(preferred: int, used: set[int] | None = None) -> int:
    used = used or set()
    for port in range(preferred, preferred + 100):
        if port in used:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise RuntimeError(f"no free port near {preferred}")


def wait_for_port(port: int, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.1)
    return False


def main() -> None:
    global RUNNING
    args = parse_args()
    map_dir = Path(args.map_dir).expanduser().resolve()
    pgm_path = map_dir / "lidar_nav_map_latest.pgm"
    json_path = map_dir / "lidar_nav_map_latest.json"

    import rerun as rr
    import rerun.blueprint as rrb

    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(name=args.map_label, origin="/lidar/map"),
            rrb.TextDocumentView(name="LiDAR status", origin="/status"),
            column_shares=[3, 1],
        ),
        collapse_panels=False,
    )
    grpc_port = available_port(args.grpc_port)
    rr.init(f"DREAM_{args.platform_label}_LiDAR_live", spawn=False, default_blueprint=blueprint)
    python_bin_dir = str(Path(sys.executable).resolve().parent)
    os.environ["PATH"] = python_bin_dir + os.pathsep + os.environ.get("PATH", "")
    viewer_process: subprocess.Popen[bytes] | None = None
    if args.viewer == "native":
        print(f"[g1-lidar-view] opening native Rerun viewer on port {grpc_port}", flush=True)
        rr.spawn(
            port=grpc_port,
            connect=True,
            detach_process=True,
            default_blueprint=blueprint,
        )
    else:
        web_port = available_port(args.web_port, used={grpc_port})
        rerun_executable = shutil.which("rerun")
        if rerun_executable is None:
            raise RuntimeError("Rerun CLI was not found in the active Python environment")
        print(
            f"[g1-lidar-view] starting browser viewer: web={web_port} grpc={grpc_port}",
            flush=True,
        )
        viewer_process = subprocess.Popen(
            [
                rerun_executable,
                "--serve-web",
                f"--port={grpc_port}",
                f"--web-viewer-port={web_port}",
                "--renderer=webgl",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not wait_for_port(grpc_port) or not wait_for_port(web_port):
            viewer_process.terminate()
            raise RuntimeError("Rerun browser viewer did not open its ports within 10 seconds")
        server_uri = f"rerun+http://127.0.0.1:{grpc_port}/proxy"
        rr.connect_grpc(server_uri, default_blueprint=blueprint)
        encoded_server_uri = urllib.parse.quote(server_uri, safe="")
        viewer_url = f"http://127.0.0.1:{web_port}/?url={encoded_server_uri}"
        print(f"[g1-lidar-view] open {viewer_url}", flush=True)
        try:
            subprocess.Popen(
                ["xdg-open", viewer_url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            print(f"[g1-lidar-view] browser launch failed: {exc}", flush=True)
    rr.send_blueprint(blueprint)

    def stop(_signum: int, _frame: object) -> None:
        global RUNNING
        RUNNING = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    last_signature: tuple[int, int] | None = None
    sequence = 0
    try:
        while RUNNING:
            try:
                signature = (pgm_path.stat().st_mtime_ns, json_path.stat().st_mtime_ns)
                if signature == last_signature:
                    time.sleep(args.interval_sec)
                    continue
                gray = cv2.imread(str(pgm_path), cv2.IMREAD_GRAYSCALE)
                metadata = json.loads(json_path.read_text(encoding="utf-8"))
                if gray is None or gray.size == 0:
                    raise ValueError("PGM is empty")
                expected = (int(metadata["height"]), int(metadata["width"]))
                if gray.shape != expected:
                    raise ValueError(f"PGM shape {gray.shape} != JSON {expected}")

                sequence += 1
                rr.set_time("map_revision", sequence=sequence)
                rr.log("/lidar/map/image", rr.Image(np.repeat(gray[:, :, None], 3, axis=2)))
                pose = metadata.get("robot_xyt")
                pose_valid = bool(metadata.get("pose_valid")) and isinstance(pose, list) and len(pose) >= 3
                if pose_valid:
                    resolution = float(metadata["resolution_m"])
                    origin = metadata["origin"]
                    col = (float(pose[0]) - float(origin[0])) / resolution
                    row = gray.shape[0] - 1 - (float(pose[1]) - float(origin[1])) / resolution
                    yaw = float(pose[2])
                    arrow_length = 24.0
                    rr.log(
                        "/lidar/map/robot",
                        rr.Points2D(
                            [[col, row]],
                            colors=[[0, 210, 255]],
                            radii=7.0,
                            labels=[args.platform_label],
                        ),
                    )
                    rr.log(
                        "/lidar/map/heading",
                        rr.Arrows2D(
                            origins=[[col, row]],
                            vectors=[[arrow_length * np.cos(yaw), -arrow_length * np.sin(yaw)]],
                            colors=[[255, 70, 70]],
                        ),
                    )

                rr.log(
                    "/status",
                    rr.TextDocument(
                        f"# {args.platform_label} LiDAR live map\n"
                        f"- size: {metadata.get('width')} x {metadata.get('height')} cells\n"
                        f"- resolution: {metadata.get('resolution_m')} m/cell\n"
                        f"- frame: {metadata.get('frame_id')}\n"
                        f"- robot_xyt: {pose}\n"
                        f"- pose_valid: {metadata.get('pose_valid')}\n"
                        f"- pose_age_sec: {metadata.get('pose_age_sec')}\n"
                        f"- map_updated_at: {metadata.get('map_updated_at')}\n\n"
                        "Legend: white=free, black=occupied, gray=unknown.",
                        media_type=rr.MediaType.MARKDOWN,
                    ),
                )
                last_signature = signature
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                rr.log(
                    "/status",
                    rr.TextDocument(f"# Waiting for LiDAR map\n\n`{exc}`", media_type=rr.MediaType.MARKDOWN),
                )
            time.sleep(args.interval_sec)
    finally:
        if viewer_process is not None and viewer_process.poll() is None:
            viewer_process.terminate()


if __name__ == "__main__":
    main()
