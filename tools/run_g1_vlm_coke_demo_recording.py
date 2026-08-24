#!/usr/bin/env python3
"""Record a real-G1 VLM -> two Coke meshes -> 60 s 6D twin demo."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

import zmq


ROOT = Path(__file__).resolve().parents[1]
DREAM_PYTHON = Path("/home/dream/miniforge3/envs/dream/bin/python")
DETECTOR_PYTHON = Path("/home/dream/miniforge3/envs/dream_det/bin/python")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def update_status(path: Path, phase: str, message: str, **extra: Any) -> None:
    atomic_json(
        path,
        {
            "schema_version": "dream/g1-vlm-coke-demo-status/v1",
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "phase": phase,
            "message": message,
            **extra,
        },
    )
    print(f"[vlm-coke-demo] {phase}: {message}", flush=True)


def tail(path: Path, lines: int = 80) -> str:
    if not path.is_file():
        return ""
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    )


def wait_for_path(
    path: Path,
    process: subprocess.Popen[Any],
    timeout_sec: float,
    *,
    minimum_size: int = 1,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"twin exited early with status {process.returncode}")
        if path.is_file() and path.stat().st_size >= minimum_size:
            return
        time.sleep(0.2)
    raise TimeoutError(f"timed out waiting for {path}")


def snapshot_latest_rgbd(latest_path: Path, destination: Path) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=False)
    for _attempt in range(20):
        latest_before = json.loads(latest_path.read_text(encoding="utf-8"))
        frame_dir = Path(str(latest_before["frame_dir"]))
        if not frame_dir.is_dir():
            time.sleep(0.05)
            continue
        copied: dict[str, str] = {}
        try:
            for source_name, destination_name in (
                ("rgb.png", "rgb.png"),
                ("depth.png", "depth.png"),
                ("intrinsics.npy", "intrinsics.npy"),
                ("meta.json", "relay_header.json"),
            ):
                source = frame_dir / source_name
                target = destination / destination_name
                shutil.copy2(source, target)
                copied[destination_name] = str(target)
        except FileNotFoundError:
            time.sleep(0.05)
            continue
        latest_after = json.loads(latest_path.read_text(encoding="utf-8"))
        if latest_after.get("frame_dir") == latest_before.get("frame_dir"):
            record = {
                "schema_version": "dream/g1-vlm-demo-rgbd-snapshot/v1",
                "source_frame_dir": str(frame_dir),
                "source_seq": latest_before.get("seq"),
                "files": copied,
                "captured_at": datetime.now().isoformat(timespec="milliseconds"),
            }
            atomic_json(destination / "snapshot.json", record)
            return record
    raise RuntimeError("could not capture one immutable receiver RGB-D frame")


def run_checked(command: list[str], log_path: Path, environment: dict[str, str]) -> None:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_path.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with status {completed.returncode}: {command[1]}\n"
            + "\n".join(completed.stdout.splitlines()[-80:])
        )


def request_health(endpoint: str) -> dict[str, Any]:
    context = zmq.Context.instance()
    socket_ = context.socket(zmq.REQ)
    socket_.setsockopt(zmq.LINGER, 0)
    socket_.setsockopt(zmq.RCVTIMEO, 1500)
    socket_.setsockopt(zmq.SNDTIMEO, 1500)
    socket_.connect(endpoint)
    try:
        socket_.send(b"health")
        value = socket_.recv_json()
        return value if isinstance(value, dict) else {}
    finally:
        socket_.close(linger=0)


def wait_for_mesh_sync(
    process: subprocess.Popen[Any],
    endpoint: str,
    object_ids: list[str],
    object_states_path: Path,
    timeout_sec: float,
    *,
    minimum_object_z_m: float | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_health: dict[str, Any] = {}
    stable_polls = 0
    previous_latest_source_seq: dict[str, int] = {}
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("twin exited while waiting for Coke mesh synchronization")
        try:
            last_health = request_health(endpoint)
        except zmq.ZMQError:
            time.sleep(0.25)
            continue
        registered = set(last_health.get("bootstrap_registered_object_ids") or [])
        counts = last_health.get("map_state_estimates_by_object") or {}
        health_ready = all(
            object_id in registered and int(counts.get(object_id) or 0) >= 10
            for object_id in object_ids
        )
        if last_health.get("rgbd_visual_odometry_enabled") is True:
            health_ready = health_ready and int(
                last_health.get("rgbd_visual_odometry_accepted") or 0
            ) >= 10
        applied = Counter()
        recent_positions: dict[str, list[list[float]]] = {
            object_id: [] for object_id in object_ids
        }
        recent_tracking_states: dict[str, list[str]] = {
            object_id: [] for object_id in object_ids
        }
        recent_source_seqs: dict[str, list[int]] = {
            object_id: [] for object_id in object_ids
        }
        if object_states_path.is_file():
            for line in object_states_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("status") == "APPLIED":
                    object_id = str(row.get("object_id"))
                    applied[object_id] += 1
                    position = row.get("position_m")
                    if object_id in recent_positions and isinstance(position, list):
                        recent_positions[object_id].append(
                            [float(value) for value in position]
                        )
                        del recent_positions[object_id][:-6]
                        recent_tracking_states[object_id].append(
                            str(row.get("tracking_state") or "")
                        )
                        del recent_tracking_states[object_id][:-6]
                        try:
                            recent_source_seqs[object_id].append(
                                int(row.get("source_frame_seq"))
                            )
                            del recent_source_seqs[object_id][:-6]
                        except (TypeError, ValueError):
                            pass
        position_stable = all(
            len(recent_positions[object_id]) >= 5
            and max(
                math.dist(before, after)
                for before, after in zip(
                    recent_positions[object_id],
                    recent_positions[object_id][1:],
                )
            )
            <= 0.04
            for object_id in object_ids
        )
        latest_separation = (
            math.dist(
                recent_positions[object_ids[0]][-1],
                recent_positions[object_ids[1]][-1],
            )
            if len(object_ids) == 2
            and all(recent_positions[object_id] for object_id in object_ids)
            else 0.0
        )
        current_tracks = all(
            len(recent_tracking_states[object_id]) >= 5
            and all(
                value == "TRACKING"
                for value in recent_tracking_states[object_id][-5:]
            )
            for object_id in object_ids
        )
        above_minimum_z = (
            True
            if minimum_object_z_m is None
            else all(
                recent_positions[object_id]
                and recent_positions[object_id][-1][2] >= minimum_object_z_m
                for object_id in object_ids
            )
        )
        latest_source_seq = {
            object_id: (
                recent_source_seqs[object_id][-1]
                if recent_source_seqs[object_id]
                else -1
            )
            for object_id in object_ids
        }
        stream_progressed = all(
            latest_source_seq[object_id]
            > previous_latest_source_seq.get(object_id, -1)
            for object_id in object_ids
        )
        previous_latest_source_seq = latest_source_seq
        stable_now = (
            health_ready
            and all(applied[object_id] >= 5 for object_id in object_ids)
            and position_stable
            and latest_separation >= 0.065
            and current_tracks
            and above_minimum_z
            and stream_progressed
        )
        stable_polls = stable_polls + 1 if stable_now else 0
        if stable_polls >= 3:
            return {
                "health": last_health,
                "omnigibson_applied_by_object": dict(applied),
                "pre_recording_stability": {
                    "consecutive_polls": stable_polls,
                    "latest_object_separation_m": latest_separation,
                    "minimum_object_z_m": minimum_object_z_m,
                    "latest_object_z_m": {
                        object_id: recent_positions[object_id][-1][2]
                        for object_id in object_ids
                    },
                    "latest_source_seq": latest_source_seq,
                    "current_tracking_verified": current_tracks,
                    "maximum_recent_step_m": {
                        object_id: max(
                            math.dist(before, after)
                            for before, after in zip(
                                recent_positions[object_id],
                                recent_positions[object_id][1:],
                            )
                        )
                        for object_id in object_ids
                    },
                },
            }
        time.sleep(0.4)
    raise TimeoutError(
        "Coke meshes did not reach synchronized state: "
        + json.dumps(last_health, ensure_ascii=False)[-2000:]
    )


def ffmpeg_command(output: Path, duration_sec: float, framerate: int) -> list[str]:
    display = os.environ.get("DISPLAY", "")
    if not display:
        raise RuntimeError("DISPLAY is empty; desktop recording is unavailable")
    size = subprocess.check_output(
        ["xdpyinfo"], text=True, stderr=subprocess.DEVNULL
    )
    dimensions = next(
        line.split()[1]
        for line in size.splitlines()
        if "dimensions:" in line
    )
    encoders = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-encoders"],
        text=True,
        stderr=subprocess.STDOUT,
    )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-nostdin",
        "-f",
        "x11grab",
        "-draw_mouse",
        "0",
        "-framerate",
        str(framerate),
        "-video_size",
        dimensions,
        "-i",
        f"{display}+0,0",
        "-t",
        f"{duration_sec:.3f}",
    ]
    if "h264_nvenc" in encoders:
        command += [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-tune",
            "ll",
            "-rc",
            "vbr",
            "-cq",
            "24",
            "-b:v",
            "0",
        ]
    else:
        command += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "22"]
    command += [
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(output),
    ]
    return command


def stop_process_group(process: subprocess.Popen[Any]) -> int:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            return process.wait(timeout=45.0)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                return process.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
    return process.wait(timeout=10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sync-duration-sec", type=float, default=60.0)
    parser.add_argument("--record-framerate", type=int, default=20)
    parser.add_argument("--startup-timeout-sec", type=float, default=240.0)
    parser.add_argument("--vlm-timeout-sec", type=float, default=240.0)
    parser.add_argument("--mesh-timeout-sec", type=float, default=120.0)
    args = parser.parse_args()
    if args.sync_duration_sec < 60.0:
        parser.error("--sync-duration-sec must be at least 60")
    if not 1 <= args.record_framerate <= 30:
        parser.error("--record-framerate must be within [1, 30]")
    if not os.environ.get("DASHSCOPE_API_KEY", "").strip():
        parser.error("DASHSCOPE_API_KEY is required but is never written to disk")
    return args


def main() -> int:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else ROOT / "debug" / f"g1_vlm_coke_demo_{stamp}"
    )
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    status_path = output / "demo_status.json"
    active_output = output / "active_object"
    dynamic_root = output / "vlm_updates"
    dynamic_root.mkdir()
    capture_dir = dynamic_root / "vlm_capture"
    overlay_path = capture_dir / "bootstrap_overlay.png"
    support_surface_path = output / "demo_round_table_support_surface.json"
    atomic_json(
        support_surface_path,
        {
            "schema_version": "dream/support-surface/v1",
            "frame_id": "map",
            "readiness": "diagnostic",
            "geometry_source": "procedural_demo_round_table_shared_with_omnigibson",
            "real_world_calibration_claim": False,
            "center_xy_m": [-0.735, -0.02],
            "footprint_shape": "circle",
            "radius_m": 0.45,
            "surface_z_m": 0.79,
            "maximum_height_above_support_m": 0.35,
            "usage": "upright_static_two_coke_recording_only",
        },
    )
    health_endpoint = "tcp://127.0.0.1:26128"
    active_log_path = output / "active_object_launcher.log"
    environment = os.environ.copy()
    environment.update(
        {
            "DREAM_HOST_IP": environment.get("DREAM_HOST_IP", "192.168.0.185"),
            "G1_IP": environment.get("G1_IP", "192.168.0.240"),
            "G1_SSH": environment.get("G1_SSH", "g1-dream"),
            "ROBOT_CAMERA_CONFIG": str(
                ROOT
                / "configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml"
            ),
            "FOUNDATIONPOSE_DYNAMIC_TARGET_DIR": str(dynamic_root),
            "FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS": "2",
            "FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME": "2",
            "OUT": str(active_output),
            "OPERATION_TIMEOUT_SEC": str(
                int(args.startup_timeout_sec + args.vlm_timeout_sec + args.mesh_timeout_sec + args.sync_duration_sec + 120)
            ),
            "DURATION_SEC": str(
                int(args.startup_timeout_sec + args.vlm_timeout_sec + args.mesh_timeout_sec + args.sync_duration_sec + 120)
            ),
            "RGBD_RELAY_PORT": "26120",
            "RGBD_CONTROL_PORT": "26121",
            "RGBD_FANOUT_ENDPOINT": "tcp://127.0.0.1:26122",
            "FOUNDATIONPOSE_STATE_ENDPOINT": "tcp://127.0.0.1:26123",
            "FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT": "tcp://127.0.0.1:26124",
            "FOUNDATIONPOSE_HEALTH_ENDPOINT": health_endpoint,
            "G1_FK_PORT": "26031",
            "ENABLE_ATTACHMENT_TRACKER": "0",
            "ENABLE_DYNAMIC_DEPTH_FILTER": "0",
            "ENABLE_RGBD_VIEWER": "1",
            "VLM_VISUALIZATION_PATH": str(overlay_path),
            "DEMO_STATUS_FILE": str(status_path),
            "ENABLE_FOUNDATIONPOSE_DEPTH_RECOVERY": "0",
            "DEPTH_RECOVERY_SUPPORT_SURFACE": str(support_surface_path),
            "ALLOW_DIAGNOSTIC_SUPPORT_SURFACE": "1",
            "SNAP_BOTTOM_ORIGIN_TO_SUPPORT": "1",
            "ENABLE_RED_COKE_MASK_RECOVERY": "1",
            "FOUNDATIONPOSE_STATIC_BASE_LOCAL_MAP": "1",
            "FOUNDATIONPOSE_MAXIMUM_CAMERA_DEPTH_RESIDUAL_M": "0.08",
            # A Coke can is axial: FoundationPose cannot reliably observe its
            # local-Z texture spin under blur / hand occlusion.  Canonicalize
            # only that spin; arbitrary tilt and translation remain measured.
            "FOUNDATIONPOSE_STATE_SYMMETRY_EQUIVALENCE": "axial_z",
            # The presentation recording must never teleport after an
            # occlusion. Continuous hand motion is accepted; a discontinuous
            # reacquisition holds the last trusted pose.
            "FOUNDATIONPOSE_STATE_DISABLE_DISCONTINUOUS_REACQUISITION": "0",
            "FOUNDATIONPOSE_STATE_MINIMUM_DISTINCT_OBJECT_SEPARATION_M": "0.055",
            "FOUNDATIONPOSE_STATE_MAXIMUM_LINEAR_SPEED_MPS": "1.2",
            "FOUNDATIONPOSE_STATE_MAXIMUM_ANGULAR_SPEED_DEG_S": "300",
            "FOUNDATIONPOSE_STATE_TRANSLATION_SLACK_M": "0.04",
            "FOUNDATIONPOSE_STATE_ANGULAR_SLACK_DEG": "15",
            "FOUNDATIONPOSE_STATE_MAXIMUM_DIRECT_GAP_SEC": "0.35",
            "FOUNDATIONPOSE_STATE_JUMP_CONFIRMATION_FRAMES": "5",
            "FOUNDATIONPOSE_STATE_MAXIMUM_UPRIGHT_TILT_DEG": "25",
            "ALLOW_UNVALIDATED_CAMERA_EXTRINSIC": "1",
            "SIM_MAP_CALIBRATION": str(
                ROOT / "configs/twin/sim_map_calibration.diagnostic_identity.json"
            ),
            "ALLOW_DIAGNOSTIC_CALIBRATION": "1",
            "OBJECT_ACCEPT_DIAGNOSTIC_WORLD_AS_SIM": "1",
            "USE_POINTCLOUD_FALLBACK": "0",
            "ADD_TABLE": "0",
            "ADD_ROUND_TABLE_DEMO": "1",
            "TABLE_CENTER_X_M": "-0.735",
            "TABLE_CENTER_Y_M": "-0.02",
            "TABLE_TOP_Z_M": "0.79",
            "ROUND_TABLE_RADIUS_M": "0.45",
            "G1_BASE_TO_ARTICULATION_ROOT_MATRIX": "-1 0 0 0 0 -1 0 0 0 0 1 0.8 0 0 0 1",
            "G1_ARTICULATION_ROOT_FRAME_ID": "pelvis",
            # The stationary object frame ignores odometry. Apply the official
            # USD forward-axis correction to the robot presentation itself so
            # the G1 faces the negative-X table / camera field of view.
            "DIAGNOSTIC_ROOT_PRESENTATION_YAW_OFFSET_DEG": "180",
            "DIAGNOSTIC_ANCHOR_ROOT_YAW_TO_FIRST_SAMPLE": "1",
            "FIXED_VIEWER_CAMERA": "1",
            "VIEWER_CAMERA_POSITION_X_M": "1.25",
            "VIEWER_CAMERA_POSITION_Y_M": "-1.45",
            "VIEWER_CAMERA_POSITION_Z_M": "1.35",
            "VIEWER_CAMERA_TARGET_X_M": "-0.32",
            "VIEWER_CAMERA_TARGET_Y_M": "0.0",
            "VIEWER_CAMERA_TARGET_Z_M": "0.82",
            "OBJECT_INTERPOLATION_DELAY_MS": "120",
            "OBJECT_DISPLAY_MAX_LINEAR_SPEED_MPS": "0.45",
            "OBJECT_DISPLAY_MAX_ANGULAR_SPEED_DEG_S": "120",
            "ENABLE_TWIN_RERUN_VIEWER": "0",
            "ROS_DOMAIN_ID": "50",
            "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
            "ROS_LOCALHOST_ONLY": "0",
            "HEADLESS": "0",
            "OMNI_KIT_ACCEPT_EULA": "YES",
        }
    )
    environment.pop("TARGET_CONFIG", None)
    environment.pop("LIVE_MAP_SESSION_CONTRACT", None)
    update_status(status_path, "starting", "Starting live G1, RGB-D and OmniGibson")
    active_log = active_log_path.open("x", encoding="utf-8")
    active = subprocess.Popen(
        ["bash", str(ROOT / "tools/run_g1_active_object_twin.sh")],
        cwd=ROOT,
        env=environment,
        stdout=active_log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    video = output / "g1_vlm_two_coke_6d_sync_60s.mp4"
    recorder: subprocess.Popen[Any] | None = None
    active_status = -1
    try:
        latest_path = active_output / "rgbd_frames/relay_recent/latest.json"
        wait_for_path(latest_path, active, args.startup_timeout_sec)
        update_status(status_path, "rgbd_ready", "RGB-D ready; freezing one VLM inspection frame")
        snapshot_latest_rgbd(latest_path, capture_dir)
        update_status(
            status_path,
            "vlm_inspection",
            "Qwen VLM inventory + GroundingDINO/SAM2 instance segmentation",
        )
        vlm_graph_dir = capture_dir / "vlm_graph"
        vlm_command = [
            str(DETECTOR_PYTHON),
            str(ROOT / "tools/build_local_image_relation_graph.py"),
            "--backend",
            "qwen_grounded_sam2",
            "--dovsg-root",
            str(ROOT.parent / "dovsg/DovSG"),
            "--image",
            str(capture_dir / "rgb.png"),
            "--output-dir",
            str(vlm_graph_dir),
            "--classes",
            str(ROOT / "configs/scene_graph/g1_coke_can_fine_classes.txt"),
            "--taxonomy",
            str(ROOT / "configs/scene_graph/july_demo_keyword_taxonomy.yaml"),
            "--box-threshold",
            "0.10",
            "--text-threshold",
            "0.12",
            "--nms-iou",
            "0.50",
            "--local-min-confidence",
            "0.08",
            "--local-min-box-area-ratio",
            "0.0001",
            "--local-max-box-area-ratio",
            "0.20",
            "--local-keep-classes",
            "cola can,coke can,coca cola can,drink can,can",
            "--use-mllm-inventory",
            "--mllm-inventory-model",
            "qwen3-vl-flash",
            "--mllm-inventory-max-extra-classes",
            "4",
            "--mllm-inventory-review-passes",
            "0",
            "--use-mllm-verify",
            "--mllm-provider",
            "qwen",
            "--mllm-model",
            "qwen3-vl-flash",
            "--mllm-base-url",
            environment.get(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
            "--mllm-timeout-sec",
            str(int(args.vlm_timeout_sec)),
            "--mllm-confidence-threshold",
            "0.45",
            "--mllm-drop-rejected",
            "--mllm-drop-unverified",
            "--mllm-accept-corrections",
            "--mllm-correction-confidence-threshold",
            "0.60",
            "--mllm-verify-ambiguous-only",
            "--mllm-ambiguity-detector-confidence",
            "0.20",
            "--mllm-ambiguity-competitor-ratio",
            "0.80",
            "--device",
            "cuda",
        ]
        run_checked(vlm_command, output / "vlm_inspection.log", environment)
        graph_path = vlm_graph_dir / "local_scene_graph.json"
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        graph_objects = graph.get("objects") or []
        if len(graph_objects) != 2:
            raise RuntimeError(
                f"VLM fine inspection must yield exactly two Coke instances, got {len(graph_objects)}"
            )
        prepare_command = [
            str(DREAM_PYTHON),
            str(ROOT / "tools/prepare_g1_coke_targets_from_rgbd.py"),
            "--rgb",
            str(capture_dir / "rgb.png"),
            "--depth",
            str(capture_dir / "depth.png"),
            "--intrinsics",
            str(capture_dir / "intrinsics.npy"),
            "--relay-header",
            str(capture_dir / "relay_header.json"),
            "--output-dir",
            str(capture_dir / "foundationpose_bundle"),
            "--local-scene-graph",
            str(graph_path),
            "--parent-id",
            "demo_round_table",
            "--minimum-objects",
            "2",
            "--maximum-objects",
            "2",
            "--minimum-confidence",
            "0.08",
        ]
        run_checked(prepare_command, output / "target_bundle.log", environment)
        bundle_dir = capture_dir / "foundationpose_bundle"
        # Keep the VLM overlay at a stable dashboard path. The service watches
        # recursively and discovers the bundle's exact g1_coke_targets.json.
        shutil.copy2(bundle_dir / "bootstrap_overlay.png", overlay_path)
        target_config = json.loads(
            (bundle_dir / "g1_coke_targets.json").read_text(encoding="utf-8")
        )
        object_ids = [str(item["object_id"]) for item in target_config["targets"]]
        update_status(
            status_path,
            "vlm_complete",
            f"VLM verified {len(object_ids)} Coke cans; initializing two meshes",
            object_ids=object_ids,
        )
        sync = wait_for_mesh_sync(
            active,
            health_endpoint,
            object_ids,
            active_output / "twin/live/omnigibson/object_states.jsonl",
            args.mesh_timeout_sec,
        )
        update_status(
            status_path,
            "sync_ready",
            "Two Coke meshes initialized; live robot + 6D object synchronization ready",
            object_ids=object_ids,
        )
        run_checked(
            [
                str(DREAM_PYTHON),
                str(ROOT / "tools/arrange_g1_vlm_demo_windows.py"),
                "--timeout-sec",
                "60",
                "--dashboard-width",
                "700",
            ],
            output / "window_layout.log",
            environment,
        )
        update_status(
            status_path,
            "recording",
            f"Recording {int(args.sync_duration_sec)} s live robot and two-Coke 6D synchronization",
            seconds_remaining=int(args.sync_duration_sec),
        )
        ffmpeg_log = (output / "ffmpeg.log").open("x", encoding="utf-8")
        recorder = subprocess.Popen(
            ffmpeg_command(video, args.sync_duration_sec, args.record_framerate),
            cwd=ROOT,
            env=environment,
            stdout=ffmpeg_log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        recording_started = time.monotonic()
        while recorder.poll() is None:
            if active.poll() is not None:
                recorder.terminate()
                raise RuntimeError("live twin exited during the 60-second recording")
            remaining = max(
                0, int(round(args.sync_duration_sec - (time.monotonic() - recording_started)))
            )
            update_status(
                status_path,
                "recording",
                "Live robot + two Coke meshes + arbitrary 6D pose synchronization",
                object_ids=object_ids,
                seconds_remaining=remaining,
            )
            time.sleep(1.0)
        ffmpeg_log.close()
        if recorder.returncode != 0:
            raise RuntimeError(f"ffmpeg failed with status {recorder.returncode}")
        recorder = None
        update_status(status_path, "recording_complete", "60-second demo video finalized")
        active_status = stop_process_group(active)
        active_log.close()
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_streams",
                    "-show_format",
                    "-of",
                    "json",
                    str(video),
                ],
                text=True,
            )
        )
        report = {
            "schema_version": "dream/g1-vlm-two-coke-demo-report/v1",
            "status": "PASS",
            "output_dir": str(output),
            "vlm_backend": "qwen3-vl-flash_inventory+GroundingDINO+SAM2",
            "vlm_object_count": len(graph_objects),
            "object_ids": object_ids,
            "mesh_sync": sync,
            "recorded_sync_duration_sec": args.sync_duration_sec,
            "video": str(video),
            "video_probe": probe,
            "active_twin_exit_status": active_status,
            "motion_controlled_by_this_process": False,
            "localization_used_for_object_pose": False,
            "coordinate_scope": "stationary_robot_base_local",
        }
        atomic_json(output / "demo_report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0
    except BaseException as exc:
        update_status(status_path, "failed", str(exc)[-1000:])
        atomic_json(
            output / "demo_report.json",
            {
                "schema_version": "dream/g1-vlm-two-coke-demo-report/v1",
                "status": "FAIL",
                "error": str(exc),
                "active_launcher_tail": tail(active_log_path),
                "motion_controlled_by_this_process": False,
            },
        )
        raise
    finally:
        if recorder is not None and recorder.poll() is None:
            recorder.terminate()
            try:
                recorder.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                recorder.kill()
        if active.poll() is None:
            active_status = stop_process_group(active)
        if not active_log.closed:
            active_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
