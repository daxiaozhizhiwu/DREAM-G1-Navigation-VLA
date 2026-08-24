#!/usr/bin/env python3
"""Run and record the integrated active-perception-to-object-twin simulation."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from run_foundationpose_twin_triple_view_demo import (  # noqa: E402
    ManagedProcess,
    dismiss_small_rerun_notifications,
    find_role_windows,
    port_is_open,
    start_process,
    start_recorder,
    stop_process,
    wait_for_port,
)
from run_foundationpose_identical_triple_view_demo import (  # noqa: E402
    unlock_active_desktop_session,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--rerun-port", type=int, default=9896)
    parser.add_argument("--record-framerate", type=int, default=20)
    parser.add_argument("--no-record-video", action="store_true")
    parser.add_argument("--window-wait-sec", type=float, default=600.0)
    args = parser.parse_args()
    if args.record_framerate < 5 or args.record_framerate > 60:
        parser.error("--record-framerate must be within [5, 60]")
    if args.rerun_port < 1024 or args.rerun_port > 65535:
        parser.error("--rerun-port must be within [1024, 65535]")
    return args


def move_resize(display: Any, window: Any, x: int, y: int, width: int, height: int) -> None:
    from Xlib import X, protocol

    state_message = display.intern_atom("_NET_WM_STATE")
    for first, second in (
        (
            display.intern_atom("_NET_WM_STATE_MAXIMIZED_VERT"),
            display.intern_atom("_NET_WM_STATE_MAXIMIZED_HORZ"),
        ),
        (display.intern_atom("_NET_WM_STATE_FULLSCREEN"), 0),
        (display.intern_atom("_NET_WM_STATE_HIDDEN"), 0),
    ):
        event = protocol.event.ClientMessage(
            window=window,
            client_type=state_message,
            data=(32, [0, first, second, 1, 0]),
        )
        display.screen().root.send_event(
            event,
            event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask,
        )
    moveresize = display.intern_atom("_NET_MOVERESIZE_WINDOW")
    flags = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)
    event = protocol.event.ClientMessage(
        window=window,
        client_type=moveresize,
        data=(32, [flags, x, y, width, height]),
    )
    display.screen().root.send_event(
        event,
        event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask,
    )
    window.map()


def arrange_visible_mission_windows() -> set[str]:
    """Tile mapping as two views and operation as source/Rerun/twin."""

    from Xlib import X, display as xdisplay

    display = xdisplay.Display()
    screen = display.screen()
    width = int(screen.width_in_pixels)
    height = max(480, int(screen.height_in_pixels) - 28)
    found = find_role_windows(display)
    if {"source", "rerun", "twin"}.issubset(found):
        widths = [width // 3, width // 3, width - 2 * (width // 3)]
        for role, x, role_width in (
            ("source", 0, widths[0]),
            ("rerun", widths[0], widths[1]),
            ("twin", widths[0] + widths[1], widths[2]),
        ):
            move_resize(display, found[role], x, 28, role_width, height)
    elif {"rerun", "twin"}.issubset(found):
        rerun_width = int(width * 0.55)
        move_resize(display, found["rerun"], 0, 28, rerun_width, height)
        move_resize(display, found["twin"], rerun_width, 28, width - rerun_width, height)
    elif "rerun" in found:
        # During the post-detector bootstrap card the source simulator has
        # already closed. Use the whole desktop for RGB/depth/mask evidence.
        move_resize(display, found["rerun"], 0, 28, width, height)
    else:
        display.close()
        return set(found)
    display.sync()
    if "rerun" in found:
        dismiss_small_rerun_notifications(display, found["rerun"])
        display.sync()
    try:
        from Xlib import XK
        from Xlib.ext import xtest

        escape = display.keysym_to_keycode(XK.string_to_keysym("Escape"))
        xtest.fake_input(display, X.KeyPress, escape)
        xtest.fake_input(display, X.KeyRelease, escape)
        display.sync()
    except Exception:
        pass
    for role in ("source", "rerun", "twin"):
        if role in found:
            try:
                found[role].configure(stack_mode=X.Above)
            except Exception:
                pass
    display.sync()
    display.close()
    return set(found)


def ffprobe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration,size",
            "-of",
            "json",
            str(path),
        ],
        cwd=ROOT,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        return {"ok": False, "output": result.stdout[-2000:]}
    return {"ok": True, **json.loads(result.stdout)}


def concatenate_video_segments(segments: list[Path], output: Path, log_path: Path) -> None:
    if not segments:
        raise RuntimeError("no live visualization segment was recorded")
    concat_list = output.parent / "video_segments/concat.txt"
    concat_list.parent.mkdir(parents=True, exist_ok=True)
    concat_list.write_text(
        "".join(f"file '{path.resolve()}'\n" for path in segments),
        encoding="utf-8",
    )
    with log_path.open("w", encoding="utf-8") as log_stream:
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "-n",
                str(output),
            ],
            cwd=ROOT,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0 or not output.is_file():
        raise RuntimeError(f"video segment concatenation failed; see {log_path}")


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = (
        ROOT / "debug" / f"g1_integrated_visual_acceptance_{timestamp}"
        if args.output_root is None
        else args.output_root.expanduser().resolve()
    )
    if output.exists():
        raise FileExistsError(f"refusing existing output: {output}")
    output.mkdir(parents=True)
    pipeline_output = output / "pipeline"
    recording_id = f"g1-integrated-{uuid.uuid4()}"
    application_id = "DREAM_G1_integrated_mission"
    connect_url = f"rerun+http://127.0.0.1:{args.rerun_port}/proxy"
    rrd_path = output / "integrated_mission.rrd"
    video_path = output / "integrated_active_perception_object_twin.mp4"
    if port_is_open(args.rerun_port):
        raise RuntimeError(f"Rerun port is already in use: {args.rerun_port}")

    environment = dict(os.environ)
    environment["OMNI_KIT_ACCEPT_EULA"] = environment.get("OMNI_KIT_ACCEPT_EULA", "YES")
    environment.setdefault("OMNIGIBSON_DATA_PATH", "/home/dream/omnigibson_data")
    rerun_exe = Path("/home/dream/miniforge3/envs/dream/bin/rerun")
    if not rerun_exe.is_file():
        raise FileNotFoundError(rerun_exe)

    processes: list[ManagedProcess] = []
    recorder: ManagedProcess | None = None
    acceptance: ManagedProcess | None = None
    acceptance_code: int | None = None
    recording_started_wall: float | None = None
    recording_started_walls: list[float] = []
    recorded_phases: list[int] = []
    video_segments: list[Path] = []
    active_recording_phase: int | None = None
    observed_window_roles: set[str] = set()
    try:
        unlock_active_desktop_session()
        rerun_server = start_process(
            "shared Rerun recording server",
            [
                str(rerun_exe),
                "--serve-grpc",
                "--port",
                str(args.rerun_port),
                "--save",
                str(rrd_path),
                "--server-memory-limit",
                "6GB",
            ],
            output / "rerun_server.log",
            env=environment,
        )
        processes.append(rerun_server)
        wait_for_port(rerun_server, args.rerun_port, 30.0)
        rerun_viewer = start_process(
            "shared Rerun viewer",
            [
                str(rerun_exe),
                connect_url,
                "--memory-limit",
                "6GB",
                "--hide-welcome-screen",
                "--expect-data-soon",
                "--window-size",
                "1056x900",
            ],
            output / "rerun_viewer.log",
            env=environment,
        )
        processes.append(rerun_viewer)

        command = [
            "bash",
            str(ROOT / "tools/run_g1_offline_mainline_acceptance.sh"),
            "--output-root",
            str(pipeline_output),
            "--visual",
            "--no-video",
            "--rerun-connect-url",
            connect_url,
            "--rerun-application-id",
            application_id,
            "--rerun-recording-id",
            recording_id,
        ]
        if args.quick:
            command.append("--quick")
        acceptance = start_process(
            "integrated offline mainline",
            command,
            output / "pipeline_console.log",
            env=environment,
        )
        processes.append(acceptance)

        window_deadline = time.monotonic() + args.window_wait_sec
        segment_dir = output / "video_segments"
        segment_dir.mkdir(parents=True, exist_ok=True)
        console_path = output / "pipeline_console.log"
        last_arrange = 0.0
        while acceptance.process.poll() is None:
            now = time.monotonic()
            if now - last_arrange >= 3.0:
                try:
                    roles = arrange_visible_mission_windows()
                    observed_window_roles.update(roles)
                    console_text = (
                        console_path.read_text(encoding="utf-8", errors="replace")
                        if console_path.is_file()
                        else ""
                    )
                    entered_bootstrap = "[offline-mainline] 3/6" in console_text
                    entered_operation = "[offline-mainline] 4/6" in console_text
                    current_pipeline_phase = 3 if entered_operation else 2 if entered_bootstrap else 1
                    if (
                        recorder is not None
                        and active_recording_phase is not None
                        and current_pipeline_phase > active_recording_phase
                    ):
                        stop_process(recorder)
                        recorder = None
                        active_recording_phase = None

                    desired_phase: int | None = None
                    required_roles: set[str] = set()
                    if entered_operation:
                        if (pipeline_output / "object_twin/rgbd_source/source_frame_0000.png").is_file():
                            desired_phase = 3
                            required_roles = {"source", "rerun", "twin"}
                    elif entered_bootstrap:
                        if (pipeline_output / "coke_bootstrap/bootstrap_report.json").is_file():
                            desired_phase = 2
                            required_roles = {"rerun"}
                    elif "[capture] 0001/" in console_text:
                        desired_phase = 1
                        required_roles = {"rerun", "twin"}

                    if (
                        recorder is None
                        and desired_phase is not None
                        and desired_phase not in recorded_phases
                        and not args.no_record_video
                        and required_roles.issubset(roles)
                    ):
                        segment_path = segment_dir / f"phase_{desired_phase}.mp4"
                        recorder = start_recorder(
                            segment_path,
                            segment_dir / f"phase_{desired_phase}_ffmpeg.log",
                            args.record_framerate,
                        )
                        started_wall = time.time()
                        if recording_started_wall is None:
                            recording_started_wall = started_wall
                        recording_started_walls.append(started_wall)
                        active_recording_phase = desired_phase
                        recorded_phases.append(desired_phase)
                        video_segments.append(segment_path)
                        processes.append(recorder)
                    last_arrange = now
                except Exception as exc:
                    print(f"[integrated-visual] window arrangement pending: {exc}", flush=True)
            if not recorded_phases and now > window_deadline and not args.no_record_video:
                raise TimeoutError("active-perception OmniGibson and Rerun windows did not appear")
            time.sleep(0.5)

        acceptance_code = int(acceptance.process.returncode or 0)
        if recorder is not None:
            time.sleep(1.0)
            stop_process(recorder)
            recorder = None
            active_recording_phase = None
    finally:
        if recorder is not None:
            stop_process(recorder)
        # The central RRD writer must be stopped gracefully so its final chunks
        # and store metadata are flushed before verification.
        if processes:
            for item in reversed(processes):
                stop_process(item)

    acceptance_path = pipeline_output / "acceptance.json"
    acceptance_report = (
        json.loads(acceptance_path.read_text(encoding="utf-8"))
        if acceptance_path.is_file()
        else {}
    )
    if not args.no_record_video and video_segments:
        concatenate_video_segments(
            video_segments,
            video_path,
            output / "video_concat.log",
        )
    rrd_verify = subprocess.run(
        [str(rerun_exe), "rrd", "verify", str(rrd_path)],
        cwd=ROOT,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    rrd_print = subprocess.run(
        [str(rerun_exe), "rrd", "print", str(rrd_path)],
        cwd=ROOT,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    required_entities = {
        "active_semantic_points": "/world/point_cloud",
        "active_lidar_navigation": "/world/lidar_map",
        "active_relation_graph": "/online_world_model/relation_hierarchy",
        "bootstrap_instances": "/mission/bootstrap/overlay",
        "operation_nvblox_mesh": "/mission/operation/world/nvblox_mesh",
        "operation_objects": "/mission/operation/world/objects",
        "operation_g1_fk": "/mission/operation/world/g1",
        "operation_joints": "/mission/operation/joints",
    }
    entity_counts = {
        name: rrd_print.stdout.count(entity)
        for name, entity in required_entities.items()
    }
    video_probe = (
        None
        if args.no_record_video or not video_path.is_file()
        else ffprobe(video_path)
    )
    checks = {
        "offline_pipeline_process_succeeded": acceptance_code == 0,
        "offline_pipeline_passed": acceptance_report.get("status") == "OFFLINE_CHAIN_PASS",
        "shared_rerun_rrd_exists": rrd_path.is_file() and rrd_path.stat().st_size > 0,
        "shared_rerun_rrd_verified": rrd_verify.returncode == 0,
        "shared_recording_contains_active_perception": all(
            entity_counts[name] > 0
            for name in (
                "active_semantic_points",
                "active_lidar_navigation",
                "active_relation_graph",
            )
        ),
        "shared_recording_contains_bootstrap": entity_counts["bootstrap_instances"] > 0,
        "shared_recording_contains_operation_twin": all(
            entity_counts[name] > 0
            for name in (
                "operation_nvblox_mesh",
                "operation_objects",
                "operation_g1_fk",
                "operation_joints",
            )
        ),
        "active_perception_windows_observed": {"rerun", "twin"}.issubset(observed_window_roles),
        "video_recorded": args.no_record_video or bool(video_probe and video_probe.get("ok")),
        "all_three_visual_phases_recorded": args.no_record_video or recorded_phases == [1, 2, 3],
    }
    manifest = {
        "schema_version": "dream/g1-integrated-visual-acceptance/v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "truth_contract": (
            "simulation truth is exported only for post-run evaluation; active mapping, "
            "bootstrap, FoundationPose and twin updates consume their declared sensor/state streams"
        ),
        "live_g1_claim": False,
        "application_id": application_id,
        "recording_id": recording_id,
        "shared_rerun_recording": str(rrd_path),
        "video": None if args.no_record_video else str(video_path),
        "video_probe": video_probe,
        "video_recording_started_wall_time": recording_started_wall,
        "video_recording_started_wall_times": recording_started_walls,
        "video_segments": [str(path) for path in video_segments],
        "video_edit_policy": (
            "three unsped live screen-capture segments concatenated losslessly; "
            "simulator startup waits are omitted"
        ),
        "observed_window_roles": sorted(observed_window_roles),
        "pipeline_acceptance": str(acceptance_path),
        "pipeline_process_exit_code": acceptance_code,
        "rerun_verify_output": rrd_verify.stdout[-4000:],
        "rerun_entity_counts": entity_counts,
        "rerun_print_status": rrd_print.returncode,
    }
    manifest_path = output / "integrated_visual_acceptance.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if manifest["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
