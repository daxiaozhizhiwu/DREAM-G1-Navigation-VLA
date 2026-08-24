#!/usr/bin/env python3
"""Run the non-VLM two-Coke twin and automatically record one desktop minute."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from run_g1_vlm_coke_demo_recording import (  # noqa: E402
    ffmpeg_command,
    stop_process_group,
    update_status,
    wait_for_mesh_sync,
)


DEFAULT_TARGET = (
    ROOT
    / "debug/g1_session_local_table_fine_twin_20260814_171233/semantic/"
    "g1_session_local_table_fine_twin_20260814_171233/"
    "foundationpose_target_updates/20260814_171401_164984_table_1/"
    "g1_coke_targets.json"
)


def object_ids_from_target(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    targets = payload.get("targets") if isinstance(payload, dict) else None
    if not isinstance(targets, list) or len(targets) != 2:
        raise ValueError("automatic recording requires exactly two configured targets")
    values = [str(item.get("object_id") or "") for item in targets]
    if any(not value for value in values) or len(set(values)) != 2:
        raise ValueError("target config must contain two unique object IDs")
    return values


def ffprobe(path: Path) -> dict[str, Any]:
    return json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--record-duration-sec", type=float, default=60.0)
    parser.add_argument("--prepare-delay-sec", type=float, default=20.0)
    parser.add_argument("--record-framerate", type=int, default=20)
    parser.add_argument("--startup-timeout-sec", type=float, default=240.0)
    args = parser.parse_args()
    if args.record_duration_sec < 60.0:
        parser.error("record duration must be at least 60 seconds")
    if not 0.0 <= args.prepare_delay_sec <= 300.0:
        parser.error("prepare delay must be within [0, 300] seconds")
    if not 5 <= args.record_framerate <= 60:
        parser.error("record framerate must be within [5, 60]")
    if not os.environ.get("DISPLAY"):
        raise RuntimeError("DISPLAY is empty; desktop recording is unavailable")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    output = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else ROOT / "debug" / f"g1_two_coke_auto_recording_{stamp}"
    )
    if output.exists():
        raise FileExistsError(f"refusing existing output directory: {output}")
    output.mkdir(parents=True)
    live_output = output / "live"
    video = output / "g1_two_coke_6d_sync_60s.mp4"
    status_path = output / "recording_status.json"
    target_path = Path(os.environ.get("TARGET_CONFIG", str(DEFAULT_TARGET))).resolve()
    object_ids = object_ids_from_target(target_path)
    health_endpoint = os.environ.get(
        "FOUNDATIONPOSE_HEALTH_ENDPOINT", "tcp://127.0.0.1:26128"
    )

    environment = dict(os.environ)
    environment.setdefault("G1_TWO_COKE_POSE_MODE", "session_odom")
    environment.update(
        {
            "OUTPUT_DIR": str(live_output),
            "TARGET_CONFIG": str(target_path),
            "DURATION_SEC": str(
                int(
                    args.startup_timeout_sec
                    + args.prepare_delay_sec
                    + args.record_duration_sec
                    + 120.0
                )
            ),
            "DEMO_STATUS_FILE": str(status_path),
        }
    )
    update_status(
        status_path,
        "starting",
        "Starting NON-VLM RGB-D + two-Coke 6D twin; do not move cans yet",
        object_ids=object_ids,
    )

    active_log = (output / "live_runner.log").open("x", encoding="utf-8")
    active = subprocess.Popen(
        ["bash", str(ROOT / "tools/run_g1_two_coke_pose_sync_fast.sh")],
        cwd=ROOT,
        env=environment,
        stdout=active_log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    recorder: subprocess.Popen[Any] | None = None
    ffmpeg_log = None
    try:
        minimum_object_z_m = float(
            environment.get("TABLE_TOP_Z_M", "0.79")
        ) - 0.02
        sync = wait_for_mesh_sync(
            active,
            health_endpoint,
            object_ids,
            live_output
            / "active_object/twin/live/omnigibson/object_states.jsonl",
            args.startup_timeout_sec,
            minimum_object_z_m=minimum_object_z_m,
        )
        update_status(
            status_path,
            "sync_ready",
            "Two current-frame Coke tracks and OmniGibson meshes are stable",
            object_ids=object_ids,
            sync=sync,
        )
        layout = subprocess.run(
            [
                str(sys.executable),
                str(ROOT / "tools/arrange_g1_vlm_demo_windows.py"),
                "--timeout-sec",
                "60",
                "--dashboard-width",
                os.environ.get("RECORDING_DASHBOARD_WIDTH", "960"),
            ],
            cwd=ROOT,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        (output / "window_layout.log").write_text(
            layout.stdout, encoding="utf-8"
        )
        for remaining in range(int(round(args.prepare_delay_sec)), 0, -1):
            if active.poll() is not None:
                raise RuntimeError("live twin exited during preparation countdown")
            update_status(
                status_path,
                "prepare",
                "2/2 Coke meshes verified above table; recording starts automatically",
                object_ids=object_ids,
                seconds_remaining=remaining,
            )
            if remaining in {20, 10, 5, 4, 3, 2, 1}:
                print(f"[two-coke-recording] recording starts in {remaining}s", flush=True)
            time.sleep(1.0)

        # The operator may have walked away during the countdown.  Recheck
        # current, above-table, advancing TRACKING states immediately before
        # ffmpeg starts; historical APPLIED rows are not sufficient.
        final_sync = wait_for_mesh_sync(
            active,
            health_endpoint,
            object_ids,
            live_output
            / "active_object/twin/live/omnigibson/object_states.jsonl",
            min(30.0, args.startup_timeout_sec),
            minimum_object_z_m=minimum_object_z_m,
        )

        update_status(
            status_path,
            "recording",
            "Recording NON-VLM two-Coke arbitrary 6D synchronization",
            object_ids=object_ids,
            seconds_remaining=int(args.record_duration_sec),
        )
        print("\a[two-coke-recording] RECORDING STARTED (60 seconds)", flush=True)
        ffmpeg_log = (output / "ffmpeg.log").open("x", encoding="utf-8")
        recorder = subprocess.Popen(
            ffmpeg_command(video, args.record_duration_sec, args.record_framerate),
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
                raise RuntimeError("live twin exited during recording")
            remaining = max(
                0,
                int(
                    round(
                        args.record_duration_sec
                        - (time.monotonic() - recording_started)
                    )
                ),
            )
            update_status(
                status_path,
                "recording",
                "Recording: move, lift, tilt and replace one can at a time",
                object_ids=object_ids,
                seconds_remaining=remaining,
            )
            time.sleep(1.0)
        if ffmpeg_log is not None:
            ffmpeg_log.close()
            ffmpeg_log = None
        if recorder.returncode != 0:
            raise RuntimeError(f"ffmpeg failed with status {recorder.returncode}")
        recorder = None
        probe = ffprobe(video)
        duration = float((probe.get("format") or {}).get("duration") or 0.0)
        if duration < args.record_duration_sec - 0.5:
            raise RuntimeError(f"recorded video is too short: {duration:.3f}s")
        update_status(
            status_path,
            "recording_complete",
            "60-second video finalized; stopping read-only twin",
            object_ids=object_ids,
            video=str(video),
        )
        active_status = stop_process_group(active)
        active_log.close()
        report = {
            "schema_version": "dream/g1-two-coke-auto-recording/v1",
            "status": "PASS",
            "output_dir": str(output),
            "live_output": str(live_output),
            "video": str(video),
            "video_probe": probe,
            "record_duration_sec": args.record_duration_sec,
            "prepare_delay_sec": args.prepare_delay_sec,
            "object_ids": object_ids,
            "pre_recording_sync": sync,
            "final_pre_recording_sync": final_sync,
            "live_runner_exit_status": active_status,
            "vlm_invoked": False,
            "motion_command_published": False,
            "pose_mode": environment["G1_TWO_COKE_POSE_MODE"],
        }
        (output / "recording_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        env_text = (
            f"export G1_TWO_COKE_RECORDING_DIR={output}\n"
            f"export G1_TWO_COKE_RECORDING_VIDEO={video}\n"
            f"export G1_TWO_COKE_LIVE_OUTPUT={live_output}\n"
        )
        (output / "result.env").write_text(env_text, encoding="utf-8")
        Path("/tmp/g1_two_coke_recording_last.env").write_text(
            env_text, encoding="utf-8"
        )
        print(f"[two-coke-recording] PASS\nResult: {output}\nVideo: {video}")
        return 0
    finally:
        if recorder is not None and recorder.poll() is None:
            recorder.terminate()
            recorder.wait(timeout=10.0)
        if ffmpeg_log is not None:
            ffmpeg_log.close()
        if active.poll() is None:
            stop_process_group(active)
        if not active_log.closed:
            active_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
