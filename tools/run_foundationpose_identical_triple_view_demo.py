#!/usr/bin/env python3
"""Run and record no-oracle tracking of three visually identical bottles."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    create_identical_registration_mesh,
)
from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from run_foundationpose_twin_triple_view_demo import (  # noqa: E402
    DEFAULT_FOUNDATIONPOSE_ROOT,
    ManagedProcess,
    arrange_windows,
    conda_environment,
    port_is_open,
    start_process,
    start_recorder,
    stop_process,
    tail,
    wait_for_port,
    wait_for_pose_health,
    wait_process,
)


def unlock_active_desktop_session() -> list[str]:
    """Unlock only this user's active graphical session before recording.

    The idle inhibitor prevents a new lock, but it cannot dismiss a lock that
    was already active before this launcher started.
    """

    loginctl = shutil.which("loginctl")
    if loginctl is None:
        return []
    listing = subprocess.run(
        [loginctl, "list-sessions", "--no-legend"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    ).stdout
    unlocked: list[str] = []
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        session_id, uid_text = fields[0], fields[1]
        if uid_text != str(os.getuid()):
            continue
        properties = subprocess.run(
            [
                loginctl,
                "show-session",
                session_id,
                "-p",
                "Active",
                "-p",
                "LockedHint",
                "-p",
                "Type",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        ).stdout
        values = dict(
            line.split("=", 1) for line in properties.splitlines() if "=" in line
        )
        if (
            values.get("Active") == "yes"
            and values.get("LockedHint") == "yes"
            and values.get("Type") in {"x11", "wayland"}
        ):
            result = subprocess.run(
                [loginctl, "unlock-session", session_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if result.returncode == 0:
                unlocked.append(session_id)
    return unlocked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--foundationpose-root", type=Path, default=DEFAULT_FOUNDATIONPOSE_ROOT)
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--registration-iterations", type=int, default=4)
    parser.add_argument("--tracking-iterations", type=int, default=2)
    parser.add_argument("--reinitialize-gate-m", type=float, default=0.22)
    parser.add_argument("--pre-sequence-hold-sec", type=float, default=12.0)
    parser.add_argument("--post-hold-sec", type=float, default=3.0)
    parser.add_argument("--viewer-render-hz", type=float, default=20.0)
    parser.add_argument("--record-framerate", type=int, default=20)
    parser.add_argument("--max-source-frames", type=int, default=0)
    parser.add_argument("--no-record-video", action="store_true")
    parser.add_argument("--no-arrange-windows", action="store_true")
    parser.add_argument("--startup-timeout-sec", type=float, default=300.0)
    parser.add_argument("--base-port", type=int, default=4490)
    parser.add_argument("--rerun-port", type=int, default=9890)
    parser.add_argument(
        "--asset-profile",
        choices=("temporary_proxy", "coke_can_v1"),
        default="temporary_proxy",
    )
    parser.add_argument(
        "--asset-registry",
        type=Path,
        default=ROOT / "configs/twin/assets.coke_can_demo.json",
    )
    args = parser.parse_args()
    if args.rate_hz <= 0.0 or args.rate_hz > 30.0:
        parser.error("--rate-hz must be within (0, 30]")
    if args.pre_sequence_hold_sec < 5.0:
        parser.error("--pre-sequence-hold-sec must be at least 5 seconds")
    if args.record_framerate <= 0 or args.record_framerate > 60:
        parser.error("--record-framerate must be within [1, 60]")
    if args.max_source_frames < 0:
        parser.error("--max-source-frames cannot be negative")
    return args


def main() -> int:
    args = parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("set OMNI_KIT_ACCEPT_EULA=YES only after accepting the NVIDIA EULA")
    fp_root = args.foundationpose_root.expanduser().resolve()
    if not (fp_root / "estimater.py").is_file():
        raise FileNotFoundError(fp_root)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = (
        ROOT / "debug" / f"foundationpose_identical_triple_view_demo_{timestamp}"
        if args.output_dir is None
        else args.output_dir.expanduser().resolve()
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    visual_usd: Path | None = None
    asset_id = "identical_bottle_temporary_metric_proxy"
    semantic_class = "bottle_of_coke"
    if args.asset_profile == "coke_can_v1":
        asset = AssetRegistry.load(args.asset_registry).get("coke_can_v1")
        asset.require_production_ready()
        mesh = asset.registration_mesh
        visual_usd = asset.visual_usd
        asset_id = asset.asset_id
        semantic_class = asset.semantic_class
        assert mesh is not None and visual_usd is not None
    else:
        assets = output / "assets"
        mesh = create_identical_registration_mesh(assets)

    conda = shutil.which("conda")
    rerun_exe = Path(sys.executable).with_name("rerun")
    if conda is None or not rerun_exe.is_file():
        raise RuntimeError("launch from the dream conda environment with rerun installed")
    frame_port, truth_port, estimate_port, ack_port, health_port = [
        args.base_port + offset for offset in range(5)
    ]
    required_ports = [
        frame_port,
        truth_port,
        estimate_port,
        ack_port,
        health_port,
        args.rerun_port,
    ]
    occupied = [port for port in required_ports if port_is_open(port)]
    if occupied:
        raise RuntimeError(f"required ports already in use: {occupied}")
    endpoints = {
        "frame": f"tcp://127.0.0.1:{frame_port}",
        "ground_truth": f"tcp://127.0.0.1:{truth_port}",
        "estimate": f"tcp://127.0.0.1:{estimate_port}",
        "ack": f"tcp://127.0.0.1:{ack_port}",
        "health": f"tcp://127.0.0.1:{health_port}",
    }

    base_environment = dict(os.environ)
    base_environment["OMNI_KIT_ACCEPT_EULA"] = "YES"
    if Path("/home/dream/omnigibson_data").is_dir():
        base_environment.setdefault("OMNIGIBSON_DATA_PATH", "/home/dream/omnigibson_data")
    dream_environment = conda_environment(conda, "dream", base_environment)
    isaac_environment = conda_environment(conda, "isaacsim51", base_environment)
    fp_environment = conda_environment(conda, "foundationpose", base_environment)
    fp_environment["CUDA_HOME"] = "/usr/local/cuda-12.1"
    fp_environment["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.1/lib64" + (
        ":" + fp_environment["LD_LIBRARY_PATH"]
        if fp_environment.get("LD_LIBRARY_PATH")
        else ""
    )
    dream_python = str(Path(dream_environment["CONDA_PREFIX"]) / "bin/python")
    isaac_python = str(Path(isaac_environment["CONDA_PREFIX"]) / "bin/python")
    fp_python = str(Path(fp_environment["CONDA_PREFIX"]) / "bin/python")
    source_appdata = Path("/home/dream/.cache/dream_pose_validation/omnigibson_source_appdata")
    source_appdata.mkdir(parents=True, exist_ok=True)
    shared_global = Path("/home/dream/BEHAVIOR-1K/OmniGibson/appdata/global")
    if not shared_global.is_dir():
        raise FileNotFoundError(shared_global)
    source_global = source_appdata / "global"
    if not source_global.exists():
        source_global.symlink_to(shared_global, target_is_directory=True)
    source_environment = dict(isaac_environment)
    source_environment["OMNIGIBSON_APPDATA_PATH"] = str(source_appdata)

    processes: list[ManagedProcess] = []
    recorder: ManagedProcess | None = None
    layout_applied = False
    health: dict[str, Any] | None = None
    video = output / "foundationpose_identical_omnigibson_rerun_triple_view.mp4"
    started = time.monotonic()
    try:
        unlocked = unlock_active_desktop_session()
        if unlocked:
            print(f"[identical-demo] unlocked active desktop session(s): {unlocked}", flush=True)
        inhibitor_exe = shutil.which("gnome-session-inhibit")
        if inhibitor_exe is not None:
            inhibitor = start_process(
                "desktop idle inhibitor",
                [
                    inhibitor_exe,
                    "--app-id",
                    "dream.foundationpose.identical.validation",
                    "--reason",
                    "Recording the operator-requested identical-object validation",
                    "--inhibit",
                    "idle:suspend",
                    "--inhibit-only",
                ],
                output / "desktop_inhibitor.log",
                env=dream_environment,
            )
            processes.append(inhibitor)
        screensaver = shutil.which("xdg-screensaver")
        if screensaver is not None:
            subprocess.run(
                [screensaver, "reset"],
                env=dream_environment,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        viewer = start_process(
            "Rerun viewer",
            [
                str(rerun_exe),
                "--port",
                str(args.rerun_port),
                "--memory-limit",
                "2GB",
                "--hide-welcome-screen",
                "--expect-data-soon",
                "--window-size",
                "640x900",
            ],
            output / "rerun_viewer.log",
            env=dream_environment,
        )
        processes.append(viewer)
        wait_for_port(viewer, args.rerun_port, 30.0)

        pose = start_process(
            "FoundationPose identical-object service",
            [
                fp_python,
                str(ROOT / "tools/run_foundationpose_identical_multiobject_service.py"),
                "--foundationpose-root",
                str(fp_root),
                "--mesh",
                str(mesh),
                "--frame-subscribe-endpoint",
                endpoints["frame"],
                "--estimate-bind-endpoint",
                endpoints["estimate"],
                "--health-bind-endpoint",
                endpoints["health"],
                "--registration-iterations",
                str(args.registration_iterations),
                "--tracking-iterations",
                str(args.tracking_iterations),
                "--reinitialize-gate-m",
                str(args.reinitialize_gate_m),
                "--asset-id",
                asset_id,
                "--semantic-class",
                semantic_class,
                "--output-dir",
                str(output / "pose"),
            ],
            output / "foundationpose.log",
            env=fp_environment,
        )
        processes.append(pose)
        health = wait_for_pose_health(pose, endpoints["health"], args.startup_timeout_sec)
        print(f"[identical-demo] FoundationPose ready on {health['gpu']}", flush=True)

        twin = start_process(
            "OmniGibson estimated-pose twin",
            [
                isaac_python,
                str(ROOT / "tools/run_identical_bottle_omnigibson_twin.py"),
                "--estimate-subscribe-endpoint",
                endpoints["estimate"],
                "--ack-bind-endpoint",
                endpoints["ack"],
                "--viewer-render-hz",
                str(args.viewer_render_hz),
                "--post-eos-hold-sec",
                str(args.post_hold_sec),
                "--output-dir",
                str(output / "twin"),
            ]
            + (
                ["--asset-profile", args.asset_profile, "--visual-usd", str(visual_usd)]
                if visual_usd is not None
                else []
            ),
            output / "omnigibson_twin.log",
            env=isaac_environment,
        )
        processes.append(twin)
        wait_for_port(twin, ack_port, args.startup_timeout_sec)

        rerun_bridge = start_process(
            "Rerun identical-track visualizer",
            [
                dream_python,
                str(ROOT / "tools/run_identical_bottle_rerun.py"),
                "--estimate-subscribe-endpoint",
                endpoints["estimate"],
                "--rerun-connect-url",
                f"rerun+http://127.0.0.1:{args.rerun_port}/proxy",
                "--post-eos-hold-sec",
                str(args.post_hold_sec),
                "--output-dir",
                str(output / "rerun"),
                "--asset-profile",
                args.asset_profile,
            ],
            output / "rerun_bridge.log",
            env=dream_environment,
        )
        processes.append(rerun_bridge)
        time.sleep(1.0)

        source_command = [
            isaac_python,
            str(ROOT / "tools/run_identical_bottle_rgbd_source.py"),
            "--frame-bind-endpoint",
            endpoints["frame"],
            "--ground-truth-bind-endpoint",
            endpoints["ground_truth"],
            "--rate-hz",
            str(args.rate_hz),
            "--pre-sequence-hold-sec",
            str(args.pre_sequence_hold_sec),
            "--post-hold-sec",
            str(args.post_hold_sec),
            "--output-dir",
            str(output / "source"),
        ]
        if args.max_source_frames:
            source_command += ["--max-frames", str(args.max_source_frames)]
        if visual_usd is not None:
            source_command += [
                "--asset-profile",
                args.asset_profile,
                "--visual-usd",
                str(visual_usd),
            ]
        source = start_process(
            "OmniGibson identity-free RGB-D source",
            source_command,
            output / "rgbd_source.log",
            env=source_environment,
        )
        processes.append(source)
        if not args.no_arrange_windows:
            width, height = arrange_windows(min(150.0, args.startup_timeout_sec))
            layout_applied = True
            print(
                f"[identical-demo] tiled source / Rerun / twin on {width}x{height}", flush=True
            )
        if not args.no_record_video:
            unlocked = unlock_active_desktop_session()
            if unlocked:
                print(
                    f"[identical-demo] unlocked desktop immediately before capture: {unlocked}",
                    flush=True,
                )
            recorder = start_recorder(video, output / "ffmpeg.log", args.record_framerate)
            time.sleep(0.5)

        nominal_duration = (
            args.max_source_frames / args.rate_hz
            if args.max_source_frames
            else args.pre_sequence_hold_sec + 48.0 + args.post_hold_sec
        )
        source_code = wait_process(source, nominal_duration + 120.0)
        if source_code != 0 and not (output / "source/source_report.json").is_file():
            raise RuntimeError(f"RGB-D source failed ({source_code})\n{tail(source.log_path)}")
        if recorder is not None:
            stop_process(recorder)
            recorder = None
            if not video.is_file() or video.stat().st_size < 1_000_000:
                raise RuntimeError("recording is missing or nearly static (<1 MB)")
            print(f"[identical-demo] video finalized: {video}", flush=True)
        for item in (pose, rerun_bridge, twin):
            code = wait_process(item, 120.0)
            if code != 0:
                raise RuntimeError(f"{item.name} failed ({code})\n{tail(item.log_path)}")
    finally:
        if recorder is not None:
            stop_process(recorder)
        for item in reversed(processes):
            stop_process(item, timeout_sec=30.0 if "OmniGibson" in item.name else 15.0)

    evaluation = output / "evaluation.json"
    result = subprocess.run(
        [
            dream_python,
            str(ROOT / "tools/evaluate_foundationpose_identical_run.py"),
            "--ground-truth",
            str(output / "source/ground_truth.jsonl"),
            "--estimates",
            str(output / "pose/estimates.jsonl"),
            "--twin-acks",
            str(output / "twin/acks.jsonl"),
            "--mesh",
            str(mesh),
            "--source-report",
            str(output / "source/source_report.json"),
            "--service-report",
            str(output / "pose/service_report.json"),
            "--twin-report",
            str(output / "twin/twin_report.json"),
            "--output",
            str(evaluation),
            "--asset-profile",
            args.asset_profile,
        ],
        cwd=ROOT,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("offline identical-object evaluation failed")
    measured = json.loads(evaluation.read_text(encoding="utf-8"))
    summary = {
        "schema_version": "dream/foundationpose-identical-triple-view-demo/v1",
        "scope": (
            "three identical measured Coke-can assets; no source ID/mask/pose to estimator"
            if args.asset_profile == "coke_can_v1"
            else "three identical temporary bottles; no source ID/mask/pose to estimator"
        ),
        "asset_profile": args.asset_profile,
        "asset_id": asset_id,
        "visual_usd": None if visual_usd is None else str(visual_usd),
        "output_dir": str(output),
        "elapsed_wall_sec": time.monotonic() - started,
        "layout_applied": layout_applied,
        "video": None if args.no_record_video else str(video),
        "video_exists": video.is_file() if not args.no_record_video else False,
        "foundationpose_health": health,
        "measured_evaluation": measured,
        "ground_truth_consumed_by_estimator": False,
        "ground_truth_consumed_by_twin": False,
        "identity_oracle_audit_passed": measured["identity_oracle_audit_passed"],
        "temporary_asset": args.asset_profile == "temporary_proxy",
        "real_g1_claim": False,
        "production_deployment_claim": False,
    }
    (output / "triple_view_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
