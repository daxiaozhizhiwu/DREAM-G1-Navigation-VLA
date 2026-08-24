#!/usr/bin/env python3
"""Run and record the RGB-D -> FoundationPose -> two-view twin validation."""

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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Sequence

import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.pose_validation_demo import create_registration_meshes  # noqa: E402


DEFAULT_FOUNDATIONPOSE_ROOT = Path("/home/dream/.cache/dream_pose_validation/FoundationPose")


@dataclass
class ManagedProcess:
    name: str
    process: subprocess.Popen[Any]
    log_stream: IO[str]
    log_path: Path
    closed: bool = False


def port_is_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.15)
        return probe.connect_ex(("127.0.0.1", int(port))) == 0


def tail(path: Path, lines: int = 40) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def start_process(
    name: str,
    command: Sequence[str],
    log_path: Path,
    *,
    env: dict[str, str] | None = None,
) -> ManagedProcess:
    stream = log_path.open("x", encoding="utf-8")
    process = subprocess.Popen(
        list(command),
        cwd=ROOT,
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    print(f"[triple-view] started {name}: pid={process.pid} log={log_path}", flush=True)
    return ManagedProcess(name, process, stream, log_path)


def conda_environment(conda: str, name: str, base: dict[str, str]) -> dict[str, str]:
    """Resolve activation once so the managed PID is the real Python process."""

    raw = subprocess.check_output([conda, "run", "-n", name, "env", "-0"])
    result = dict(base)
    for item in raw.split(b"\0"):
        if b"=" not in item:
            continue
        key, value = item.split(b"=", 1)
        result[key.decode(errors="replace")] = value.decode(errors="replace")
    return result


def close_log(item: ManagedProcess) -> None:
    if not item.closed:
        item.log_stream.close()
        item.closed = True


def wait_for_port(item: ManagedProcess, port: int, timeout_sec: float) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if item.process.poll() is not None:
            close_log(item)
            raise RuntimeError(f"{item.name} exited early\n{tail(item.log_path)}")
        if port_is_open(port):
            return
        time.sleep(0.2)
    raise TimeoutError(f"timed out waiting for {item.name} on port {port}")


def wait_for_pose_health(item: ManagedProcess, endpoint: str, timeout_sec: float) -> dict[str, Any]:
    context = zmq.Context()
    deadline = time.monotonic() + timeout_sec
    try:
        while time.monotonic() < deadline:
            if item.process.poll() is not None:
                close_log(item)
                raise RuntimeError(f"{item.name} exited early\n{tail(item.log_path)}")
            socket_ = context.socket(zmq.REQ)
            socket_.setsockopt(zmq.LINGER, 0)
            socket_.setsockopt(zmq.RCVTIMEO, 1000)
            socket_.connect(endpoint)
            try:
                socket_.send(b"ping")
                response = socket_.recv_json()
                if response.get("ready") is True:
                    return response
            except zmq.ZMQError:
                pass
            finally:
                socket_.close(linger=0)
            time.sleep(0.25)
    finally:
        context.term()
    raise TimeoutError(f"timed out waiting for {item.name} health endpoint")


def wait_process(item: ManagedProcess, timeout_sec: float, *, allow_shutdown_signal: bool = False) -> int:
    try:
        code = item.process.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        if not allow_shutdown_signal:
            raise TimeoutError(f"{item.name} exceeded {timeout_sec:.1f}s")
        stop_process(item)
        return int(item.process.returncode or 0)
    close_log(item)
    return int(code)


def stop_process(item: ManagedProcess, timeout_sec: float = 20.0) -> None:
    if item.process.poll() is None:
        preferred = signal.SIGTERM if item.name in {"Rerun viewer", "screen recorder"} else signal.SIGINT
        os.killpg(item.process.pid, preferred)
        try:
            item.process.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            os.killpg(item.process.pid, signal.SIGTERM)
            try:
                item.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                os.killpg(item.process.pid, signal.SIGKILL)
                item.process.wait(timeout=5.0)
    close_log(item)


def window_title(window: Any, display: Any) -> str:
    title = window.get_wm_name()
    if title:
        return str(title)
    atom = display.intern_atom("_NET_WM_NAME")
    utf8 = display.intern_atom("UTF8_STRING")
    prop = window.get_full_property(atom, utf8)
    if prop is None:
        return ""
    return prop.value.decode("utf-8", errors="replace") if isinstance(prop.value, bytes) else str(prop.value)


def find_role_windows(display: Any) -> dict[str, Any]:
    aliases = {
        "source": ("rgb-d source simulator", "g1 rgb-d live"),
        "rerun": ("rerun viewer", "rerun.io"),
        "twin": ("omnigibson",),
    }
    result: dict[str, Any] = {}
    scores: dict[str, int] = {}
    pending = list(display.screen().root.query_tree().children)
    while pending:
        window = pending.pop()
        try:
            title = window_title(window, display).lower()
            pending.extend(window.query_tree().children)
        except Exception:
            continue
        for role, tokens in aliases.items():
            if any(token in title for token in tokens):
                try:
                    geometry = window.get_geometry()
                    score = int(geometry.width) * int(geometry.height)
                except Exception:
                    score = 0
                if score > scores.get(role, -1):
                    result[role] = window
                    scores[role] = score
    return result


def dismiss_small_rerun_notifications(display: Any, protected_window: Any) -> None:
    """Hide the persistent desktop toast without touching the viewer itself."""

    pending = list(display.screen().root.query_tree().children)
    while pending:
        window = pending.pop()
        try:
            title = window_title(window, display).strip().lower()
            geometry = window.get_geometry()
            pending.extend(window.query_tree().children)
        except Exception:
            continue
        if window.id == protected_window.id:
            continue
        if title == "rerun" and int(geometry.height) < 300:
            try:
                window.unmap()
            except Exception:
                pass


def arrange_windows(timeout_sec: float) -> tuple[int, int]:
    from Xlib import X, display as xdisplay, protocol

    display = xdisplay.Display()
    screen = display.screen()
    width, height = int(screen.width_in_pixels), int(screen.height_in_pixels)
    deadline = time.monotonic() + timeout_sec
    found: dict[str, Any] = {}
    while time.monotonic() < deadline:
        found = find_role_windows(display)
        if len(found) == 3:
            break
        time.sleep(0.2)
    if len(found) != 3:
        display.close()
        raise RuntimeError(f"could not find windows for roles: {sorted({'source', 'rerun', 'twin'} - set(found))}")
    top = 28
    usable_height = max(480, height - top)
    widths = [width // 3, width // 3, width - 2 * (width // 3)]

    def move_resize(window: Any, x: int, role_width: int) -> None:
        # Remove fullscreen/maximized state before resizing. Without this,
        # GNOME may accept the geometry event but keep a maximized editor above
        # all three demo windows, yielding a formally valid but useless capture.
        state_message = display.intern_atom("_NET_WM_STATE")
        for first, second in (
            (
                display.intern_atom("_NET_WM_STATE_MAXIMIZED_VERT"),
                display.intern_atom("_NET_WM_STATE_MAXIMIZED_HORZ"),
            ),
            (display.intern_atom("_NET_WM_STATE_FULLSCREEN"), 0),
            (display.intern_atom("_NET_WM_STATE_HIDDEN"), 0),
        ):
            state_event = protocol.event.ClientMessage(
                window=window,
                client_type=state_message,
                data=(32, [0, first, second, 1, 0]),
            )
            display.screen().root.send_event(
                state_event,
                event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask,
            )
        message_type = display.intern_atom("_NET_MOVERESIZE_WINDOW")
        flags = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)
        event = protocol.event.ClientMessage(
            window=window,
            client_type=message_type,
            data=(32, [flags, x, top, role_width, usable_height]),
        )
        display.screen().root.send_event(
            event, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask
        )
        window.map()

    move_resize(found["source"], 0, widths[0])
    move_resize(found["rerun"], widths[0], widths[1])
    move_resize(found["twin"], widths[0] + widths[1], widths[2])
    display.sync()
    time.sleep(0.5)
    for role in ("source", "rerun", "twin"):
        try:
            found[role].configure(stack_mode=X.Above)
        except Exception:
            pass
    display.sync()
    time.sleep(0.5)
    dismiss_small_rerun_notifications(display, found["rerun"])
    display.sync()
    try:
        from Xlib import XK
        from Xlib.ext import xtest

        escape = display.keysym_to_keycode(XK.string_to_keysym("Escape"))
        xtest.fake_input(display, X.KeyPress, escape)
        xtest.fake_input(display, X.KeyRelease, escape)
        display.sync()
    except Exception as exc:
        print(f"[triple-view] warning: desktop overlay dismissal failed: {exc}", flush=True)
    display.close()
    return width, height


def screen_size() -> tuple[int, int]:
    from Xlib import display as xdisplay

    display = xdisplay.Display()
    screen = display.screen()
    value = int(screen.width_in_pixels), int(screen.height_in_pixels)
    display.close()
    return value


def start_recorder(output: Path, log_path: Path, framerate: int) -> ManagedProcess:
    display = os.environ.get("DISPLAY")
    ffmpeg = shutil.which("ffmpeg")
    if not display or not ffmpeg:
        raise RuntimeError("recording requires DISPLAY and ffmpeg")
    width, height = screen_size()
    encoders = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    ).stdout
    command = [
        ffmpeg,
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
        f"{width}x{height}",
        "-i",
        f"{display}+0,0",
    ]
    if "h264_nvenc" in encoders:
        command += ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-rc", "vbr", "-cq", "25", "-b:v", "0"]
    else:
        command += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-n", str(output)]
    return start_process("screen recorder", command, log_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--foundationpose-root", type=Path, default=DEFAULT_FOUNDATIONPOSE_ROOT)
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--registration-iterations", type=int, default=4)
    parser.add_argument("--tracking-iterations", type=int, default=2)
    parser.add_argument("--pre-sequence-hold-sec", type=float, default=8.0)
    parser.add_argument("--post-hold-sec", type=float, default=3.0)
    parser.add_argument("--viewer-render-hz", type=float, default=30.0)
    parser.add_argument("--record-framerate", type=int, default=20)
    parser.add_argument("--no-record-video", action="store_true")
    parser.add_argument("--no-arrange-windows", action="store_true")
    parser.add_argument("--startup-timeout-sec", type=float, default=240.0)
    parser.add_argument("--base-port", type=int, default=4470)
    parser.add_argument("--rerun-port", type=int, default=9879)
    args = parser.parse_args()
    if args.rate_hz <= 0.0 or args.rate_hz > 30.0:
        parser.error("--rate-hz must be within (0, 30]")
    if args.record_framerate <= 0 or args.record_framerate > 60:
        parser.error("--record-framerate must be within [1, 60]")
    if args.pre_sequence_hold_sec < 5.0:
        parser.error("--pre-sequence-hold-sec must be at least 5 seconds")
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
        ROOT / "debug" / f"foundationpose_triple_view_demo_{timestamp}"
        if args.output_dir is None
        else args.output_dir.expanduser().resolve()
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    assets = output / "assets"
    create_registration_meshes(assets)

    conda = shutil.which("conda")
    rerun_exe = Path(sys.executable).with_name("rerun")
    if conda is None or not rerun_exe.is_file():
        raise RuntimeError("launch from the dream conda environment with rerun installed")
    frame_port, gt_port, estimate_port, ack_port, health_port = [args.base_port + i for i in range(5)]
    required_ports = [frame_port, gt_port, estimate_port, ack_port, health_port, args.rerun_port]
    occupied = [port for port in required_ports if port_is_open(port)]
    if occupied:
        raise RuntimeError(f"required ports already in use: {occupied}")

    endpoints = {
        "frame": f"tcp://127.0.0.1:{frame_port}",
        "ground_truth": f"tcp://127.0.0.1:{gt_port}",
        "estimate": f"tcp://127.0.0.1:{estimate_port}",
        "ack": f"tcp://127.0.0.1:{ack_port}",
        "health": f"tcp://127.0.0.1:{health_port}",
    }
    environment = dict(os.environ)
    environment["OMNI_KIT_ACCEPT_EULA"] = "YES"
    dream_environment = conda_environment(conda, "dream", environment)
    isaac_environment = conda_environment(conda, "isaacsim51", environment)
    fp_environment = conda_environment(conda, "foundationpose", environment)
    fp_environment["CUDA_HOME"] = "/usr/local/cuda-12.1"
    fp_environment["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.1/lib64" + (
        ":" + fp_environment["LD_LIBRARY_PATH"] if fp_environment.get("LD_LIBRARY_PATH") else ""
    )
    dream_python = str(Path(dream_environment["CONDA_PREFIX"]) / "bin/python")
    isaac_python = str(Path(isaac_environment["CONDA_PREFIX"]) / "bin/python")
    foundationpose_python = str(Path(fp_environment["CONDA_PREFIX"]) / "bin/python")
    source_appdata = Path("/home/dream/.cache/dream_pose_validation/omnigibson_source_appdata")
    source_appdata.mkdir(parents=True, exist_ok=True)
    shared_global_appdata = Path("/home/dream/BEHAVIOR-1K/OmniGibson/appdata/global")
    if not shared_global_appdata.is_dir():
        raise FileNotFoundError(shared_global_appdata)
    source_global = source_appdata / "global"
    if not source_global.exists():
        source_global.symlink_to(shared_global_appdata, target_is_directory=True)
    source_environment = dict(isaac_environment)
    source_environment["OMNIGIBSON_APPDATA_PATH"] = str(source_appdata)
    processes: list[ManagedProcess] = []
    recorder: ManagedProcess | None = None
    layout_applied = False
    health: dict[str, Any] | None = None
    video = output / "foundationpose_omnigibson_rerun_triple_view.mp4"
    started = time.monotonic()
    try:
        inhibitor_exe = shutil.which("gnome-session-inhibit")
        if inhibitor_exe is not None:
            inhibitor = start_process(
                "desktop idle inhibitor",
                [
                    inhibitor_exe,
                    "--app-id",
                    "dream.foundationpose.validation",
                    "--reason",
                    "Recording the operator-requested three-window validation",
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
            [str(rerun_exe), "--port", str(args.rerun_port), "--memory-limit", "2GB", "--hide-welcome-screen", "--expect-data-soon", "--window-size", "640x900"],
            output / "rerun_viewer.log",
            env=dream_environment,
        )
        processes.append(viewer)
        wait_for_port(viewer, args.rerun_port, 30.0)

        pose = start_process(
            "FoundationPose service",
            [foundationpose_python, str(ROOT / "tools/run_foundationpose_rgbd_validation_service.py"), "--foundationpose-root", str(fp_root), "--asset-dir", str(assets), "--frame-subscribe-endpoint", endpoints["frame"], "--estimate-bind-endpoint", endpoints["estimate"], "--health-bind-endpoint", endpoints["health"], "--registration-iterations", str(args.registration_iterations), "--tracking-iterations", str(args.tracking_iterations), "--output-dir", str(output / "pose")],
            output / "foundationpose.log",
            env=fp_environment,
        )
        processes.append(pose)
        health = wait_for_pose_health(pose, endpoints["health"], args.startup_timeout_sec)
        print(f"[triple-view] FoundationPose ready on {health['gpu']}", flush=True)

        twin = start_process(
            "OmniGibson estimated-pose twin",
            [isaac_python, str(ROOT / "tools/run_pose_validation_omnigibson_twin.py"), "--estimate-subscribe-endpoint", endpoints["estimate"], "--ack-bind-endpoint", endpoints["ack"], "--viewer-render-hz", str(args.viewer_render_hz), "--post-eos-hold-sec", str(args.post_hold_sec), "--output-dir", str(output / "twin")],
            output / "omnigibson_twin.log",
            env=isaac_environment,
        )
        processes.append(twin)
        wait_for_port(twin, ack_port, args.startup_timeout_sec)

        rerun_bridge = start_process(
            "Rerun estimate visualizer",
            [dream_python, str(ROOT / "tools/run_pose_validation_rerun.py"), "--estimate-subscribe-endpoint", endpoints["estimate"], "--rerun-connect-url", f"rerun+http://127.0.0.1:{args.rerun_port}/proxy", "--post-eos-hold-sec", str(args.post_hold_sec), "--output-dir", str(output / "rerun")],
            output / "rerun_bridge.log",
            env=dream_environment,
        )
        processes.append(rerun_bridge)
        time.sleep(1.0)

        source = start_process(
            "OmniGibson RGB-D source",
            [isaac_python, str(ROOT / "tools/run_pose_validation_rgbd_source.py"), "--frame-bind-endpoint", endpoints["frame"], "--ground-truth-bind-endpoint", endpoints["ground_truth"], "--rate-hz", str(args.rate_hz), "--pre-sequence-hold-sec", str(args.pre_sequence_hold_sec), "--post-hold-sec", str(args.post_hold_sec), "--output-dir", str(output / "source")],
            output / "rgbd_source.log",
            env=source_environment,
        )
        processes.append(source)
        if not args.no_arrange_windows:
            width, height = arrange_windows(min(120.0, args.startup_timeout_sec))
            layout_applied = True
            print(f"[triple-view] tiled source / Rerun / twin on {width}x{height}", flush=True)
        if not args.no_record_video:
            recorder = start_recorder(video, output / "ffmpeg.log", args.record_framerate)
            time.sleep(0.5)

        source_timeout = args.pre_sequence_hold_sec + 3 * 16.0 + 90.0
        source_code = wait_process(source, source_timeout)
        if source_code != 0 and not (output / "source/source_report.json").is_file():
            raise RuntimeError(f"RGB-D source failed ({source_code})\n{tail(source.log_path)}")
        # The source process already includes the requested final hold. Stop
        # capture before its OpenCV window disappears and exposes unrelated
        # desktop windows, then let downstream consumers flush their reports.
        if recorder is not None:
            stop_process(recorder)
            recorder = None
            if not video.is_file() or video.stat().st_size < 1_000_000:
                raise RuntimeError(
                    "recording is missing or nearly static (<1 MB); inspect for a locked desktop"
                )
            print(f"[triple-view] video finalized: {video}", flush=True)
        for item in (pose, rerun_bridge, twin):
            code = wait_process(item, 90.0)
            if code != 0:
                raise RuntimeError(f"{item.name} failed ({code})\n{tail(item.log_path)}")
    finally:
        if recorder is not None:
            stop_process(recorder)
        for item in reversed(processes):
            stop_process(item, timeout_sec=30.0 if "OmniGibson" in item.name else 15.0)

    evaluation = output / "evaluation.json"
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/evaluate_foundationpose_sim_twin_run.py"), "--ground-truth", str(output / "source/ground_truth.jsonl"), "--estimates", str(output / "pose/estimates.jsonl"), "--twin-acks", str(output / "twin/acks.jsonl"), "--asset-dir", str(assets), "--source-report", str(output / "source/source_report.json"), "--output", str(evaluation)],
        cwd=ROOT,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("offline evaluation failed")
    measured = json.loads(evaluation.read_text(encoding="utf-8"))
    summary = {
        "schema_version": "dream/foundationpose-triple-view-demo/v1",
        "scope": "OmniGibson synthetic RGB-D with real NVlabs FoundationPose inference",
        "output_dir": str(output),
        "elapsed_wall_sec": time.monotonic() - started,
        "layout_applied": layout_applied,
        "video": None if args.no_record_video else str(video),
        "video_exists": video.is_file() if not args.no_record_video else False,
        "foundationpose_health": health,
        "measured_evaluation": measured,
        "ground_truth_consumed_by_estimator": False,
        "ground_truth_consumed_by_twin": False,
        "oracle_mask_scope": "pose-only validation",
        "real_g1_claim": False,
        "production_deployment_claim": False,
    }
    (output / "triple_view_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
