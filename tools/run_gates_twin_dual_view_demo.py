#!/usr/bin/env python3
"""Launch the Gates OmniGibson and Rerun twin views as one managed demo."""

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


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.gates_demo import SyntheticGatesScenario  # noqa: E402


EXPERIMENT = (
    ROOT
    / "simulated experiments"
    / "gates_bedroom"
    / "gates_bedroom_ours_seed007_aaai27_frozen_v11_600cap_full_vlm"
)
SCENE_GRAPH = EXPERIMENT / "03_scene_graph/scene_graph.json"
ASSET_CATALOG = ROOT / "configs/twin/gates_bedroom_dataset_assets.json"
CALIBRATION = ROOT / "configs/twin/gates_bedroom_sim_world_identity.synthetic.json"
SCENARIO = ROOT / "configs/twin/gates_bedroom_synthetic_motion_demo.json"


@dataclass
class ManagedProcess:
    name: str
    process: subprocess.Popen[Any]
    log_stream: IO[str]
    log_path: Path


def _port_is_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.15)
        return probe.connect_ex(("127.0.0.1", int(port))) == 0


def _tail(path: Path, lines: int = 30) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def _start_process(
    name: str,
    command: Sequence[str],
    log_path: Path,
    *,
    env: dict[str, str] | None = None,
) -> ManagedProcess:
    log_stream = log_path.open("x", encoding="utf-8")
    process = subprocess.Popen(
        list(command),
        cwd=ROOT,
        env=env,
        stdout=log_stream,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    print(f"[dual-view] started {name}: pid={process.pid} log={log_path}", flush=True)
    return ManagedProcess(name, process, log_stream, log_path)


def _wait_for_port(item: ManagedProcess, port: int, timeout_sec: float) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if item.process.poll() is not None:
            raise RuntimeError(
                f"{item.name} exited with {item.process.returncode}\n{_tail(item.log_path)}"
            )
        if _port_is_open(port):
            return
        time.sleep(0.2)
    raise TimeoutError(f"timed out waiting for {item.name} on port {port}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def _wait_for_mesh_bootstrap(
    live: ManagedProcess,
    ack_path: Path,
    *,
    expected_objects: int,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if live.process.poll() is not None:
            raise RuntimeError(
                f"{live.name} exited with {live.process.returncode}\n{_tail(live.log_path)}"
            )
        records = _read_jsonl(ack_path)
        if len(records) >= expected_objects:
            bootstrap = records[:expected_objects]
            invalid = [
                item
                for item in bootstrap
                if item.get("status") != "APPLIED"
                or item.get("readback", {}).get("representation") != "dataset_object"
            ]
            if invalid:
                raise RuntimeError(f"DatasetObject bootstrap failed: {invalid[0]}")
            return bootstrap
        time.sleep(0.2)
    raise TimeoutError(
        f"timed out waiting for {expected_objects} DatasetObject ACKs at {ack_path}"
    )


def _wait_for_live_stream(
    live: ManagedProcess,
    *,
    state_path: Path,
    ack_path: Path,
    expected_states: int,
    bootstrap_commands: int,
    timeout_sec: float,
) -> None:
    deadline = time.monotonic() + timeout_sec
    expected_acks = expected_states + bootstrap_commands
    while time.monotonic() < deadline:
        if live.process.poll() is not None:
            raise RuntimeError(
                f"{live.name} exited with {live.process.returncode}\n{_tail(live.log_path)}"
            )
        states = _read_jsonl(state_path)
        acks = _read_jsonl(ack_path)
        if len(states) >= expected_states and len(acks) >= expected_acks:
            return
        time.sleep(0.2)
    raise TimeoutError(
        "live twin did not drain the published stream before recording timeout: "
        f"expected states/acks={expected_states}/{expected_acks}"
    )


def _window_title(window: Any, display: Any) -> str:
    title = window.get_wm_name()
    if title:
        return str(title)
    atom = display.intern_atom("_NET_WM_NAME")
    utf8 = display.intern_atom("UTF8_STRING")
    prop = window.get_full_property(atom, utf8)
    if prop is None:
        return ""
    value = prop.value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _find_windows(display: Any, tokens: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    pending = list(display.screen().root.query_tree().children)
    while pending:
        window = pending.pop()
        try:
            title = _window_title(window, display)
            pending.extend(window.query_tree().children)
        except Exception:
            continue
        lower = title.lower()
        for token in tokens:
            if token.lower() in lower and token not in result:
                result[token] = window
    return result


def _arrange_windows(timeout_sec: float) -> tuple[int, int]:
    from Xlib import X, display as xdisplay, protocol

    display = xdisplay.Display()
    screen = display.screen()
    width = int(screen.width_in_pixels)
    height = int(screen.height_in_pixels)
    deadline = time.monotonic() + timeout_sec
    found: dict[str, Any] = {}
    while time.monotonic() < deadline:
        found = _find_windows(display, ("OmniGibson", "Rerun Viewer"))
        if len(found) == 2:
            break
        time.sleep(0.25)
    if len(found) != 2:
        missing = sorted({"OmniGibson", "Rerun Viewer"} - set(found))
        raise RuntimeError(f"could not find windows for automatic layout: {missing}")
    top = 28
    usable_height = max(480, height - top)
    og_width = int(round(width * 0.66))

    def move_resize(window: Any, x: int, y: int, window_width: int) -> None:
        message_type = display.intern_atom("_NET_MOVERESIZE_WINDOW")
        flags = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)
        event = protocol.event.ClientMessage(
            window=window,
            client_type=message_type,
            data=(32, [flags, x, y, window_width, usable_height]),
        )
        display.screen().root.send_event(
            event,
            event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask,
        )

    move_resize(found["OmniGibson"], 0, top, og_width)
    move_resize(found["Rerun Viewer"], og_width, top, width - og_width)
    display.sync()
    time.sleep(0.5)
    try:
        from Xlib import XK
        from Xlib.ext import xtest

        escape = display.keysym_to_keycode(XK.string_to_keysym("Escape"))
        xtest.fake_input(display, X.KeyPress, escape)
        xtest.fake_input(display, X.KeyRelease, escape)
        display.sync()
    except Exception as exc:
        print(f"[dual-view] warning: could not dismiss desktop overlay: {exc}", flush=True)
    display.close()
    return width, height


def _screen_size() -> tuple[int, int]:
    from Xlib import display as xdisplay

    display = xdisplay.Display()
    screen = display.screen()
    result = int(screen.width_in_pixels), int(screen.height_in_pixels)
    display.close()
    return result


def _ffmpeg_has_nvenc(ffmpeg: str) -> bool:
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return "h264_nvenc" in result.stdout


def _start_recorder(
    output: Path,
    log_path: Path,
    *,
    framerate: int,
) -> ManagedProcess:
    display = os.environ.get("DISPLAY")
    if not display:
        raise RuntimeError("--record-video requires DISPLAY")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("--record-video requires ffmpeg")
    width, height = _screen_size()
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
    if _ffmpeg_has_nvenc(ffmpeg):
        command.extend(
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-tune",
                "ll",
                "-rc",
                "vbr",
                "-cq",
                "25",
                "-b:v",
                "0",
            ]
        )
    else:
        command.extend(["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"])
    command.extend(["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-n", str(output)])
    return _start_process("screen recorder", command, log_path)


def _stop_process(item: ManagedProcess, timeout_sec: float = 20.0) -> None:
    if item.process.poll() is None:
        try:
            shutdown_signal = (
                signal.SIGTERM if item.name == "Rerun viewer" else signal.SIGINT
            )
            os.killpg(item.process.pid, shutdown_signal)
            item.process.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            os.killpg(item.process.pid, signal.SIGTERM)
            try:
                item.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                os.killpg(item.process.pid, signal.SIGKILL)
                item.process.wait(timeout=5.0)
    item.log_stream.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scenario", type=Path, default=SCENARIO)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--viewer-render-hz", type=float, default=30.0)
    parser.add_argument("--viewer-width", type=int, default=960)
    parser.add_argument("--viewer-height", type=int, default=540)
    parser.add_argument("--rerun-port", type=int, default=9878)
    parser.add_argument("--twin-port", type=int, default=4450)
    parser.add_argument("--state-port", type=int, default=4463)
    parser.add_argument("--startup-timeout-sec", type=float, default=240.0)
    parser.add_argument("--pre-demo-hold-sec", type=float, default=12.0)
    parser.add_argument("--post-demo-hold-sec", type=float, default=3.0)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--record-framerate", type=int, default=20)
    parser.add_argument("--keep-open", action="store_true")
    parser.add_argument("--no-arrange-windows", action="store_true")
    args = parser.parse_args()
    if args.time_scale <= 0.0:
        parser.error("--time-scale must be positive")
    if args.viewer_render_hz <= 0.0 or args.viewer_render_hz > 120.0:
        parser.error("--viewer-render-hz must be within (0, 120]")
    if args.record_framerate <= 0 or args.record_framerate > 60:
        parser.error("--record-framerate must be within [1, 60]")
    for name in ("startup_timeout_sec", "pre_demo_hold_sec", "post_demo_hold_sec"):
        if getattr(args, name) < 0.0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    return args


def main() -> int:
    args = parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError(
            "This launcher never accepts NVIDIA EULA for the operator. After reviewing "
            "and accepting it, launch with OMNI_KIT_ACCEPT_EULA=YES."
        )
    scenario = SyntheticGatesScenario.load(args.scenario)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        ROOT / "debug" / f"gates_dual_view_demo_{timestamp}"
        if args.output_dir is None
        else args.output_dir.expanduser().resolve()
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to reuse non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    ports = [4401, 4402, 4403, 4404, args.twin_port, args.state_port, args.rerun_port]
    occupied = [port for port in ports if _port_is_open(port)]
    if occupied:
        raise RuntimeError(f"required localhost ports are already in use: {occupied}")
    conda = shutil.which("conda")
    rerun_exe = shutil.which("rerun")
    if conda is None or rerun_exe is None:
        raise RuntimeError("run this launcher from the dream environment with conda and rerun available")

    processes: list[ManagedProcess] = []
    recorder: ManagedProcess | None = None
    publisher: ManagedProcess | None = None
    window_layout_applied = False
    interrupted = {"value": False}

    def request_stop(_signum: int, _frame: Any) -> None:
        interrupted["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    started = time.monotonic()
    try:
        rerun = _start_process(
            "Rerun viewer",
            [
                rerun_exe,
                "--port",
                str(args.rerun_port),
                "--memory-limit",
                "2GB",
                "--hide-welcome-screen",
                "--expect-data-soon",
                "--window-size",
                "900x900",
            ],
            output_dir / "rerun.log",
        )
        processes.append(rerun)
        _wait_for_port(rerun, args.rerun_port, 30.0)

        og_server = _start_process(
            "OmniGibson server",
            [
                conda,
                "run",
                "--no-capture-output",
                "-n",
                "isaacsim51",
                "python",
                str(ROOT / "tools/simulated_omnigibson_zmq_server.py"),
                "--scene",
                "gates_bedroom",
                "--robot-model",
                "fetch",
                "--quick-load",
                "--local-only",
                "--twin-port",
                str(args.twin_port),
                "--twin-asset-catalog",
                str(ASSET_CATALOG),
                "--twin-asset-mode",
                "dataset_required",
                "--viewer-render-hz",
                str(args.viewer_render_hz),
                "--main-loop-sleep-sec",
                "0.002",
                "--viewer-performance-mode",
                "--viewer-hide-robot",
                "--viewer-width",
                str(args.viewer_width),
                "--viewer-height",
                str(args.viewer_height),
                "--viewer-camera-position",
                "0.5",
                "-1.5",
                "2.2",
                "--viewer-camera-target",
                "1.5",
                "1.0",
                "0.5",
                "--viewer-camera-lock",
                "--settle-steps",
                "5",
                "--render-steps",
                "1",
                "--output-dir",
                str(output_dir / "og_server"),
            ],
            output_dir / "omnigibson.log",
            env=dict(os.environ),
        )
        processes.append(og_server)
        _wait_for_port(og_server, args.twin_port, args.startup_timeout_sec)
        print("[dual-view] OmniGibson twin port is ready", flush=True)

        live = _start_process(
            "DREAM live twin",
            [
                sys.executable,
                str(ROOT / "tools/run_live_scene_twin.py"),
                "--mapping-run-dir",
                str(EXPERIMENT / "03_scene_graph"),
                "--initial-scene-graph",
                str(SCENE_GRAPH),
                "--output-dir",
                str(output_dir / "live_twin"),
                "--calibration",
                str(CALIBRATION),
                "--allow-diagnostic-calibration",
                "--sim-endpoint",
                f"tcp://127.0.0.1:{args.twin_port}",
                "--sim-timeout-sec",
                "120",
                "--state-subscribe-endpoint",
                f"tcp://127.0.0.1:{args.state_port}",
                "--poll-sec",
                "0.005",
                "--snapshot-poll-sec",
                "0.5",
                "--metrics-write-sec",
                "0.5",
                "--log-flush-sec",
                "0.1",
                "--state-receive-hwm",
                "10000",
                "--max-state-messages-per-tick",
                "64",
                "--rerun-mode",
                "connect",
                "--rerun-connect-url",
                f"rerun+http://127.0.0.1:{args.rerun_port}/proxy",
            ],
            output_dir / "live_twin.log",
        )
        processes.append(live)
        bootstrap = _wait_for_mesh_bootstrap(
            live,
            output_dir / "live_twin/acks.jsonl",
            expected_objects=8,
            timeout_sec=args.startup_timeout_sec,
        )
        print(
            f"[dual-view] preloaded {len(bootstrap)} DatasetObjects; startup is excluded from recording",
            flush=True,
        )
        if not args.no_arrange_windows:
            try:
                width, height = _arrange_windows(20.0)
                window_layout_applied = True
                print(f"[dual-view] tiled OmniGibson and Rerun on {width}x{height}", flush=True)
            except Exception as exc:
                print(f"[dual-view] warning: automatic window layout failed: {exc}", flush=True)
        time.sleep(args.pre_demo_hold_sec)

        if args.record_video:
            recorder = _start_recorder(
                output_dir / "omnigibson_rerun_dual_view.mp4",
                output_dir / "ffmpeg.log",
                framerate=args.record_framerate,
            )
            time.sleep(0.75)

        publisher = _start_process(
            "synthetic perception publisher",
            [
                sys.executable,
                str(ROOT / "tools/publish_gates_synthetic_twin_motion.py"),
                "--scenario",
                str(args.scenario),
                "--bind-endpoint",
                f"tcp://127.0.0.1:{args.state_port}",
                "--subscriber-warmup-sec",
                "1",
                "--time-scale",
                str(args.time_scale),
                "--output-jsonl",
                str(output_dir / "synthetic_states.jsonl"),
            ],
            output_dir / "publisher.log",
        )
        publisher_timeout = scenario.duration_sec / args.time_scale + 90.0
        publisher_deadline = time.monotonic() + publisher_timeout
        while publisher.process.poll() is None and not interrupted["value"]:
            if time.monotonic() >= publisher_deadline:
                raise TimeoutError("synthetic publisher exceeded expected scenario duration")
            time.sleep(0.2)
        if interrupted["value"]:
            _stop_process(publisher)
            publisher = None
            raise KeyboardInterrupt
        publisher.log_stream.close()
        if publisher.process.returncode != 0:
            raise RuntimeError(f"publisher failed\n{_tail(publisher.log_path)}")
        publisher = None
        published_states = _read_jsonl(output_dir / "synthetic_states.jsonl")
        _wait_for_live_stream(
            live,
            state_path=output_dir / "live_twin/object_states.jsonl",
            ack_path=output_dir / "live_twin/acks.jsonl",
            expected_states=len(published_states),
            bootstrap_commands=len(bootstrap),
            timeout_sec=90.0,
        )
        print(
            f"[dual-view] completed {scenario.scenario_id} "
            f"({scenario.duration_sec:.1f}s timeline, {len(published_states)} states drained)",
            flush=True,
        )
        time.sleep(args.post_demo_hold_sec)
        if recorder is not None:
            _stop_process(recorder)
            print(
                f"[dual-view] video finalized: {output_dir / 'omnigibson_rerun_dual_view.mp4'}",
                flush=True,
            )
            recorder = None
        if args.keep_open:
            print("[dual-view] views remain open; press Ctrl-C to stop", flush=True)
            while not interrupted["value"] and all(
                item.process.poll() is None for item in processes
            ):
                time.sleep(0.2)
    finally:
        if recorder is not None:
            _stop_process(recorder)
        if publisher is not None and publisher.process.poll() is None:
            _stop_process(publisher)
        for item in reversed(processes):
            _stop_process(item, timeout_sec=30.0 if item.name == "OmniGibson server" else 15.0)

    acks = _read_jsonl(output_dir / "live_twin/acks.jsonl")
    runtime_report_path = output_dir / "og_server/runtime_report.json"
    live_report_path = output_dir / "live_twin/run_report.json"
    runtime_report = (
        json.loads(runtime_report_path.read_text(encoding="utf-8"))
        if runtime_report_path.exists()
        else None
    )
    live_report = (
        json.loads(live_report_path.read_text(encoding="utf-8"))
        if live_report_path.exists()
        else None
    )
    summary = {
        "schema_version": "dream/gates-dual-view-demo/v1",
        "scenario_id": scenario.scenario_id,
        "scenario_duration_sec": scenario.duration_sec,
        "scenario_rate_hz": scenario.rate_hz,
        "synthetic_fixture": True,
        "elapsed_wall_sec": time.monotonic() - started,
        "output_dir": str(output_dir),
        "commands": len(acks),
        "applied": sum(item.get("status") == "APPLIED" for item in acks),
        "dataset_object_readbacks": sum(
            item.get("readback", {}).get("representation") == "dataset_object"
            for item in acks
        ),
        "recording_started_after_dataset_bootstrap": True,
        "window_layout_applied": window_layout_applied,
        "viewer_measurement": (
            None if runtime_report is None else runtime_report.get("viewer")
        ),
        "live_metrics": None if live_report is None else live_report.get("metrics"),
        "video": (
            str(output_dir / "omnigibson_rerun_dual_view.mp4")
            if args.record_video
            else None
        ),
        "real_perception_tested": False,
        "performance_claim": False,
    }
    (output_dir / "dual_view_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
