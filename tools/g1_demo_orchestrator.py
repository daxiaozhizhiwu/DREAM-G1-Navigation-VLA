#!/usr/bin/env python3
"""Automate DREAM mapping control and serialized navigation handoff dispatch.

FQPlanner can use this service as its unchanged ``nav_url``: ``POST /nav`` is
accepted as the highest-priority brain command.  DREAM inspection/frontier
handoffs are discovered in the background and only dispatched while no brain
command owns the navigation channel.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.automation import NavigationArbiter, TERMINAL_STATUSES  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="Current DREAM mapping run directory.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--navigation-url", default="", help="Navigation-group service root, for example http://HOST:5102.")
    parser.add_argument("--navigation-path", default="/nav")
    parser.add_argument("--navigation-cancel-path", default="", help="Optional safe-preemption endpoint, for example /cancel.")
    parser.add_argument("--navigation-timeout-sec", type=float, default=30.0)
    parser.add_argument("--brain-lease-sec", type=float, default=30.0)
    parser.add_argument("--poll-sec", type=float, default=0.5)
    parser.add_argument("--dry-run-navigation", action="store_true", help="Record dispatches but do not contact a robot.")
    parser.add_argument("--mapping-command-file", default="", help="Executable shell script launched by POST /v1/mapping/start.")
    parser.add_argument("--mapping-log", default="", help="Defaults to OUT/orchestrated_mapping.log.")
    parser.add_argument("--control-dir", default="/tmp/g1_dream_control")
    parser.add_argument("--access-log", action="store_true")
    return parser.parse_args()


def _json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if length <= 0:
        return {}
    payload = json.loads(handler.rfile.read(length).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("JSON object required")
    return payload


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> tuple[int, Any]:
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
            try:
                result = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                result = {"raw_response": body.decode("utf-8", errors="replace")}
            return int(response.status), result
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"navigation HTTP {exc.code}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"navigation connection failed: {exc.reason}") from exc


class MappingController:
    def __init__(self, command_file: str, log_path: Path, control_dir: Path):
        self.command_file = Path(command_file).expanduser().resolve() if command_file else None
        self.log_path = log_path
        self.control_dir = control_dir
        self.process: subprocess.Popen[bytes] | None = None
        self._log_handle = None
        self._lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self.process is not None and self.process.poll() is None
            return {
                "configured": self.command_file is not None,
                "running": running,
                "pid": self.process.pid if running else None,
                "returncode": None if self.process is None or running else self.process.returncode,
                "command_file": str(self.command_file) if self.command_file else None,
                "log": str(self.log_path),
            }

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self.process is not None and self.process.poll() is None:
                return self.status_unlocked()
            if self.command_file is None:
                raise ValueError("--mapping-command-file is not configured")
            if not self.command_file.is_file():
                raise FileNotFoundError(self.command_file)
            self.control_dir.mkdir(parents=True, exist_ok=True)
            for name in ("STOP", "PAUSE", "RESUME"):
                path = self.control_dir / name
                if path.exists():
                    path.unlink()
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_handle = self.log_path.open("ab", buffering=0)
            self.process = subprocess.Popen(
                ["bash", str(self.command_file)],
                cwd=str(ROOT),
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            return self.status_unlocked()

    def status_unlocked(self) -> dict[str, Any]:
        running = self.process is not None and self.process.poll() is None
        return {
            "configured": self.command_file is not None,
            "running": running,
            "pid": self.process.pid if running else None,
            "returncode": None if self.process is None or running else self.process.returncode,
            "command_file": str(self.command_file) if self.command_file else None,
            "log": str(self.log_path),
        }

    def stop(self) -> dict[str, Any]:
        self.control_dir.mkdir(parents=True, exist_ok=True)
        (self.control_dir / "STOP").write_text(f"orchestrator {time.time()}\n", encoding="utf-8")
        return self.status()


class DemoOrchestrator:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        state_dir = self.output_dir / "navigation_automation"
        self.arbiter = NavigationArbiter(state_dir / "state.json", brain_lease_sec=args.brain_lease_sec)
        mapping_log = Path(args.mapping_log).expanduser().resolve() if args.mapping_log else self.output_dir / "orchestrated_mapping.log"
        self.mapping = MappingController(args.mapping_command_file, mapping_log, Path(args.control_dir).expanduser().resolve())
        self.stop_event = threading.Event()
        self._last_manifest_signature = ""
        self._dispatch_thread: threading.Thread | None = None
        self._loop_thread = threading.Thread(target=self._loop, name="g1_demo_orchestrator", daemon=True)

    def start(self) -> None:
        self._loop_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self._loop_thread.join(timeout=2.0)

    def status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mapping": self.mapping.status(),
            "navigation": self.arbiter.snapshot(),
            "dry_run_navigation": bool(self.args.dry_run_navigation),
            "navigation_url": self.args.navigation_url or None,
            "latest_handoff": str(self.output_dir / "navigation_handoff" / "live" / "latest.json"),
        }

    def enqueue_brain(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = self.arbiter.enqueue_brain(payload)
        if result.preemption_required:
            self._preempt_for_higher_priority("brain_priority")
        return {
            "ok": True,
            "accepted": True,
            "command_id": result.command["command_id"],
            "status": "PREEMPTION_PENDING" if result.preemption_required else "QUEUED",
            "priority": result.command["priority"],
        }

    def _preempt_for_higher_priority(self, reason: str) -> None:
        active = self.arbiter.request_preemption()
        if active is None:
            return
        if self.args.dry_run_navigation:
            self.arbiter.force_cancel_active(f"dry-run preemption: {reason}")
            return
        if not self.args.navigation_cancel_path:
            return
        try:
            url = self.args.navigation_url.rstrip("/") + "/" + self.args.navigation_cancel_path.lstrip("/")
            _post_json(
                url,
                {"task_id": active.get("task_id"), "command_id": active.get("command_id"), "reason": reason},
                min(5.0, float(self.args.navigation_timeout_sec)),
            )
            self.arbiter.force_cancel_active(f"navigation cancel acknowledged: {reason}")
        except Exception as exc:
            print(f"[orchestrator] safe preemption failed; brain command remains queued: {exc}", flush=True)

    def _discover_handoff(self) -> None:
        latest = self.output_dir / "navigation_handoff" / "live" / "latest.json"
        try:
            stat = latest.stat()
            signature = f"{stat.st_mtime_ns}:{stat.st_size}"
            if signature == self._last_manifest_signature:
                return
            result = self.arbiter.enqueue_handoff(latest)
            self._last_manifest_signature = signature
            if result.inserted:
                print(f"[orchestrator] queued DREAM {result.command['source']} goal {result.command['command_id']}", flush=True)
                if result.preemption_required:
                    self._preempt_for_higher_priority(
                        f"{result.command['source']}_priority_{result.command['priority']}"
                    )
        except FileNotFoundError:
            return
        except Exception as exc:
            print(f"[orchestrator] ignored invalid handoff: {exc!r}", flush=True)

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            self._discover_handoff()
            if self._dispatch_thread is None or not self._dispatch_thread.is_alive():
                command = self.arbiter.next_for_dispatch()
                if command is not None:
                    self._dispatch_thread = threading.Thread(
                        target=self._dispatch,
                        args=(command,),
                        name=f"navigation_{command['command_id']}",
                        daemon=True,
                    )
                    self._dispatch_thread.start()
            self.stop_event.wait(max(0.1, float(self.args.poll_sec)))

    def _dispatch(self, command: dict[str, Any]) -> None:
        command_id = str(command["command_id"])
        payload = {
            "x": float(command["goal_xyt"][0]),
            "y": float(command["goal_xyt"][1]),
            "target_yaw": float(command["goal_xyt"][2]),
            "frame_id": str(command.get("frame_id") or "map"),
            "map_session_id": str(command.get("map_session_id") or ""),
            "task_id": command.get("task_id"),
            "revision": command.get("revision"),
            "command_id": command_id,
            "source": command.get("source"),
        }
        if self.args.dry_run_navigation:
            self.arbiter.mark_active(command_id, response={"dry_run": True, "payload": payload})
            print(f"[orchestrator] dry-run ACTIVE {command_id}: {payload}", flush=True)
            return
        if not self.args.navigation_url:
            self.arbiter.finish({"command_id": command_id, "status": "REJECTED", "message": "navigation URL is not configured"})
            return
        url = self.args.navigation_url.rstrip("/") + "/" + self.args.navigation_path.lstrip("/")
        try:
            _status_code, response = _post_json(url, payload, float(self.args.navigation_timeout_sec))
            status = str(response.get("status") or "ACTIVE").upper() if isinstance(response, dict) else "ACTIVE"
            if status in TERMINAL_STATUSES:
                self.arbiter.finish({"command_id": command_id, **response, "status": status})
            else:
                self.arbiter.mark_active(command_id, response=response)
        except Exception as exc:
            self.arbiter.finish({"command_id": command_id, "status": "REJECTED", "message": repr(exc)})
            print(f"[orchestrator] navigation dispatch failed: {exc!r}", flush=True)


def make_handler(app: DemoOrchestrator, access_log: bool) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "G1DREAMOrchestrator/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            if access_log:
                super().log_message(fmt, *args)

        def send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/health", "/v1/status"}:
                self.send_json(HTTPStatus.OK, app.status())
                return
            self.send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = _json_body(self)
                if self.path == "/nav":
                    self.send_json(HTTPStatus.ACCEPTED, app.enqueue_brain(payload))
                elif self.path == "/v1/navigation/result":
                    self.send_json(HTTPStatus.OK, {"ok": True, "result": app.arbiter.finish(payload)})
                elif self.path == "/v1/navigation/release":
                    app.arbiter.release_brain_override()
                    self.send_json(HTTPStatus.OK, {"ok": True})
                elif self.path == "/v1/mapping/start":
                    self.send_json(HTTPStatus.ACCEPTED, {"ok": True, "mapping": app.mapping.start()})
                elif self.path == "/v1/mapping/stop":
                    self.send_json(HTTPStatus.ACCEPTED, {"ok": True, "mapping": app.mapping.stop()})
                else:
                    self.send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self.send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except FileNotFoundError as exc:
                self.send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": repr(exc)})

    return Handler


def main() -> None:
    args = parse_args()
    app = DemoOrchestrator(args)
    app.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app, args.access_log))
    print(f"[orchestrator] listening on http://{args.host}:{args.port}", flush=True)
    print(f"[orchestrator] FQPlanner nav_url should point here; upstream navigation={args.navigation_url or 'not configured'}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        app.stop()


if __name__ == "__main__":
    main()
