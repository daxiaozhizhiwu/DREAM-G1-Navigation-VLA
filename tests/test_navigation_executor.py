from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.executor import (  # noqa: E402
    NavigationBusyError,
    NavigationExecutor,
    SimulatedNavigationBackend,
)
from tools.s2_nav2_http_adapter import Ros2NavigateToPoseBackend  # noqa: E402


def post_json(url: str, payload: dict) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=3.0) as response:
        return json.loads(response.read().decode("utf-8"))


def get_json(url: str) -> dict:
    with urlopen(url, timeout=3.0) as response:
        return json.loads(response.read().decode("utf-8"))


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class NavigationExecutorTest(unittest.TestCase):
    def test_idempotency_busy_and_completion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            callbacks = []
            executor = NavigationExecutor(
                SimulatedNavigationBackend(delay_sec=0.05),
                Path(temporary) / "state.json",
                result_callback=callbacks.append,
            )
            payload = {
                "x": 1.0,
                "y": 2.0,
                "target_yaw": 0.3,
                "frame_id": "map",
                "map_session_id": "session_executor_01",
                "command_id": "goal_1",
            }
            first = executor.submit(payload)
            self.assertTrue(first["accepted"])
            self.assertEqual("map", executor.snapshot()["active"]["frame_id"])
            self.assertEqual("session_executor_01", executor.snapshot()["active"]["map_session_id"])
            duplicate = executor.submit(payload)
            self.assertTrue(duplicate["duplicate"])
            with self.assertRaises(NavigationBusyError):
                executor.submit({"x": 2, "y": 3, "command_id": "goal_2"})
            deadline = time.time() + 2
            while executor.snapshot().get("active") is not None and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual("SUCCEEDED", executor.snapshot()["history"][-1]["status"])
            self.assertEqual("goal_1", callbacks[-1]["command_id"])
            self.assertEqual("map", callbacks[-1]["frame_id"])
            self.assertEqual("session_executor_01", callbacks[-1]["map_session_id"])
            terminal_duplicate = executor.submit(payload)
            self.assertFalse(terminal_duplicate["accepted"])
            self.assertEqual("SUCCEEDED", terminal_duplicate["status"])

    def test_cancel_reaches_terminal_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executor = NavigationExecutor(
                SimulatedNavigationBackend(delay_sec=2.0),
                Path(temporary) / "state.json",
            )
            executor.submit({"x": 0, "y": 0, "command_id": "cancel_me"})
            result = executor.cancel({"command_id": "cancel_me", "reason": "test"})
            self.assertTrue(result["accepted"])
            deadline = time.time() + 2
            while executor.snapshot().get("active") is not None and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual("CANCELED", executor.snapshot()["history"][-1]["status"])

    def test_restart_marks_unfinished_goal_aborted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = Path(temporary) / "state.json"
            state.write_text(
                json.dumps({"active": {"command_id": "old", "status": "ACTIVE"}, "history": []}),
                encoding="utf-8",
            )
            executor = NavigationExecutor(SimulatedNavigationBackend(), state)
            snapshot = executor.snapshot()
            self.assertIsNone(snapshot["active"])
            self.assertEqual("ABORTED", snapshot["history"][-1]["status"])

    def test_default_goal_frame_is_map_and_session_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executor = NavigationExecutor(
                SimulatedNavigationBackend(delay_sec=2.0),
                Path(temporary) / "state.json",
            )
            executor.submit(
                {
                    "x": 0.0,
                    "y": 0.0,
                    "command_id": "legacy_without_frame",
                    "map_session_id": "session_default_frame",
                }
            )
            active = executor.snapshot()["active"]
            self.assertEqual("map", active["frame_id"])
            self.assertEqual("session_default_frame", active["map_session_id"])
            executor.cancel({"command_id": "legacy_without_frame"})
            deadline = time.time() + 2
            while executor.snapshot().get("active") is not None and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual("CANCELED", executor.snapshot()["history"][-1]["status"])


class Ros2BackendShutdownTest(unittest.TestCase):
    def test_real_backend_is_fail_closed_without_explicit_safety_gates(self) -> None:
        class FakeClient:
            @staticmethod
            def wait_for_server(timeout_sec: float) -> bool:
                self.assertEqual(0.25, timeout_sec)
                return True

        backend = object.__new__(Ros2NavigateToPoseBackend)
        backend.client = FakeClient()
        backend._server_timeout_sec = 2.0
        backend._motion_authorized = False
        backend._collision_chain_validated = False
        backend._expected_map_session_id = ""
        backend._expected_frame_id = "map"
        backend._base_frame = "base_link"
        backend._map_topic = "/map"
        backend._readiness_lock = threading.Lock()
        backend._lock = threading.RLock()
        backend._map_received = True
        backend._map_contract_valid = True
        backend._map_frame_id = "map"
        backend._map_received_wall = 1.0
        backend._tf_readiness = lambda: {
            "tf_available": True,
            "tf_fresh": True,
            "tf_age_sec": 0.01,
        }
        backend._lifecycle_readiness = lambda _timeout: {
            "lifecycle_active": True,
            "lifecycle_states": {"controller_server": "active"},
        }

        readiness = backend.readiness(0.25)
        self.assertFalse(readiness["ok"])
        self.assertTrue(readiness["navigator_available"])
        self.assertFalse(readiness["motion_authorized"])
        self.assertFalse(readiness["collision_chain_validated"])
        self.assertFalse(readiness["map_session_frozen"])

    def test_real_backend_readiness_requires_all_frozen_gates(self) -> None:
        class FakeClient:
            @staticmethod
            def wait_for_server(timeout_sec: float) -> bool:
                return True

        backend = object.__new__(Ros2NavigateToPoseBackend)
        backend.client = FakeClient()
        backend._server_timeout_sec = 2.0
        backend._motion_authorized = True
        backend._collision_chain_validated = True
        backend._expected_map_session_id = "s2_test_session"
        backend._expected_frame_id = "map"
        backend._base_frame = "base_link"
        backend._map_topic = "/map"
        backend._readiness_lock = threading.Lock()
        backend._lock = threading.RLock()
        backend._map_received = True
        backend._map_contract_valid = True
        backend._map_frame_id = "map"
        backend._map_received_wall = 1.0
        backend._tf_readiness = lambda: {
            "tf_available": True,
            "tf_fresh": True,
            "tf_age_sec": 0.01,
        }
        backend._lifecycle_readiness = lambda _timeout: {
            "lifecycle_active": True,
            "lifecycle_states": {"controller_server": "active"},
        }

        readiness = backend.readiness(0.0)
        self.assertTrue(readiness["ok"])
        self.assertEqual("s2_test_session", readiness["expected_map_session_id"])
        self.assertEqual("map", readiness["expected_frame_id"])

    def test_spin_ignores_expected_context_shutdown(self) -> None:
        class ExpectedShutdown(Exception):
            pass

        class FakeRclpy:
            @staticmethod
            def spin(_node: object) -> None:
                raise ExpectedShutdown

        backend = object.__new__(Ros2NavigateToPoseBackend)
        backend.rclpy = FakeRclpy()
        backend.node = object()
        backend.ExternalShutdownException = ExpectedShutdown
        backend._spin()

    def test_close_shuts_down_then_joins_before_destroying_node(self) -> None:
        events: list[str] = []

        class FakeRclpy:
            @staticmethod
            def ok() -> bool:
                return True

            @staticmethod
            def shutdown() -> None:
                events.append("shutdown")

        class FakeThread:
            @staticmethod
            def join(timeout: float) -> None:
                self.assertEqual(2.0, timeout)
                events.append("join")

        class FakeNode:
            @staticmethod
            def destroy_node() -> None:
                events.append("destroy")

        backend = object.__new__(Ros2NavigateToPoseBackend)
        backend.rclpy = FakeRclpy()
        backend._spin_thread = FakeThread()
        backend.node = FakeNode()
        backend.close()
        self.assertEqual(["shutdown", "join", "destroy"], events)


class OrchestratorAdapterEndToEndTest(unittest.TestCase):
    def test_brain_goal_is_forwarded_and_result_returns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            orchestrator_port = free_port()
            adapter_port = free_port()
            orchestrator = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "tools/g1_demo_orchestrator.py"),
                    "--output-dir",
                    str(root / "run"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(orchestrator_port),
                    "--navigation-url",
                    f"http://127.0.0.1:{adapter_port}",
                    "--navigation-cancel-path",
                    "/cancel",
                    "--poll-sec",
                    "0.05",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            adapter = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "tools/s2_nav2_http_adapter.py"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(adapter_port),
                    "--state-file",
                    str(root / "adapter_state.json"),
                    "--result-callback-url",
                    f"http://127.0.0.1:{orchestrator_port}/v1/navigation/result",
                    "--simulate",
                    "--simulate-delay-sec",
                    "0.2",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                deadline = time.time() + 5
                while time.time() < deadline:
                    try:
                        if get_json(f"http://127.0.0.1:{orchestrator_port}/health")["ok"]:
                            break
                    except Exception:
                        time.sleep(0.05)
                response = post_json(
                    f"http://127.0.0.1:{orchestrator_port}/nav",
                    {
                        "x": 1.2,
                        "y": -0.4,
                        "target_yaw": 0.5,
                        "frame_id": "map",
                        "map_session_id": "session_e2e_01",
                        "task_id": "brain_demo",
                    },
                )
                self.assertTrue(response["accepted"])
                deadline = time.time() + 5
                history = []
                while time.time() < deadline:
                    status = get_json(f"http://127.0.0.1:{orchestrator_port}/v1/status")
                    history = status["navigation"]["history"]
                    if history and history[-1]["status"] == "SUCCEEDED":
                        break
                    time.sleep(0.05)
                self.assertEqual("SUCCEEDED", history[-1]["status"])
                self.assertEqual("brain", history[-1]["source"])
                self.assertEqual("map", history[-1]["frame_id"])
                self.assertEqual("session_e2e_01", history[-1]["map_session_id"])
                adapter_status = get_json(f"http://127.0.0.1:{adapter_port}/status")
                adapter_result = adapter_status["history"][-1]
                self.assertEqual("map", adapter_result["frame_id"])
                self.assertEqual("session_e2e_01", adapter_result["map_session_id"])
            finally:
                for process in (adapter, orchestrator):
                    process.terminate()
                for process in (adapter, orchestrator):
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    if process.stdout is not None:
                        process.stdout.close()


if __name__ == "__main__":
    unittest.main()
