#!/usr/bin/env python3
"""Expose S2 Nav2 NavigateToPose as a small DREAM-compatible HTTP service.

Real mode requires ROS 2 Humble and ``nav2_msgs``.  ``--simulate`` keeps the
same HTTP contract and is intended for offline end-to-end testing only.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.executor import (  # noqa: E402
    NavigationBusyError,
    NavigationExecutor,
    NavigationGoal,
    SimulatedNavigationBackend,
)

DEFAULT_S2_LIFECYCLE_NODES = (
    "controller_server",
    "planner_server",
    "behavior_server",
    "bt_navigator",
    "velocity_smoother",
    "collision_monitor",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5102)
    parser.add_argument("--action-name", default="/navigate_to_pose")
    parser.add_argument(
        "--frame-id",
        default="map",
        help="Fallback goal frame for legacy callers; DREAM requests send frame_id explicitly.",
    )
    parser.add_argument("--action-server-timeout-sec", type=float, default=2.0)
    parser.add_argument(
        "--motion-authorized",
        action="store_true",
        help=(
            "Explicitly arm real NavigateToPose forwarding. Real mode is "
            "fail-closed without this flag."
        ),
    )
    parser.add_argument(
        "--collision-chain-validated",
        action="store_true",
        help=(
            "Attest that the deployed controller output passes through the "
            "validated collision-safety chain. Required together with "
            "--motion-authorized."
        ),
    )
    parser.add_argument(
        "--expected-map-session-id",
        default="",
        help=(
            "Frozen map-session identifier shared with the relay/world model. "
            "Real goals with any other or an empty session are rejected."
        ),
    )
    parser.add_argument("--map-topic", default="/s2_lidar_slam/map")
    parser.add_argument("--base-frame", default="base_link")
    parser.add_argument("--tf-max-age-sec", type=float, default=1.0)
    parser.add_argument(
        "--required-lifecycle-node",
        action="append",
        default=[],
        help=(
            "Lifecycle node that must be ACTIVE. Repeat as needed; defaults to "
            "the S2 planner/controller/navigator/smoother/collision set."
        ),
    )
    parser.add_argument("--state-file", default="/tmp/s2_nav2_http_adapter_state.json")
    parser.add_argument(
        "--result-callback-url",
        default="http://127.0.0.1:8001/v1/navigation/result",
        help="DREAM orchestrator terminal-result endpoint; empty disables callbacks.",
    )
    parser.add_argument("--callback-timeout-sec", type=float, default=5.0)
    parser.add_argument("--simulate", action="store_true", help="Use a fake navigator and never move hardware.")
    parser.add_argument("--simulate-delay-sec", type=float, default=0.25)
    parser.add_argument(
        "--simulate-result",
        choices=["SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"],
        default="SUCCEEDED",
    )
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


def post_json(url: str, payload: Mapping[str, Any], timeout_sec: float) -> None:
    request = Request(
        url,
        data=json.dumps(dict(payload), ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_sec) as response:
            if int(response.status) >= 300:
                raise RuntimeError(f"result callback returned HTTP {response.status}")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"result callback HTTP {exc.code}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"result callback failed: {exc.reason}") from exc


class Ros2NavigateToPoseBackend:
    """Thin asynchronous wrapper around ``nav2_msgs/action/NavigateToPose``."""

    def __init__(
        self,
        action_name: str,
        server_timeout_sec: float,
        *,
        motion_authorized: bool = False,
        collision_chain_validated: bool = False,
        expected_map_session_id: str = "",
        expected_frame_id: str = "map",
        map_topic: str = "/s2_lidar_slam/map",
        base_frame: str = "base_link",
        tf_max_age_sec: float = 1.0,
        required_lifecycle_nodes: tuple[str, ...] = (),
    ):
        try:
            import rclpy
            from action_msgs.msg import GoalStatus
            from lifecycle_msgs.msg import State
            from lifecycle_msgs.srv import GetState
            from nav2_msgs.action import NavigateToPose
            from nav_msgs.msg import OccupancyGrid
            from rclpy.action import ActionClient
            from rclpy.executors import ExternalShutdownException
            from rclpy.node import Node
            from rclpy.qos import (
                DurabilityPolicy,
                HistoryPolicy,
                QoSProfile,
                ReliabilityPolicy,
            )
            from rclpy.time import Time
            from tf2_ros import Buffer, TransformException, TransformListener
        except ImportError as exc:
            raise RuntimeError(
                "real navigation mode requires ROS 2 Humble and nav2_msgs; "
                "source /opt/ros/humble/setup.bash and the Nav2 workspace"
            ) from exc

        self.rclpy = rclpy
        self.GoalStatus = GoalStatus
        self.NavigateToPose = NavigateToPose
        self.ExternalShutdownException = ExternalShutdownException
        self._lock = threading.RLock()
        self._goal_handle = None
        self._done: Callable[[str, str, Mapping[str, Any] | None], None] | None = None
        self._cancel_pending = False
        self._server_timeout_sec = max(0.0, float(server_timeout_sec))
        self._motion_authorized = bool(motion_authorized)
        self._collision_chain_validated = bool(collision_chain_validated)
        self._expected_map_session_id = str(expected_map_session_id).strip()
        self._expected_frame_id = str(expected_frame_id).strip()
        self._base_frame = str(base_frame).strip()
        self._map_topic = str(map_topic).strip()
        self._tf_max_age_sec = max(0.0, float(tf_max_age_sec))
        self._required_lifecycle_nodes = tuple(
            str(name).strip().lstrip("/")
            for name in required_lifecycle_nodes
            if str(name).strip()
        )
        self._State = State
        self._GetState = GetState
        self._Time = Time
        self._TransformException = TransformException
        self._readiness_lock = threading.Lock()
        self._map_received = False
        self._map_contract_valid = False
        self._map_frame_id = ""
        self._map_received_wall = 0.0
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = Node("s2_nav2_http_adapter")
        self.client = ActionClient(self.node, NavigateToPose, action_name)
        map_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._map_subscription = self.node.create_subscription(
            OccupancyGrid,
            self._map_topic,
            self._on_map,
            map_qos,
        )
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(
            self._tf_buffer,
            self.node,
            spin_thread=False,
        )
        self._lifecycle_clients = {
            name: self.node.create_client(
                GetState,
                f"/{name}/get_state",
            )
            for name in self._required_lifecycle_nodes
        }
        self._spin_thread = threading.Thread(
            target=self._spin,
            name="s2_nav2_http_adapter_ros_spin",
            daemon=True,
        )
        self._spin_thread.start()

    def _on_map(self, msg: Any) -> None:
        frame_id = str(msg.header.frame_id).strip()
        valid = (
            frame_id == self._expected_frame_id
            and int(msg.info.width) > 0
            and int(msg.info.height) > 0
            and math.isfinite(float(msg.info.resolution))
            and float(msg.info.resolution) > 0.0
            and len(msg.data) == int(msg.info.width) * int(msg.info.height)
        )
        with self._lock:
            self._map_received = True
            self._map_contract_valid = bool(valid)
            self._map_frame_id = frame_id
            self._map_received_wall = time.time()

    def _tf_readiness(self) -> dict[str, Any]:
        try:
            transform = self._tf_buffer.lookup_transform(
                self._expected_frame_id,
                self._base_frame,
                self._Time(),
            )
        except self._TransformException as exc:
            return {
                "tf_available": False,
                "tf_fresh": False,
                "tf_error": str(exc),
            }
        stamp = transform.header.stamp
        stamp_sec = float(stamp.sec) + float(stamp.nanosec) * 1.0e-9
        now_sec = float(self.node.get_clock().now().nanoseconds) * 1.0e-9
        age_sec = max(0.0, now_sec - stamp_sec) if stamp_sec > 0.0 else math.inf
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        finite = all(
            math.isfinite(float(value))
            for value in (
                translation.x,
                translation.y,
                translation.z,
                rotation.x,
                rotation.y,
                rotation.z,
                rotation.w,
            )
        )
        fresh = finite and (
            self._tf_max_age_sec <= 0.0 or age_sec <= self._tf_max_age_sec
        )
        return {
            "tf_available": finite,
            "tf_fresh": fresh,
            "tf_age_sec": age_sec,
        }

    def _lifecycle_readiness(self, timeout_sec: float) -> dict[str, Any]:
        if not self._lifecycle_clients:
            return {
                "lifecycle_active": False,
                "lifecycle_states": {},
                "lifecycle_error": "no required lifecycle nodes configured",
            }
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        states: dict[str, str] = {}
        all_active = True
        for name, client in self._lifecycle_clients.items():
            remaining = max(0.0, deadline - time.monotonic())
            if not client.wait_for_service(timeout_sec=remaining):
                states[name] = "SERVICE_UNAVAILABLE"
                all_active = False
                continue
            future = client.call_async(self._GetState.Request())
            while not future.done() and time.monotonic() < deadline:
                time.sleep(0.005)
            if not future.done():
                states[name] = "TIMEOUT"
                all_active = False
                continue
            try:
                result = future.result()
                state_id = int(result.current_state.id)
                state_label = str(result.current_state.label)
            except Exception as exc:
                states[name] = f"ERROR:{exc!r}"
                all_active = False
                continue
            states[name] = state_label
            if state_id != int(self._State.PRIMARY_STATE_ACTIVE):
                all_active = False
        return {
            "lifecycle_active": all_active,
            "lifecycle_states": states,
        }

    def _spin(self) -> None:
        try:
            self.rclpy.spin(self.node)
        except self.ExternalShutdownException:
            # Expected when close() shuts down the ROS context while this
            # background executor is blocked in spin().
            pass

    def readiness(self, timeout_sec: float = 0.0) -> dict[str, Any]:
        timeout = self._server_timeout_sec if timeout_sec <= 0 else timeout_sec
        with self._readiness_lock:
            action_available = bool(
                self.client.wait_for_server(timeout_sec=timeout)
            )
            with self._lock:
                map_state = {
                    "map_received": self._map_received,
                    "map_contract_valid": self._map_contract_valid,
                    "map_frame_id": self._map_frame_id,
                    "map_received_wall": self._map_received_wall,
                }
            tf_state = self._tf_readiness()
            lifecycle_state = self._lifecycle_readiness(timeout)
        checks = {
            "motion_authorized": self._motion_authorized,
            "collision_chain_validated": self._collision_chain_validated,
            "map_session_frozen": bool(self._expected_map_session_id),
            "goal_frame_frozen": bool(self._expected_frame_id),
            "navigator_available": action_available,
            "map_received": bool(map_state["map_received"]),
            "map_contract_valid": bool(map_state["map_contract_valid"]),
            "tf_available": bool(tf_state["tf_available"]),
            "tf_fresh": bool(tf_state["tf_fresh"]),
            "lifecycle_active": bool(lifecycle_state["lifecycle_active"]),
        }
        return {
            "ok": all(checks.values()),
            **checks,
            "expected_map_session_id": self._expected_map_session_id,
            "expected_frame_id": self._expected_frame_id,
            "base_frame": self._base_frame,
            "map_topic": self._map_topic,
            "map_frame_id": map_state["map_frame_id"],
            "map_received_wall": map_state["map_received_wall"],
            "tf_age_sec": tf_state.get("tf_age_sec"),
            "tf_error": tf_state.get("tf_error"),
            "lifecycle_states": lifecycle_state["lifecycle_states"],
            "lifecycle_error": lifecycle_state.get("lifecycle_error"),
        }

    def available(self, timeout_sec: float = 0.0) -> bool:
        return bool(self.readiness(timeout_sec)["ok"])

    def start(
        self,
        goal: NavigationGoal,
        done: Callable[[str, str, Mapping[str, Any] | None], None],
    ) -> bool:
        if goal.frame_id != self._expected_frame_id:
            return False
        if (
            not self._expected_map_session_id
            or goal.map_session_id != self._expected_map_session_id
        ):
            return False
        if not self.available(0.0):
            return False
        with self._lock:
            if self._done is not None:
                return False
            self._done = done
            self._cancel_pending = False
        request = self.NavigateToPose.Goal()
        request.pose.header.frame_id = goal.frame_id
        request.pose.header.stamp = self.node.get_clock().now().to_msg()
        request.pose.pose.position.x = goal.x
        request.pose.pose.position.y = goal.y
        request.pose.pose.position.z = 0.0
        request.pose.pose.orientation.z = math.sin(goal.yaw / 2.0)
        request.pose.pose.orientation.w = math.cos(goal.yaw / 2.0)
        future = self.client.send_goal_async(request)
        future.add_done_callback(self._goal_response)
        return True

    def _take_done(self) -> Callable[[str, str, Mapping[str, Any] | None], None] | None:
        with self._lock:
            done = self._done
            self._done = None
            self._goal_handle = None
            self._cancel_pending = False
            return done

    def _goal_response(self, future: Any) -> None:
        try:
            goal_handle = future.result()
        except Exception as exc:
            done = self._take_done()
            if done:
                done("REJECTED", f"NavigateToPose send failed: {exc!r}", None)
            return
        if not goal_handle.accepted:
            done = self._take_done()
            if done:
                done("REJECTED", "Nav2 rejected NavigateToPose goal", None)
            return
        with self._lock:
            self._goal_handle = goal_handle
            cancel_pending = self._cancel_pending
        if cancel_pending:
            goal_handle.cancel_goal_async()
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._goal_result)

    def _goal_result(self, future: Any) -> None:
        try:
            wrapped = future.result()
            code = int(wrapped.status)
            status_map = {
                int(self.GoalStatus.STATUS_SUCCEEDED): "SUCCEEDED",
                int(self.GoalStatus.STATUS_CANCELED): "CANCELED",
                int(self.GoalStatus.STATUS_ABORTED): "ABORTED",
            }
            status = status_map.get(code, "ABORTED")
            metadata = {"nav2_goal_status": code}
            message = f"Nav2 NavigateToPose finished with GoalStatus={code}"
        except Exception as exc:
            status = "ABORTED"
            metadata = {"exception": repr(exc)}
            message = f"NavigateToPose result failed: {exc!r}"
        done = self._take_done()
        if done:
            done(status, message, metadata)

    def cancel(self, command_id: str) -> bool:
        with self._lock:
            goal_handle = self._goal_handle
            if goal_handle is None and self._done is not None:
                self._cancel_pending = True
                return True
        if goal_handle is None:
            return False
        goal_handle.cancel_goal_async()
        return True

    def close(self) -> None:
        if self.rclpy.ok():
            self.rclpy.shutdown()
        self._spin_thread.join(timeout=2.0)
        self.node.destroy_node()


def make_handler(
    executor: NavigationExecutor,
    *,
    access_log: bool,
    readiness_timeout_sec: float,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "S2Nav2HTTPAdapter/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            if access_log:
                super().log_message(fmt, *args)

        def send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            body = (json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                try:
                    health = executor.health(readiness_timeout_sec)
                except Exception as exc:
                    health = {
                        "ok": False,
                        "readiness_error": repr(exc),
                        "active": executor.snapshot().get("active"),
                    }
                self.send_json(
                    HTTPStatus.OK
                    if health["ok"]
                    else HTTPStatus.SERVICE_UNAVAILABLE,
                    health,
                )
            elif self.path == "/status":
                self.send_json(HTTPStatus.OK, {"ok": True, **executor.snapshot()})
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = _json_body(self)
                if self.path == "/nav":
                    result = executor.submit(payload)
                    status = HTTPStatus.ACCEPTED if result.get("accepted") else HTTPStatus.SERVICE_UNAVAILABLE
                    if result.get("duplicate"):
                        status = HTTPStatus.OK
                    self.send_json(status, result)
                elif self.path == "/cancel":
                    result = executor.cancel(payload)
                    self.send_json(HTTPStatus.ACCEPTED if result.get("accepted") else HTTPStatus.CONFLICT, result)
                else:
                    self.send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})
            except NavigationBusyError as exc:
                self.send_json(HTTPStatus.CONFLICT, {"ok": False, "accepted": False, "error": str(exc)})
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self.send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "accepted": False, "error": str(exc)})
            except Exception as exc:
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": repr(exc)})

    return Handler


def main() -> None:
    args = parse_args()
    backend: Any
    if args.simulate:
        backend = SimulatedNavigationBackend(
            delay_sec=args.simulate_delay_sec,
            terminal_status=args.simulate_result,
        )
        print("[s2-nav-http] SIMULATION MODE: no robot command will be sent", flush=True)
    else:
        required_lifecycle_nodes = tuple(
            args.required_lifecycle_node or DEFAULT_S2_LIFECYCLE_NODES
        )
        backend = Ros2NavigateToPoseBackend(
            args.action_name,
            args.action_server_timeout_sec,
            motion_authorized=args.motion_authorized,
            collision_chain_validated=args.collision_chain_validated,
            expected_map_session_id=args.expected_map_session_id,
            expected_frame_id=args.frame_id,
            map_topic=args.map_topic,
            base_frame=args.base_frame,
            tf_max_age_sec=args.tf_max_age_sec,
            required_lifecycle_nodes=required_lifecycle_nodes,
        )

    callback = None
    if args.result_callback_url:
        callback = lambda result: post_json(  # noqa: E731
            args.result_callback_url,
            result,
            args.callback_timeout_sec,
        )
    executor = NavigationExecutor(
        backend,
        args.state_file,
        default_frame=args.frame_id,
        result_callback=callback,
    )
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            executor,
            access_log=args.access_log,
            readiness_timeout_sec=args.action_server_timeout_sec,
        ),
    )
    print(f"[s2-nav-http] listening on http://{args.host}:{args.port}", flush=True)
    print(
        f"[s2-nav-http] action={args.action_name} frame={args.frame_id} callback={args.result_callback_url or 'disabled'}",
        flush=True,
    )
    if not args.simulate:
        print(
            "[s2-nav-http] real forwarding gate "
            f"motion_authorized={args.motion_authorized} "
            f"collision_chain_validated={args.collision_chain_validated} "
            f"map_session_frozen={bool(args.expected_map_session_id.strip())} "
            f"map_topic={args.map_topic} base_frame={args.base_frame}",
            flush=True,
        )
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def request_shutdown(_signum: int, _frame: Any) -> None:
        # HTTPServer.shutdown() must run outside the serve_forever thread.
        threading.Thread(
            target=server.shutdown,
            name="s2_nav2_http_sigterm_shutdown",
            daemon=True,
        ).start()

    signal.signal(signal.SIGTERM, request_shutdown)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        server.shutdown()
        server.server_close()
        if hasattr(backend, "close"):
            backend.close()


if __name__ == "__main__":
    main()
