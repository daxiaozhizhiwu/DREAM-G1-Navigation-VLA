#!/usr/bin/env python3
"""Drive SONIC navigation with recorded keyboard pose-token primitives."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

import numpy as np
import zmq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gear_sonic.navigation.token_remote import (  # noqa: E402
    ContinuousTokenNavigationSequencer,
    ContinuousVelocityIntentSelector,
    TokenMotionIntent,
    load_clips,
)
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (  # noqa: E402
    build_command_message,
    build_planner_message,
    pack_pose_message,
)


class TokenPublisher:
    def __init__(self, host: str, port: int) -> None:
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.bind(f"tcp://{host}:{port}")
        self.frame = 0

    def pose(self, token: np.ndarray, left: np.ndarray, right: np.ndarray) -> None:
        self.socket.send(
            pack_pose_message(
                {
                    "token_state": np.asarray(token, dtype=np.float32).reshape(1, 64),
                    "frame_index": np.asarray([self.frame], dtype=np.int64),
                    "left_hand_joints": left.reshape(1, 7),
                    "right_hand_joints": right.reshape(1, 7),
                },
                topic="pose",
                version=4,
            )
        )
        self.frame += 1

    def command(self, *, start: bool, stop: bool, planner: bool) -> None:
        self.socket.send(
            build_command_message(start=start, stop=stop, planner=planner)
        )

    def planner_idle(self) -> None:
        self.socket.send(
            build_planner_message(
                mode=0,
                movement=(0.0, 0.0, 0.0),
                facing=(1.0, 0.0, 0.0),
                speed=-1.0,
                height=-1.0,
            )
        )

    def close(self) -> None:
        self.socket.close()
        self.context.term()


class FeedbackMonitor:
    """Fail closed when the real NX g1_debug stream becomes stale."""

    def __init__(self, host: str, port: int) -> None:
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{host}:{port}")
        self.last_seen: float | None = None

    def poll(self) -> bool:
        received = False
        while self.socket.poll(timeout=0):
            self.socket.recv(zmq.NOBLOCK)
            self.last_seen = time.monotonic()
            received = True
        return received

    def require_fresh(self, maximum_age_s: float = 1.0) -> None:
        self.poll()
        if self.last_seen is None:
            raise RuntimeError("NX g1_debug feedback has not been received")
        age = time.monotonic() - self.last_seen
        if age > maximum_age_s:
            raise RuntimeError(f"NX g1_debug feedback is stale ({age:.2f}s)")

    def close(self) -> None:
        self.socket.close()
        self.context.term()


class RosNavigationInput:
    """Threaded ROS subscriber with fail-safe odometry and E-stop gates."""

    def __init__(
        self,
        *,
        cmd_vel_topic: str,
        odom_topic: str,
        emergency_stop_topic: str,
        turn_error_topic: str,
        command_timeout_s: float,
        odom_timeout_s: float,
        require_odom: bool,
        forward_mode: str,
        slow_turn_threshold_deg: float,
        turn_speed_hysteresis_deg: float,
    ) -> None:
        self.cmd_vel_topic = cmd_vel_topic
        self.odom_topic = odom_topic
        self.emergency_stop_topic = emergency_stop_topic
        self.turn_error_topic = turn_error_topic
        self.command_timeout_s = command_timeout_s
        self.odom_timeout_s = odom_timeout_s
        self.require_odom = require_odom
        self.forward_mode = forward_mode
        self.slow_turn_threshold_deg = slow_turn_threshold_deg
        self.turn_speed_hysteresis_deg = turn_speed_hysteresis_deg
        self._intent_selector = ContinuousVelocityIntentSelector(
            forward_mode=forward_mode,
            slow_turn_threshold_deg=slow_turn_threshold_deg,
            turn_speed_hysteresis_deg=turn_speed_hysteresis_deg,
            # Keep one recorded gait for the complete IMU-closed turn. A
            # normal/slow swap blends through stand and recreates the same
            # start-stop twitch that this adapter is intended to remove.
            latch_turn_variant=True,
        )
        self._lock = threading.Lock()
        self._twist = (0.0, 0.0, 0.0)
        self._last_command: float | None = None
        self._last_odom: float | None = None
        self._last_odom_stamp = None
        self._source_timing = {}
        self.require_source_timing = os.environ.get("G1_SOURCE_TIMING_REQUIRED") == "1"
        if self.require_source_timing:
            from g1_source_timing import sample_is_fresh
            self._source_sample_check = sample_is_fresh
        self._turn_error_rad: float | None = None
        self._last_turn_error: float | None = None
        self._emergency_stop = True
        self._external_fault: str | None = None
        self._external_fault_saw_estop = False
        self._context: Any = None
        self._node: Any = None
        self._executor: Any = None
        self._thread: threading.Thread | None = None
        self._status_pub: Any = None

    def start(self) -> None:
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool, Float32, String

        self._context = Context()
        rclpy.init(args=None, context=self._context)
        self._node = Node("sonic_token_navigation_adapter", context=self._context)
        timing_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._node.create_subscription(String, "/g1pilot/perception_source_status", self._on_source_timing, timing_qos)
        qos = QoSProfile(depth=10)
        # All in-process navigation publishers use reliable QoS. Matching it
        # here avoids a long-running best-effort reader silently missing the
        # one safety transition that releases software E-stop.
        qos.reliability = ReliabilityPolicy.RELIABLE
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self._node.create_subscription(Twist, self.cmd_vel_topic, self._on_twist, latest)
        self._node.create_subscription(Odometry, self.odom_topic, self._on_odom, latest)
        self._node.create_subscription(
            Bool, self.emergency_stop_topic, self._on_emergency_stop, qos
        )
        self._node.create_subscription(
            Float32, self.turn_error_topic, self._on_turn_error, qos
        )
        self._status_pub = self._node.create_publisher(
            String, "/g1pilot/token_adapter_input_status", qos
        )
        self._node.create_timer(0.1, self._publish_input_status)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._thread = threading.Thread(
            target=self._executor.spin,
            name="sonic-token-navigation-ros",
            daemon=True,
        )
        self._thread.start()
        self._node.get_logger().info(
            f"Token navigation: {self.cmd_vel_topic}; odom={self.odom_topic}; "
            f"turn_error={self.turn_error_topic}; "
            f"estop={self.emergency_stop_topic} (fail-safe asserted)"
        )

    def _publish_input_status(self) -> None:
        if self._status_pub is None:
            return
        from std_msgs.msg import String

        now = time.monotonic()
        with self._lock:
            last_command = self._last_command
            last_odom = self._last_odom
            emergency_stop = self._emergency_stop
            twist = self._twist
            external_fault = self._external_fault
        command_age = None if last_command is None else now - last_command
        odom_age = None if last_odom is None else now - last_odom
        ready = bool(
            self._source_pose_fresh(now)
            and external_fault is None
            and
            not emergency_stop
            and command_age is not None
            and command_age <= self.command_timeout_s
            and (
                not self.require_odom
                or (odom_age is not None and odom_age <= self.odom_timeout_s)
            )
        )
        payload = {
            "ready": ready,
            "emergency_stop": emergency_stop,
            "command_age_sec": command_age,
            "odom_age_sec": odom_age,
            "twist": list(twist),
            "external_fault": external_fault,
            "updated_monotonic": now,
        }
        self._status_pub.publish(
            String(data=json.dumps(payload, sort_keys=True))
        )

    def _on_twist(self, msg: Any) -> None:
        values = (
            float(msg.linear.x),
            float(msg.linear.y),
            float(msg.angular.z),
        )
        if not all(np.isfinite(value) for value in values):
            if self._node is not None:
                self._node.get_logger().error("Rejected non-finite navigation Twist")
            return
        with self._lock:
            self._twist = values
            self._last_command = time.monotonic()

    def _on_source_timing(self, message):
        try:
            value = json.loads(message.data)
            if isinstance(value, dict):
                with self._lock:
                    self._source_timing = value
        except (ValueError, TypeError):
            pass

    def _source_pose_fresh(self, now):
        if not getattr(self, "require_source_timing", False):
            return True
        with self._lock:
            stamp = self._last_odom_stamp
            timing = dict(self._source_timing)
        return stamp is not None and self._source_sample_check(timing, stamp * 1e-9, now)

    def _on_odom(self, msg: Any) -> None:
        stamp = int(msg.header.stamp.sec) * 1000000000 + int(msg.header.stamp.nanosec)
        with self._lock:
            previous = self._last_odom_stamp
            if stamp <= 0 or (previous is not None and stamp <= previous):
                return
            if self.require_source_timing and not self._source_sample_check(
                    self._source_timing, stamp * 1e-9, time.monotonic()):
                return
            self._last_odom_stamp = stamp
            self._last_odom = time.monotonic()

    def _on_turn_error(self, msg: Any) -> None:
        value = float(msg.data)
        if not np.isfinite(value):
            return
        with self._lock:
            self._turn_error_rad = value
            self._last_turn_error = time.monotonic()

    def _on_emergency_stop(self, msg: Any) -> None:
        asserted = bool(msg.data)
        with self._lock:
            changed = asserted != self._emergency_stop
            self._emergency_stop = asserted
            if asserted:
                self._twist = (0.0, 0.0, 0.0)
                if self._external_fault is not None:
                    self._external_fault_saw_estop = True
        if changed and self._node is not None:
            logger = self._node.get_logger()
            if asserted:
                logger.error("Emergency stop asserted; token primitive safe-exit requested")
            else:
                logger.warning("Emergency stop released; odometry gate remains active")

    def latch_external_fault(self, reason: str) -> None:
        with self._lock:
            self._external_fault = str(reason)
            self._external_fault_saw_estop = self._emergency_stop
            self._twist = (0.0, 0.0, 0.0)
        if self._node is not None:
            self._node.get_logger().error(
                f"External safety fault latched: {reason}"
            )

    def note_external_source_recovered(self) -> None:
        with self._lock:
            if self._external_fault is None:
                return
            if not self._external_fault_saw_estop:
                return
            previous = self._external_fault
            self._external_fault = None
            self._external_fault_saw_estop = False
        if self._node is not None:
            self._node.get_logger().warning(
                "External source recovered after software E-stop; "
                f"fault cleared but navigation requires a new Arm: {previous}"
            )

    def intent(self, now: float | None = None) -> tuple[TokenMotionIntent | None, str]:
        now = time.monotonic() if now is None else now
        with self._lock:
            twist = self._twist
            last_command = self._last_command
            last_odom = self._last_odom
            turn_error_rad = self._turn_error_rad
            last_turn_error = self._last_turn_error
            emergency_stop = self._emergency_stop
            external_fault = self._external_fault
        if external_fault is not None:
            self._intent_selector.reset()
            return None, "external-fault"
        if emergency_stop:
            self._intent_selector.reset()
            return None, "emergency-stop"
        if self.require_odom and (
            not self._source_pose_fresh(now) or last_odom is None or now - last_odom > self.odom_timeout_s
        ):
            self._intent_selector.reset()
            return None, "odometry-stale"
        if last_command is None or now - last_command > self.command_timeout_s:
            self._intent_selector.reset()
            return None, "command-timeout"
        fresh_turn_error = (
            turn_error_rad
            if last_turn_error is not None
            and now - last_turn_error <= self.command_timeout_s
            else None
        )
        return (
            self._intent_selector.select(
                forward_mps=twist[0],
                left_mps=twist[1],
                yaw_rate_rad_s=twist[2],
                turn_error_rad=fresh_turn_error,
            ),
            "command",
        )

    def close(self) -> None:
        executor, node, context = self._executor, self._node, self._context
        self._executor = self._node = self._context = None
        if executor is not None:
            executor.shutdown(timeout_sec=1.0)
        if node is not None:
            node.destroy_node()
        if context is not None:
            context.try_shutdown()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5556)
    parser.add_argument("--rate", type=float, default=50.0)
    parser.add_argument("--start-file", type=Path, required=True)
    parser.add_argument("--release-file", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--cmd-vel-topic", default="/g1pilot/cmd_vel")
    parser.add_argument("--odom-topic", default="/g1pilot/navigation_odom")
    parser.add_argument("--emergency-stop-topic", default="/g1pilot/emergency_stop")
    parser.add_argument("--turn-error-topic", default="/g1pilot/token_turn_error")
    parser.add_argument("--command-timeout", type=float, default=0.35)
    parser.add_argument("--odom-timeout", type=float, default=0.5)
    parser.add_argument(
        "--forward-mode", choices=("slow", "normal"), default="normal"
    )
    parser.add_argument("--slow-turn-threshold-deg", type=float, default=30.0)
    parser.add_argument("--turn-speed-hysteresis-deg", type=float, default=5.0)
    parser.add_argument("--no-require-odom", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--feedback-host", default="192.168.5.240")
    parser.add_argument("--feedback-port", type=int, default=5557)
    parser.add_argument(
        "--feedback-timeout", type=float, default=1.0,
        help="maximum age of the NX g1_debug heartbeat before fail-closed stop",
    )
    parser.add_argument(
        "--stop-controller-on-exit",
        action="store_true",
        help=(
            "send the NX low-level STOP when this adapter exits; disabled by "
            "default so the NX-local stand watchdog keeps SONIC enabled"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.real:
        if args.bind_host in ("127.0.0.1", "localhost", "0.0.0.0"):
            raise SystemExit("Real token navigation requires the explicit Wi-Fi IP")
    elif args.bind_host not in ("127.0.0.1", "localhost"):
        raise SystemExit("Token navigation simulation may only bind localhost")
    if (
        args.rate <= 0.0
        or args.command_timeout <= 0.0
        or args.odom_timeout <= 0.0
        or args.feedback_timeout <= 0.0
        or args.slow_turn_threshold_deg <= 0.0
        or not 0.0 <= args.turn_speed_hysteresis_deg < args.slow_turn_threshold_deg
    ):
        raise SystemExit(
            "rate/timeouts must be positive and turn hysteresis must be in "
            "[0, slow-turn-threshold)"
        )

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    sequencer = ContinuousTokenNavigationSequencer(
        load_clips(args.dataset), rate_hz=args.rate, stop_blend_s=0.30
    )
    publisher = TokenPublisher(args.bind_host, args.port)
    feedback = (
        FeedbackMonitor(args.feedback_host, args.feedback_port)
        if args.real
        else None
    )
    ros_input = RosNavigationInput(
        cmd_vel_topic=args.cmd_vel_topic,
        odom_topic=args.odom_topic,
        emergency_stop_topic=args.emergency_stop_topic,
        turn_error_topic=args.turn_error_topic,
        command_timeout_s=args.command_timeout,
        odom_timeout_s=args.odom_timeout,
        require_odom=not args.no_require_odom,
        forward_mode=args.forward_mode,
        slow_turn_threshold_deg=args.slow_turn_threshold_deg,
        turn_speed_hysteresis_deg=args.turn_speed_hysteresis_deg,
    )
    period = 1.0 / args.rate
    ros_input.start()
    print("[TokenNavigation] READY; waiting for SONIC Init Done gate", flush=True)
    try:
        while not args.start_file.is_file():
            time.sleep(0.02)

        if args.real:
            input(
                "[TokenNavigation] First Enter: initial takeover "
                "(A+X+B+Y equivalent); Ctrl+C cancels > "
            )

        deadline = time.monotonic()
        startup_hold = sequencer.stand.tokens[0]
        for frame in range(int(round(args.rate * 1.5))):
            publisher.planner_idle()
            publisher.pose(startup_hold, sequencer.left_hand, sequencer.right_hand)
            if frame >= int(round(args.rate * 0.5)) and frame % 10 == 0:
                publisher.command(start=True, stop=False, planner=True)
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))
        publisher.command(start=True, stop=False, planner=True)
        args.release_file.touch()
        print("[TokenNavigation] planner IDLE stabilization 4.0s", flush=True)
        for _ in range(int(round(args.rate * 4.0))):
            publisher.planner_idle()
            publisher.pose(startup_hold, sequencer.left_hand, sequencer.right_hand)
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))

        if args.real:
            assert feedback is not None
            # PUB/SUB startup can take several seconds while the NX process is
            # still loading models.  A one-shot planner command may be lost;
            # if the first command NX receives is the later POSE command it
            # enters streamed-motion safety reset without ever starting the
            # control loop, so g1_debug can never appear.  Keep reasserting the
            # planner-IDLE start transaction until closed-loop feedback proves
            # that NX is actually running.
            feedback_deadline = time.monotonic() + 20.0
            feedback_attempt = 0
            while feedback.last_seen is None and time.monotonic() < feedback_deadline:
                publisher.planner_idle()
                publisher.pose(startup_hold, sequencer.left_hand, sequencer.right_hand)
                if feedback_attempt % 10 == 0:
                    publisher.command(start=True, stop=False, planner=True)
                feedback_attempt += 1
                feedback.poll()
                time.sleep(period)
            if feedback.last_seen is None:
                raise RuntimeError(
                    "NX control loop did not produce g1_debug after repeated "
                    "planner-IDLE start commands; refusing POSE transition. "
                    "Keep both shoulder straps attached and restart NX SONIC."
                )
            feedback.require_fresh(args.feedback_timeout)
            print(
                "[TokenNavigation] planner-IDLE closed-loop feedback is fresh; "
                "second Enter may now request POSE.",
                flush=True,
            )
            input(
                "[TokenNavigation] Stage 1 planner-IDLE is stable but is NOT "
                "self-standing POSE. Keep both shoulder straps attached. "
                "Second Enter: enter POSE (A+X equivalent); Ctrl+C cancels > "
            )

        print("[TokenNavigation] switching PLANNER -> POSE token", flush=True)
        for _ in range(5):
            publisher.command(start=True, stop=False, planner=False)
            time.sleep(0.04)
        for token in sequencer.stand.tokens:
            publisher.pose(token, sequencer.left_hand, sequencer.right_hand)
            sequencer.hold = token
            if feedback is not None:
                feedback.poll()
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))
        if feedback is not None:
            # Some NX builds begin g1_debug only after POSE entry. Keep the
            # support straps attached and require fresh closed-loop feedback
            # before declaring that physical stand may be inspected.
            feedback_deadline = time.monotonic() + 5.0
            while feedback.last_seen is None and time.monotonic() < feedback_deadline:
                publisher.pose(
                    sequencer.hold, sequencer.left_hand, sequencer.right_hand
                )
                feedback.poll()
                time.sleep(period)
            feedback.require_fresh(args.feedback_timeout)
        args.ready_file.touch()
        print(
            "[TokenNavigation] POSE stand transition complete with fresh NX "
            "feedback. Keep straps attached until a person confirms stable "
            "unsupported standing.",
            flush=True,
        )

        last_status: tuple[TokenMotionIntent | None, str, str] | None = None
        while True:
            if feedback is not None:
                try:
                    feedback.require_fresh(args.feedback_timeout)
                except RuntimeError as error:
                    # Do not continue driving from stale closed-loop feedback,
                    # but also do not destroy the adapter and require a full
                    # two-Enter POSE restart for a transient Wi-Fi gap. Stop
                    # publishing so the NX-local watchdog enters its validated
                    # stand hold, expose a latched not-ready status to the web
                    # interlock, and wait for both feedback recovery and the
                    # web-triggered software E-stop before resuming heartbeat.
                    ros_input.latch_external_fault(str(error))
                    sequencer.request(None)
                    print(
                        f"[TokenNavigation] feedback fault; NX watchdog owns "
                        f"stand until recovery: {error}",
                        flush=True,
                    )
                    while True:
                        feedback.poll()
                        if (
                            feedback.last_seen is not None
                            and time.monotonic() - feedback.last_seen <= 0.25
                        ):
                            break
                        time.sleep(period)
                    ros_input.note_external_source_recovered()
                    deadline = time.monotonic()
                    continue
            intent, reason = ros_input.intent()
            # Software emergency stop gates navigation motion, not the POSE
            # controller itself. Requesting None makes the continuous
            # sequencer blend to the validated stand token in 0.30 s and keep
            # publishing it at 50 Hz. This preserves the same enabled IMU/body
            # state used when recording and later aligning a saved map.
            # Ctrl+C or stale NX feedback closes this publisher.  The NX-local
            # watchdog then blends to stand without terminating SONIC.
            sequencer.request(intent)
            token = sequencer.step()
            publisher.pose(token, sequencer.left_hand, sequencer.right_hand)
            status = (intent, reason, sequencer.state)
            if status != last_status:
                print(
                    f"[TokenNavigation] intent={intent} gate={reason} "
                    f"state={sequencer.state}",
                    flush=True,
                )
                last_status = status
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))
    except KeyboardInterrupt:
        print(
            "[TokenNavigation] interrupted; closing Token stream so the "
            "NX-local watchdog can hold stand",
            flush=True,
        )
        return 0
    finally:
        if args.stop_controller_on_exit:
            for _ in range(3):
                publisher.command(start=False, stop=True, planner=False)
                time.sleep(0.02)
        else:
            print(
                "[TokenNavigation] NX controller left enabled; use the "
                "explicit NX stop command only after stand is confirmed",
                flush=True,
            )
        ros_input.close()
        if feedback is not None:
            feedback.close()
        publisher.close()


if __name__ == "__main__":
    raise SystemExit(main())
