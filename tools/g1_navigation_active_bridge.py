#!/usr/bin/env python3
"""Execute validated DREAM navigation goals on the G1Pilot ROS 2 contract.

This is the real-motion counterpart of ``g1_navigation_shadow_bridge.py``.
It publishes only the high-level ``/g1pilot/goal`` and cancellation/safety
topics; G1Pilot remains the sole velocity publisher.  Goal dispatch is
fail-closed behind live map/pose/scan health, the operator-console heartbeat,
Token-controller readiness, and a separate full-stack enable-file gate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"
for entry in (SRC, TOOLS):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from dream.navigation.executor import NavigationExecutor, NavigationGoal  # noqa: E402
from dream.navigation.shadow_adapter import navigation_payload_from_command  # noqa: E402
from g1_navigation_shadow_bridge import (  # noqa: E402
    G1NavigationShadowNode,
    _atomic_json,
    _stamp_sec,
)


ACTIVE_OUTPUT_TOPICS = (
    "/g1pilot/goal",
    "/g1pilot/cancel",
    "/g1pilot/emergency_stop_request",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument("--map-session-id", required=True)
    parser.add_argument("--handoff-manifest", default="")
    parser.add_argument("--inspection-hold-file", default="")
    parser.add_argument(
        "--require-inspection-hold-handshake",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--inspection-hold-start-timeout-sec", type=float, default=20.0)
    parser.add_argument("--dispatch-enable-file", required=True)
    parser.add_argument("--controller-ready-file", required=True)
    parser.add_argument(
        "--generate-frontier",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--frontier-period-sec", type=float, default=1.0)
    parser.add_argument("--occupied-threshold", type=int, default=50)
    # Match the real dijkstra_planner launch contract exactly.
    parser.add_argument("--inflation-radius-m", type=float, default=0.50)
    parser.add_argument("--minimum-goal-clearance-m", type=float, default=0.10)
    parser.add_argument("--stats-window-sec", type=float, default=60.0)
    parser.add_argument("--pose-stale-sec", type=float, default=0.50)
    parser.add_argument("--scan-stale-sec", type=float, default=1.05)
    parser.add_argument("--map-stale-sec", type=float, default=2.50)
    parser.add_argument("--safety-stale-sec", type=float, default=1.00)
    parser.add_argument("--path-stale-sec", type=float, default=5.00)
    parser.add_argument("--min-pose-rate-hz", type=float, default=5.0)
    parser.add_argument("--min-scan-rate-hz", type=float, default=5.0)
    parser.add_argument("--min-map-rate-hz", type=float, default=0.20)
    parser.add_argument("--min-safety-rate-hz", type=float, default=2.0)
    parser.add_argument("--cmd-vel-zero-epsilon", type=float, default=1.0e-5)
    parser.add_argument("--locked-command-grace-sec", type=float, default=0.20)
    parser.add_argument("--path-accept-timeout-sec", type=float, default=8.0)
    parser.add_argument("--goal-result-guard-sec", type=float, default=0.25)
    parser.add_argument("--goal-timeout-sec", type=float, default=240.0)
    parser.add_argument("--map-topic", default="/g1pilot/navigation_map")
    parser.add_argument("--pose-topic", default="/lidar_odometry/pose_fixed")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--path-topic", default="/g1pilot/path")
    parser.add_argument("--goal-topic", default="/g1pilot/goal")
    parser.add_argument("--cancel-topic", default="/g1pilot/cancel")
    parser.add_argument(
        "--emergency-stop-request-topic",
        default="/g1pilot/emergency_stop_request",
    )
    parser.add_argument("--goal-reached-topic", default="/g1pilot/goal_reached")
    parser.add_argument(
        "--navigation-state-topic", default="/g1pilot/navigation_state"
    )
    parser.add_argument("--emergency-stop-topic", default="/g1pilot/emergency_stop")
    parser.add_argument("--auto-enable-topic", default="/g1pilot/auto_enable")
    parser.add_argument("--cmd-vel-topic", default="/g1pilot/cmd_vel")
    return parser.parse_args()


class RosGoalBackend:
    """Single-goal G1Pilot publisher with explicit path/result handshakes."""

    def __init__(
        self,
        *,
        node: Any,
        goal_publisher: Any,
        cancel_publisher: Any,
        readiness: Callable[[], Mapping[str, Any]],
        validate: Callable[[NavigationGoal], Mapping[str, Any]],
        audit: Callable[[Mapping[str, Any]], None],
        path_accept_timeout_sec: float,
        goal_result_guard_sec: float,
        goal_timeout_sec: float,
    ) -> None:
        self.node = node
        self.goal_publisher = goal_publisher
        self.cancel_publisher = cancel_publisher
        self._readiness = readiness
        self._validate = validate
        self._audit = audit
        self.path_accept_timeout_sec = float(path_accept_timeout_sec)
        self.goal_result_guard_sec = float(goal_result_guard_sec)
        self.goal_timeout_sec = float(goal_timeout_sec)
        self._lock = threading.RLock()
        self._active: dict[str, Any] | None = None

    def readiness(self, timeout_sec: float = 0.0) -> dict[str, Any]:
        del timeout_sec
        return dict(self._readiness())

    def available(self, timeout_sec: float = 0.0) -> bool:
        return bool(self.readiness(timeout_sec).get("ok", False))

    def start(
        self,
        goal: NavigationGoal,
        done: Callable[[str, str, Mapping[str, Any] | None], None],
    ) -> bool:
        from geometry_msgs.msg import PoseStamped

        validation = dict(self._validate(goal))
        if not validation.get("ok", False):
            self._audit(
                {
                    "event": "navigation_goal_rejected_before_publish",
                    "wall_time": time.time(),
                    "goal": goal.to_dict(),
                    "validation": validation,
                }
            )
            return False
        with self._lock:
            if self._active is not None:
                return False
            self._active = {
                "goal": goal,
                "done": done,
                "started_mono": time.monotonic(),
                "started_wall": time.time(),
                "path_accepted": False,
                "path_accepted_wall": None,
            }

        message = PoseStamped()
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.header.frame_id = goal.frame_id
        message.pose.position.x = goal.x
        message.pose.position.y = goal.y
        message.pose.position.z = 0.0
        message.pose.orientation.z = math.sin(goal.yaw * 0.5)
        message.pose.orientation.w = math.cos(goal.yaw * 0.5)
        with self._lock:
            if self._active is not None:
                self._active["goal_stamp_sec"] = _stamp_sec(message)
        self.goal_publisher.publish(message)
        self._audit(
            {
                "event": "navigation_goal_published",
                "wall_time": time.time(),
                "goal": goal.to_dict(),
                "topic": self.goal_publisher.topic_name,
                "validation": validation,
            }
        )
        return True

    def active_snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active is None:
                return None
            active = self._active
            goal = active["goal"]
            return {
                "command_id": goal.command_id,
                "goal": goal.to_dict(),
                "started_wall": active["started_wall"],
                "elapsed_sec": time.monotonic() - active["started_mono"],
                "path_accepted": bool(active["path_accepted"]),
                "path_accepted_wall": active["path_accepted_wall"],
            }

    def observe_path(
        self,
        *,
        frame_id: str,
        points: list[tuple[float, float]],
        header_stamp_sec: float | None = None,
    ) -> None:
        with self._lock:
            active = self._active
            if active is None:
                return
            goal: NavigationGoal = active["goal"]
            if not points:
                # Empty paths are also emitted by cancellation.  A delayed
                # empty sample from the previous goal must not reject a newly
                # published goal; the bounded path-accept watchdog handles a
                # genuine planner rejection without that race.
                return
            else:
                endpoint_error = math.hypot(
                    points[-1][0] - goal.x,
                    points[-1][1] - goal.y,
                )
                goal_stamp_sec = active.get("goal_stamp_sec")
                path_is_current = bool(
                    header_stamp_sec is None
                    or goal_stamp_sec is None
                    or float(header_stamp_sec) + 1.0e-3 >= float(goal_stamp_sec)
                )
                if (
                    frame_id == goal.frame_id
                    and endpoint_error <= 0.20
                    and path_is_current
                ):
                    if not active["path_accepted"]:
                        active["path_accepted"] = True
                        active["path_accepted_wall"] = time.time()
                        active["path_accepted_mono"] = time.monotonic()
                        self._audit(
                            {
                                "event": "navigation_path_accepted",
                                "wall_time": time.time(),
                                "command_id": goal.command_id,
                                "path_frame_id": frame_id,
                                "path_points": len(points),
                                "endpoint_error_m": endpoint_error,
                                "path_header_stamp_sec": header_stamp_sec,
                                "goal_header_stamp_sec": goal_stamp_sec,
                            }
                        )
                elif not path_is_current:
                    self._audit(
                        {
                            "event": "stale_navigation_path_ignored",
                            "wall_time": time.time(),
                            "command_id": goal.command_id,
                            "path_header_stamp_sec": header_stamp_sec,
                            "goal_header_stamp_sec": goal_stamp_sec,
                        }
                    )
                return

    def observe_goal_reached(self) -> None:
        callback: Callable[[str, str, Mapping[str, Any] | None], None] | None = None
        metadata: dict[str, Any] = {}
        with self._lock:
            active = self._active
            if active is None or not active["path_accepted"]:
                return
            path_age = time.monotonic() - float(active["path_accepted_mono"])
            if path_age < self.goal_result_guard_sec:
                self._audit(
                    {
                        "event": "early_goal_reached_ignored",
                        "wall_time": time.time(),
                        "command_id": active["goal"].command_id,
                        "path_age_sec": path_age,
                        "minimum_path_age_sec": self.goal_result_guard_sec,
                    }
                )
                return
            goal: NavigationGoal = active["goal"]
            callback = active["done"]
            metadata = {
                "path_accepted_wall": active["path_accepted_wall"],
                "elapsed_sec": time.monotonic() - active["started_mono"],
            }
            self._active = None
        self._audit(
            {
                "event": "navigation_goal_reached",
                "wall_time": time.time(),
                "command_id": goal.command_id,
                **metadata,
            }
        )
        assert callback is not None
        callback("SUCCEEDED", "G1Pilot goal_reached=true", metadata)

    def _publish_cancel(self) -> None:
        from std_msgs.msg import Bool

        self.cancel_publisher.publish(Bool(data=True))

    def _finish_with_cancel(self, status: str, message: str) -> bool:
        with self._lock:
            active = self._active
            if active is None:
                return False
            self._active = None
        self._publish_cancel()
        goal: NavigationGoal = active["goal"]
        self._audit(
            {
                "event": "navigation_goal_cancel_published",
                "wall_time": time.time(),
                "command_id": goal.command_id,
                "status": status,
                "message": message,
            }
        )
        active["done"](
            status,
            message,
            {"elapsed_sec": time.monotonic() - active["started_mono"]},
        )
        return True

    def cancel(self, command_id: str) -> bool:
        with self._lock:
            active = self._active
            if active is None or active["goal"].command_id != str(command_id):
                return False
        return self._finish_with_cancel("CANCELED", "navigation cancellation requested")

    def abort(self, message: str) -> bool:
        return self._finish_with_cancel("ABORTED", message)

    def complete_at_inspection_hold(self, hold: Mapping[str, Any]) -> bool:
        """Stop planner corrections after the independent stable-arrival gate.

        The fine-inspection worker derives arrival from successive live
        ``map_T_base`` samples and only raises HOLD after the robot is inside
        tolerance and stationary.  That signal can race slightly ahead of
        G1Pilot's ``goal_reached`` boolean.  Cancel the planner to freeze the
        capture pose, but report the inspection leg as successful so the
        queue waits for HOLD -> released instead of retrying the same view.
        """

        with self._lock:
            active = self._active
            if active is None or active["goal"].source != "inspection":
                return False
            self._active = None
        self._publish_cancel()
        goal: NavigationGoal = active["goal"]
        metadata = {
            "elapsed_sec": time.monotonic() - active["started_mono"],
            "completion_source": "stable_map_pose_inspection_hold",
            "hold_phase": str(hold.get("phase") or ""),
        }
        self._audit(
            {
                "event": "navigation_inspection_hold_cancel_published",
                "wall_time": time.time(),
                "command_id": goal.command_id,
                **metadata,
            }
        )
        active["done"](
            "SUCCEEDED",
            "stable map pose reached; planner canceled for inspection hold",
            metadata,
        )
        return True

    def watchdog(self) -> None:
        with self._lock:
            active = self._active
            if active is None:
                return
            elapsed = time.monotonic() - active["started_mono"]
            path_accepted = bool(active["path_accepted"])
        if not path_accepted and elapsed > self.path_accept_timeout_sec:
            self.abort(
                f"no matching G1Pilot path within {self.path_accept_timeout_sec:.1f}s"
            )
        elif elapsed > self.goal_timeout_sec:
            self.abort(f"goal exceeded {self.goal_timeout_sec:.1f}s execution timeout")


class G1NavigationActiveNode(G1NavigationShadowNode):
    NODE_NAME = "g1_dream_navigation_active_bridge"

    def __init__(self, args: argparse.Namespace) -> None:
        # The shared subscription/queue initializer also constructs a shadow
        # backend which is replaced below before the executor ever spins.
        # Supply its inert constructor fields without exposing them as active
        # command-line options.
        args.simulate_result_after_sec = 0.0
        args.simulated_terminal_status = "SUCCEEDED"
        self._active_bridge_initializing = True
        self._locked_since_mono: float | None = None
        self._dispatch_enable_path = Path(args.dispatch_enable_file).expanduser().resolve()
        self._controller_ready_path = Path(args.controller_ready_file).expanduser().resolve()
        self._safety_request_count = 0
        self._inspection_completion_pending: dict[str, Any] | None = None
        self._inspection_hold_last: dict[str, Any] = {}
        self._fatal_interlock_reason = ""
        self._fatal_estop_requested = False
        super().__init__(args)

        from geometry_msgs.msg import PoseStamped
        from std_msgs.msg import Bool

        self.latest_sent_path = self.output_dir / "sent_goal_latest.json"
        self.goal_publisher = self.node.create_publisher(
            PoseStamped, args.goal_topic, 10
        )
        self.cancel_publisher = self.node.create_publisher(
            Bool, args.cancel_topic, 10
        )
        self.estop_request_publisher = self.node.create_publisher(
            Bool, args.emergency_stop_request_topic, 10
        )
        self.topics.update(
            {
                "goal": args.goal_topic,
                "cancel": args.cancel_topic,
                "emergency_stop_request": args.emergency_stop_request_topic,
            }
        )

        state_dir = self.output_dir / "state"
        self.backend = RosGoalBackend(
            node=self.node,
            goal_publisher=self.goal_publisher,
            cancel_publisher=self.cancel_publisher,
            readiness=self.readiness,
            validate=self._validate_goal,
            audit=self._backend_audit,
            path_accept_timeout_sec=args.path_accept_timeout_sec,
            goal_result_guard_sec=args.goal_result_guard_sec,
            goal_timeout_sec=args.goal_timeout_sec,
        )
        self.executor = NavigationExecutor(
            self.backend,
            state_dir / "executor.json",
            result_callback=self._on_executor_result,
        )
        self._active_bridge_initializing = False
        self._audit_event(
            "active_publishers_created",
            output_topics=list(ACTIVE_OUTPUT_TOPICS),
            cmd_vel_publisher_created=False,
            auto_enable_publisher_created=False,
            dispatch_enable_file=str(self._dispatch_enable_path),
            controller_ready_file=str(self._controller_ready_path),
            inspection_hold_file=str(args.inspection_hold_file or ""),
        )

    def _audit_event(self, event: str, **payload: Any) -> None:
        self.audit.write(
            {
                "schema_version": "g1_navigation_active_event/v1",
                "event": event,
                "active_motion_adapter": True,
                "wall_time": time.time(),
                **payload,
            }
        )

    def _backend_audit(self, payload: Mapping[str, Any]) -> None:
        record = {
            "schema_version": "g1_navigation_active_event/v1",
            "active_motion_adapter": True,
            **dict(payload),
        }
        self.audit.write(record)
        if record.get("event") == "navigation_goal_published":
            _atomic_json(self.latest_sent_path, record)
            with self._lock:
                self._last_dispatch = record

    def _subscription_count(self, topic: str) -> int:
        try:
            return len(self.node.get_subscriptions_info_by_topic(topic))
        except Exception:
            # A SIGINT can invalidate the ROS context before the final audit
            # snapshot is serialized.  Treat graph endpoints as unavailable;
            # shutdown safety is independently requested by the orchestrator.
            return 0

    def readiness(self) -> dict[str, Any]:
        now = time.monotonic()
        stream_summaries = {
            name: stream.summary(now_mono=now)
            for name, stream in self.streams.items()
        }
        with self._lock:
            snapshot = self._map
            pose = self._pose_xyt
            pose_frame = self._pose_frame
            emergency_stop = self._emergency_stop
            auto_enable = self._auto_enable
            endpoint_state = json.loads(json.dumps(self._endpoint_state))
            locked_nonzero = self._nonzero_cmd_while_locked_count
            revision = dict(self._map_revision)
            navigation_state = self._navigation_state

        bootstrap_reasons: list[str] = []
        for required in ("map", "pose", "scan", "emergency_stop", "auto_enable"):
            summary = stream_summaries[required]
            if summary["stale"]:
                bootstrap_reasons.append(f"{required}_missing_or_stale")
            elif not summary["rate_valid"]:
                bootstrap_reasons.append(f"{required}_rate_below_minimum")
        if snapshot is None:
            bootstrap_reasons.append("navigation_map_unavailable")
        if pose is None:
            bootstrap_reasons.append("robot_pose_unavailable")
        if snapshot is not None and pose_frame != snapshot.frame_id:
            bootstrap_reasons.append("pose_map_frame_mismatch")
        if snapshot is not None and pose is not None:
            obstacles, explored, _history, _planning = snapshot.planning_arrays(
                occupied_threshold=self.args.occupied_threshold,
                inflation_radius_m=self.args.inflation_radius_m,
            )
            start = snapshot.world_to_grid(float(pose[0]), float(pose[1]))
            if not snapshot.in_bounds(start):
                bootstrap_reasons.append("robot_outside_navigation_map")
            elif not bool((explored & ~obstacles)[start]):
                bootstrap_reasons.append(
                    "robot_in_unknown_obstacle_or_planner_inflation"
                )
        cmd_publishers = endpoint_state.get("inputs", {}).get("cmd_vel", [])
        if len(cmd_publishers) != 1:
            bootstrap_reasons.append("cmd_vel_publisher_count_not_one")
        goal_subscribers = self._subscription_count(self.args.goal_topic)
        cancel_subscribers = self._subscription_count(self.args.cancel_topic)
        if goal_subscribers < 1:
            bootstrap_reasons.append("goal_planner_subscription_missing")
        if cancel_subscribers < 1:
            bootstrap_reasons.append("cancel_planner_subscription_missing")
        if locked_nonzero > 0:
            bootstrap_reasons.append("nonzero_cmd_vel_observed_while_locked")
        if self._fatal_interlock_reason:
            bootstrap_reasons.append(self._fatal_interlock_reason)

        controller_ready = self._controller_ready_path.is_file()
        dispatch_enabled = self._dispatch_enable_path.is_file()
        motion_reasons = list(bootstrap_reasons)
        if not controller_ready:
            motion_reasons.append("token_controller_not_ready")
        if not dispatch_enabled:
            motion_reasons.append("full_stack_dispatch_gate_closed")
        if emergency_stop is not False:
            motion_reasons.append("emergency_stop_not_released")
        if auto_enable is not True:
            motion_reasons.append("auto_enable_not_armed")
        inspection_hold = self._refresh_inspection_hold()
        if inspection_hold.get("hold_position_required") is True:
            motion_reasons.append("fine_inspection_hold")
        if self._inspection_completion_pending is not None:
            motion_reasons.append("inspection_completion_handshake_pending")

        return {
            "ok": not motion_reasons,
            "reasons": motion_reasons,
            "bootstrap_ok": not bootstrap_reasons,
            "bootstrap_reasons": bootstrap_reasons,
            "startup_locked": emergency_stop is True and auto_enable is False,
            "active_motion_adapter": True,
            "transport": "ros2_pose_stamped",
            "goal_publisher_created": hasattr(self, "goal_publisher"),
            "cmd_vel_publisher_created": False,
            "auto_enable_publisher_created": False,
            "controller_ready": controller_ready,
            "dispatch_enabled": dispatch_enabled,
            "emergency_stop": emergency_stop,
            "auto_enable": auto_enable,
            "nonzero_cmd_vel_while_locked_count": locked_nonzero,
            "map_session_id": revision.get("map_session_id"),
            "map_revision": revision.get("map_revision"),
            "map_content_sha256": revision.get("content_sha256"),
            "map_frame_id": snapshot.frame_id if snapshot else None,
            "pose_frame_id": pose_frame or None,
            "navigation_state": navigation_state,
            "navigation_state_observed": navigation_state is not None,
            "streams": stream_summaries,
            "cmd_vel_publisher_count": len(cmd_publishers),
            "goal_subscription_count": goal_subscribers,
            "cancel_subscription_count": cancel_subscribers,
            "inspection_hold": inspection_hold,
        }

    def _read_inspection_hold(self) -> dict[str, Any]:
        raw = str(self.args.inspection_hold_file or "").strip()
        if not raw:
            return {}
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "hold_position_required": True,
                "phase": "hold_state_unreadable",
                "fail_closed": True,
                "error": repr(exc),
            }
        if not isinstance(payload, dict):
            return {
                "hold_position_required": True,
                "phase": "hold_state_invalid",
                "fail_closed": True,
            }
        return payload

    def _refresh_inspection_hold(self) -> dict[str, Any]:
        hold = self._read_inspection_hold()
        signature = json.dumps(hold, sort_keys=True, ensure_ascii=False)
        previous_signature = json.dumps(
            self._inspection_hold_last, sort_keys=True, ensure_ascii=False
        )
        if signature != previous_signature:
            self._inspection_hold_last = dict(hold)
            self._audit_event("inspection_hold_changed", hold=hold)

        pending = self._inspection_completion_pending
        if pending is None:
            return hold
        required = hold.get("hold_position_required") is True
        if required:
            pending["hold_seen"] = True
        elif pending.get("hold_seen") and str(hold.get("phase") or "") in {
            "released",
            "stopped",
        }:
            self._audit_event(
                "inspection_completion_handshake_released",
                command_id=pending["command_id"],
                elapsed_sec=time.monotonic() - pending["started_mono"],
            )
            self._inspection_completion_pending = None
        elif (
            not pending.get("hold_seen")
            and time.monotonic() - pending["started_mono"]
            > float(self.args.inspection_hold_start_timeout_sec)
        ):
            self._fatal_interlock_reason = "inspection_hold_handshake_timeout"
        return hold

    def _on_bool(self, stream: str, message: Any, attribute: str) -> None:
        super()._on_bool(stream, message, attribute)
        if stream not in {"emergency_stop", "auto_enable"}:
            return
        with self._lock:
            locked = self._emergency_stop is True or self._auto_enable is False
            if locked and self._locked_since_mono is None:
                self._locked_since_mono = time.monotonic()
            elif not locked:
                self._locked_since_mono = None

    def _on_cmd_vel(self, message: Any) -> None:
        started = time.monotonic()
        receive_wall = time.time()
        values = {
            "linear_x": float(message.linear.x),
            "linear_y": float(message.linear.y),
            "linear_z": float(message.linear.z),
            "angular_x": float(message.angular.x),
            "angular_y": float(message.angular.y),
            "angular_z": float(message.angular.z),
        }
        maximum = max(abs(value) for value in values.values())
        violation = False
        with self._lock:
            self._last_cmd_max_abs = maximum
            if maximum > float(self.args.cmd_vel_zero_epsilon):
                self._nonzero_cmd_total += 1
                if (
                    self._locked_since_mono is not None
                    and started - self._locked_since_mono
                    >= float(self.args.locked_command_grace_sec)
                ):
                    self._nonzero_cmd_while_locked_count += 1
                    violation = True
        timing = self._record_stream(
            "cmd_vel",
            receive_wall=receive_wall,
            receive_mono=started,
            header_stamp=None,
            processing_start_mono=started,
        )
        self._audit_event(
            "topic_sample",
            stream="cmd_vel",
            topic=self.topics["cmd_vel"],
            receive_wall_time=receive_wall,
            timing=timing,
            values=values,
            maximum_absolute_component=maximum,
            nonzero=maximum > float(self.args.cmd_vel_zero_epsilon),
            locked_violation=violation,
        )

    def _on_path(self, message: Any) -> None:
        super()._on_path(message)
        points = [
            (float(item.pose.position.x), float(item.pose.position.y))
            for item in message.poses
        ]
        backend = getattr(self, "backend", None)
        if isinstance(backend, RosGoalBackend):
            backend.observe_path(
                frame_id=str(message.header.frame_id or ""),
                points=points,
                header_stamp_sec=_stamp_sec(message),
            )

    def _on_goal_reached(self, message: Any) -> None:
        super()._on_goal_reached(message)
        backend = getattr(self, "backend", None)
        if bool(message.data) and isinstance(backend, RosGoalBackend):
            backend.observe_goal_reached()

    def _on_executor_result(self, result: dict[str, Any]) -> None:
        self._audit_event("active_executor_result", result=result)
        if (
            self.args.require_inspection_hold_handshake
            and result.get("source") == "inspection"
            and result.get("status") == "SUCCEEDED"
        ):
            self._inspection_completion_pending = {
                "command_id": result.get("command_id"),
                "started_mono": time.monotonic(),
                "started_wall": time.time(),
                "hold_seen": False,
            }
            self._audit_event(
                "inspection_completion_handshake_started",
                command_id=result.get("command_id"),
            )
        try:
            self.arbiter.finish(result)
        except ValueError as exc:
            self._audit_event(
                "active_executor_result_unmatched", result=result, error=repr(exc)
            )

    def _dispatch_next(self) -> None:
        if self.executor.snapshot().get("active") is not None:
            return
        if not self.readiness()["ok"]:
            return
        command = self.arbiter.next_for_dispatch()
        if command is None:
            return
        payload = navigation_payload_from_command(command)
        try:
            response = self.executor.submit(payload)
            self._audit_event(
                "active_dispatch_response",
                command_id=command["command_id"],
                response=response,
            )
            if response.get("accepted"):
                self.arbiter.mark_active(command["command_id"], response=response)
            elif isinstance(self.arbiter.snapshot().get("active"), dict):
                self.arbiter.finish(
                    {
                        "command_id": command["command_id"],
                        "status": "REJECTED",
                        "message": str(response.get("message") or "active bridge rejected"),
                    }
                )
        except Exception as exc:
            self._audit_event(
                "active_dispatch_exception",
                command_id=command.get("command_id"),
                error=repr(exc),
            )
            if isinstance(self.arbiter.snapshot().get("active"), dict):
                self.arbiter.finish(
                    {
                        "command_id": command["command_id"],
                        "status": "REJECTED",
                        "message": repr(exc),
                    }
                )

    def request_emergency_stop(self, reason: str) -> bool:
        from std_msgs.msg import Bool

        self._safety_request_count += 1
        try:
            for _ in range(3):
                self.estop_request_publisher.publish(Bool(data=True))
                time.sleep(0.03)
        except Exception as exc:
            self._audit_event(
                "emergency_stop_request_unavailable",
                reason=reason,
                request_count=self._safety_request_count,
                error=repr(exc),
            )
            return False
        self._audit_event(
            "emergency_stop_requested",
            reason=reason,
            request_count=self._safety_request_count,
        )
        return True

    def _queue_tick(self) -> None:
        self._discover_handoff()
        self._generate_frontier()
        self.backend.watchdog()
        inspection_hold = self._refresh_inspection_hold()
        if self._fatal_interlock_reason:
            if not self._fatal_estop_requested:
                self._fatal_estop_requested = True
                self.request_emergency_stop(self._fatal_interlock_reason)
            return
        executor_active = self.executor.snapshot().get("active")
        if executor_active is not None:
            arbiter_active = self.arbiter.snapshot().get("active")
            hold_target = (
                inspection_hold.get("target_object")
                if isinstance(inspection_hold.get("target_object"), dict)
                else {}
            )
            active_target = (
                arbiter_active.get("target_object")
                if isinstance(arbiter_active, dict)
                and isinstance(arbiter_active.get("target_object"), dict)
                else {}
            )
            hold_target_id = str(hold_target.get("object_id") or "").strip()
            active_target_id = str(active_target.get("object_id") or "").strip()
            matching_inspection_hold = bool(
                inspection_hold.get("hold_position_required") is True
                and isinstance(arbiter_active, dict)
                and arbiter_active.get("source") == "inspection"
                and hold_target_id
                and hold_target_id == active_target_id
            )
            if matching_inspection_hold:
                if self.backend.complete_at_inspection_hold(inspection_hold):
                    self._audit_event(
                        "inspection_arrival_hold_accepted",
                        command_id=arbiter_active.get("command_id"),
                        target_object_id=hold_target_id,
                        hold=inspection_hold,
                    )
                return
            readiness = self.readiness()
            if not readiness["ok"]:
                reasons = list(readiness["reasons"])
                self.backend.abort("active navigation interlock lost: " + ",".join(reasons))
                hard_faults = [
                    reason
                    for reason in reasons
                    if reason
                    not in {
                        "emergency_stop_not_released",
                        "auto_enable_not_armed",
                    }
                ]
                if hard_faults:
                    self.request_emergency_stop(
                        "active navigation health gate lost: " + ",".join(hard_faults)
                    )
                return
        self._dispatch_next()

    def summary(self, *, final: bool = False) -> dict[str, Any]:
        with self._lock:
            snapshot = self._map
            pose = self._pose_xyt
            revision = dict(self._map_revision)
            safety = {
                "emergency_stop": self._emergency_stop,
                "auto_enable": self._auto_enable,
                "last_cmd_vel_max_abs": self._last_cmd_max_abs,
                "nonzero_cmd_vel_total": self._nonzero_cmd_total,
                "nonzero_cmd_vel_while_locked_count": self._nonzero_cmd_while_locked_count,
                "emergency_stop_request_count": self._safety_request_count,
            }
            path = {
                "points": self._path_points,
                "length_m": self._path_length_m,
                "goal_reached": self._goal_reached,
                "navigation_state": self._navigation_state,
            }
            last_dispatch = json.loads(json.dumps(self._last_dispatch))
        return {
            "schema_version": "g1_navigation_active_summary/v1",
            "active_motion_adapter": True,
            "final": bool(final),
            "motion_authorized_by_operator_only": True,
            "publishes": list(ACTIVE_OUTPUT_TOPICS),
            "does_not_publish": ["/g1pilot/cmd_vel", "/g1pilot/auto_enable"],
            "started_wall_time": self._start_wall,
            "updated_wall_time": time.time(),
            "elapsed_sec": time.monotonic() - self._start_mono,
            "environment": {
                "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
                "ros_localhost_only": os.environ.get("ROS_LOCALHOST_ONLY"),
                "rmw_implementation": os.environ.get("RMW_IMPLEMENTATION"),
            },
            "topics": self.topics,
            "readiness": self.readiness(),
            "map": ({**snapshot.metadata(), **revision} if snapshot else None),
            "pose": {"frame_id": self._pose_frame, "xyt": list(pose)}
            if pose is not None
            else None,
            "safety": safety,
            "path": path,
            "navigation_queue": self.arbiter.snapshot(),
            "navigation_executor": self.executor.snapshot(),
            "backend_active": self.backend.active_snapshot(),
            "last_sent_goal": last_dispatch or None,
            "gates": {
                "controller_ready_file": str(self._controller_ready_path),
                "dispatch_enable_file": str(self._dispatch_enable_path),
                "inspection_hold_file": str(self.args.inspection_hold_file or ""),
                "inspection_completion_pending": self._inspection_completion_pending,
                "fatal_interlock_reason": self._fatal_interlock_reason or None,
            },
            "artifacts": {
                "events_jsonl": str(self.audit.path),
                "summary_json": str(self.summary_path),
                "sent_goal_latest_json": str(self.latest_sent_path),
            },
        }

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.backend.abort("active bridge shutdown")
            self.request_emergency_stop("active bridge shutdown")
        finally:
            super().close()


def main() -> None:
    args = parse_args()
    if int(args.occupied_threshold) < 1 or int(args.occupied_threshold) > 100:
        raise SystemExit("--occupied-threshold must be in [1, 100]")
    if float(args.inflation_radius_m) < 0.0:
        raise SystemExit("--inflation-radius-m must be non-negative")
    if float(args.duration_sec) < 0.0:
        raise SystemExit("--duration-sec must be non-negative")
    if float(args.path_accept_timeout_sec) <= 0.0:
        raise SystemExit("--path-accept-timeout-sec must be positive")
    if float(args.goal_result_guard_sec) < 0.0:
        raise SystemExit("--goal-result-guard-sec must be non-negative")
    if float(args.goal_timeout_sec) <= float(args.path_accept_timeout_sec):
        raise SystemExit("--goal-timeout-sec must exceed --path-accept-timeout-sec")

    try:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
    except ImportError as exc:
        raise SystemExit(
            "rclpy is unavailable; source /opt/ros/humble/setup.bash and use /usr/bin/python3"
        ) from exc

    rclpy.init()
    app: G1NavigationActiveNode | None = None
    executor = MultiThreadedExecutor(num_threads=4)
    try:
        app = G1NavigationActiveNode(args)
        executor.add_node(app.node)
        deadline = (
            time.monotonic() + float(args.duration_sec)
            if float(args.duration_sec) > 0.0
            else None
        )
        print(
            "[g1-navigation-active] high-level goal adapter started; "
            "waiting for all safety/dispatch gates",
            flush=True,
        )
        print(f"[g1-navigation-active] output={app.output_dir}", flush=True)
        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            executor.spin_once(timeout_sec=0.20)
    except KeyboardInterrupt:
        pass
    finally:
        if app is not None:
            app.close()
        executor.shutdown(timeout_sec=2.0)
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
