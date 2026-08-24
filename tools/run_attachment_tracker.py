#!/usr/bin/env python3
"""Fuse confirmed grasp/release events with hand poses and object states."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.attachment_manager import (  # noqa: E402
    AttachmentManager,
    G1HandPoseSnapshot,
    g1_fk_hand_poses,
)
from dream.twin.frame_conventions import validate_rigid_transform  # noqa: E402
from dream.twin.schemas import ObjectTwinState, TrackingState  # noqa: E402
from dream.twin.sim_map_calibration import SimMapCalibration  # noqa: E402


MANIPULATION_SCHEMA = "dream/grasp-lifecycle/v1"


def validate_message(value: dict) -> tuple[str, int, np.ndarray | None]:
    if value.get("schema_version") != MANIPULATION_SCHEMA:
        raise ValueError("unsupported grasp lifecycle schema")
    event_type = str(value.get("type") or "")
    if event_type not in {
        "GRASP_SUCCESS",
        "GRASP_FAILED",
        "HAND_POSE",
        "RELEASE_SUCCESS",
        "DROP_DETECTED",
    }:
        raise ValueError(f"unsupported manipulation event type: {event_type}")
    stamp_ns = int(value["stamp_ns"])
    if stamp_ns < 0:
        raise ValueError("stamp_ns must be non-negative")
    transform_value = value.get("map_T_hand")
    transform = (
        None
        if transform_value is None
        else validate_rigid_transform(
            np.asarray(transform_value, dtype=np.float64), "map_T_hand"
        )
    )
    return event_type, stamp_ns, transform


def append(stream, value: dict) -> None:
    stream.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-state-endpoint", required=True)
    parser.add_argument("--manipulation-endpoint", required=True)
    parser.add_argument(
        "--manipulation-transport",
        choices=["pull", "sub"],
        default="pull",
        help=(
            "pull binds a reliable queued input for controller PUSH messages; "
            "sub is legacy best-effort PUB/SUB"
        ),
    )
    parser.add_argument("--output-state-endpoint", required=True)
    parser.add_argument("--output-event-endpoint", required=True)
    parser.add_argument(
        "--fk-subscribe-endpoint",
        default="",
        help="Verified G1 FK stream from the read-only OmniGibson articulation mirror.",
    )
    parser.add_argument("--sim-map-calibration", type=Path)
    parser.add_argument("--require-fk", action="store_true")
    parser.add_argument("--require-live-fk", action="store_true")
    parser.add_argument("--fk-max-age-sec", type=float, default=0.5)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--start-event-seq", type=int, default=1_000_000)
    parser.add_argument("--max-messages", type=int, default=0)
    parser.add_argument("--idle-timeout-sec", type=float, default=0.0)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.require_fk and not args.fk_subscribe_endpoint:
        parser.error("--require-fk requires --fk-subscribe-endpoint")
    if args.require_live_fk and not args.require_fk:
        parser.error("--require-live-fk requires --require-fk")
    if args.fk_subscribe_endpoint and args.sim_map_calibration is None:
        parser.error("--fk-subscribe-endpoint requires --sim-map-calibration")
    if args.fk_max_age_sec <= 0.0:
        parser.error("--fk-max-age-sec must be positive")
    calibration = (
        None
        if args.sim_map_calibration is None
        else SimMapCalibration.load(args.sim_map_calibration.expanduser().resolve())
    )

    context = zmq.Context()
    state_sub = context.socket(zmq.SUB)
    state_sub.setsockopt(zmq.SUBSCRIBE, b"")
    state_sub.connect(args.input_state_endpoint)
    if args.manipulation_transport == "pull":
        manipulation_sub = context.socket(zmq.PULL)
        manipulation_sub.bind(args.manipulation_endpoint)
    else:
        manipulation_sub = context.socket(zmq.SUB)
        manipulation_sub.setsockopt(zmq.SUBSCRIBE, b"")
        manipulation_sub.connect(args.manipulation_endpoint)
    state_pub = context.socket(zmq.PUB)
    state_pub.bind(args.output_state_endpoint)
    event_pub = context.socket(zmq.PUB)
    event_pub.bind(args.output_event_endpoint)
    poller = zmq.Poller()
    poller.register(state_sub, zmq.POLLIN)
    poller.register(manipulation_sub, zmq.POLLIN)
    fk_sub = None
    if args.fk_subscribe_endpoint:
        fk_sub = context.socket(zmq.SUB)
        fk_sub.setsockopt(zmq.SUBSCRIBE, b"")
        fk_sub.setsockopt(zmq.RCVHWM, 2)
        fk_sub.setsockopt(zmq.CONFLATE, 1)
        fk_sub.connect(args.fk_subscribe_endpoint)
        poller.register(fk_sub, zmq.POLLIN)

    manager = AttachmentManager()
    latest_states: dict[str, ObjectTwinState] = {}
    next_state_seq: dict[str, int] = {}
    release_pending: dict[str, int] = {}
    latest_fk: G1HandPoseSnapshot | None = None
    latest_fk_received_at = 0.0
    next_event_seq = int(args.start_event_seq)
    processed = 0
    rejected_inputs = 0
    fk_received = 0
    fk_rejected = 0
    live_fk_received = 0
    carried_states = 0
    attach_events = 0
    detach_events = 0
    failed_grasps = 0
    detected_drops = 0
    visual_relocalizations = 0
    support_repairs = 0
    visual_states_suppressed_while_attached = 0
    explicit_map_hand_poses_consumed = 0
    fk_applied_stamps_ns: list[int] = []
    last_activity = time.monotonic()
    stop = {"value": False}

    def request_stop(_signum, _frame):
        stop["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def publish_state(stream, state: ObjectTwinState) -> None:
        value = state.to_dict()
        value["producer_finished_ns"] = time.time_ns()
        state_pub.send_json(value)
        append(stream, value)

    def resolve_hand_pose(
        value: dict, explicit_map_T_hand: np.ndarray | None
    ) -> tuple[str, np.ndarray, str]:
        nonlocal explicit_map_hand_poses_consumed
        requested_link = str(value.get("attachment_link") or "right_gripper")
        if latest_fk is not None:
            age = time.monotonic() - latest_fk_received_at
            if age > args.fk_max_age_sec:
                raise ValueError(f"latest G1 FK is stale ({age:.3f}s)")
            link, transform = latest_fk.resolve(requested_link)
            return link, transform, f"g1_fk_state_seq:{latest_fk.state_seq}"
        if args.require_fk:
            raise ValueError("no verified G1 FK is available")
        if explicit_map_T_hand is None:
            raise ValueError("legacy mode requires map_T_hand")
        explicit_map_hand_poses_consumed += 1
        return requested_link, explicit_map_T_hand, "legacy_explicit_map_T_hand"

    with (args.output_dir / "states.jsonl").open("x", encoding="utf-8") as states_log, (
        args.output_dir / "events.jsonl"
    ).open("x", encoding="utf-8") as events_log, (
        args.output_dir / "inputs.jsonl"
    ).open("x", encoding="utf-8") as inputs_log, (
        args.output_dir / "errors.jsonl"
    ).open("x", encoding="utf-8") as errors_log:
        try:
            while not stop["value"] and (args.max_messages <= 0 or processed < args.max_messages):
                ready = dict(poller.poll(200))
                if not ready:
                    if args.idle_timeout_sec > 0 and time.monotonic() - last_activity >= args.idle_timeout_sec:
                        break
                    continue
                if state_sub in ready:
                    value = state_sub.recv_json()
                    append(inputs_log, {"channel": "object_state", "payload": value})
                    try:
                        state = ObjectTwinState.from_dict(value)
                        next_state_seq[state.object_id] = max(
                            next_state_seq.get(state.object_id, state.seq), state.seq
                        )
                        if manager.is_attached(state.object_id):
                            visual_states_suppressed_while_attached += 1
                        else:
                            output_seq = next_state_seq[state.object_id]
                            tracking_state = state.tracking_state
                            if state.object_id in release_pending:
                                if (
                                    state.tracking_state
                                    in {TrackingState.TRACKING, TrackingState.DETECTED, TrackingState.PLACED}
                                    and state.visible_ratio > 0.0
                                ):
                                    visual_relocalizations += 1
                                    if state.parent_id is not None:
                                        tracking_state = TrackingState.PLACED
                                        support_repairs += 1
                                        release_pending.pop(state.object_id, None)
                                    else:
                                        tracking_state = TrackingState.RELEASE_PENDING
                                else:
                                    tracking_state = TrackingState.RELEASE_PENDING
                            state = replace(
                                state,
                                seq=output_seq,
                                tracking_state=tracking_state,
                                attachment_link=None,
                            )
                            latest_states[state.object_id] = state
                            next_state_seq[state.object_id] = output_seq + 1
                            publish_state(states_log, state)
                    except Exception as exc:
                        rejected_inputs += 1
                        append(
                            errors_log,
                            {
                                "channel": "object_state",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "stamp_ns": time.time_ns(),
                            },
                        )
                    processed += 1
                    last_activity = time.monotonic()
                if fk_sub is not None and fk_sub in ready:
                    value = fk_sub.recv_json()
                    append(inputs_log, {"channel": "g1_fk", "payload": value})
                    try:
                        assert calibration is not None
                        snapshot = g1_fk_hand_poses(value, calibration.sim_T_map)
                        if args.require_live_fk and snapshot.source != "unitree_sdk2py_read_only":
                            raise ValueError(f"non-live G1 FK source rejected: {snapshot.source}")
                        latest_fk = snapshot
                        latest_fk_received_at = time.monotonic()
                        fk_received += 1
                        live_fk_received += int(snapshot.source == "unitree_sdk2py_read_only")
                        fk_applied_stamps_ns.append(snapshot.applied_ns)
                        for object_id, record in manager.snapshot().items():
                            _link, map_T_hand = snapshot.resolve(record["attachment_link"])
                            state = manager.update_from_hand(
                                object_id,
                                map_T_hand=map_T_hand,
                                seq=next_state_seq[object_id],
                                stamp_ns=snapshot.applied_ns,
                            )
                            next_state_seq[object_id] += 1
                            latest_states[object_id] = state
                            publish_state(states_log, state)
                            carried_states += 1
                    except Exception as exc:
                        fk_rejected += 1
                        append(
                            errors_log,
                            {
                                "channel": "g1_fk",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "stamp_ns": time.time_ns(),
                            },
                        )
                    processed += 1
                    last_activity = time.monotonic()
                if manipulation_sub in ready:
                    value = manipulation_sub.recv_json()
                    append(inputs_log, {"channel": "manipulation", "payload": value})
                    try:
                        event_type, stamp_ns, explicit_transform = validate_message(value)
                        object_id = str(value.get("object_id") or "")
                        if event_type == "GRASP_FAILED":
                            failed_grasps += 1
                            append(
                                events_log,
                                {
                                    "message_type": "GRASP_FAILED_AUDIT",
                                    "object_id": object_id or None,
                                    "stamp_ns": stamp_ns,
                                    "reason": value.get("reason"),
                                },
                            )
                        elif event_type == "GRASP_SUCCESS":
                            if object_id not in latest_states:
                                raise ValueError(
                                    f"no current object state for grasped object {object_id}"
                                )
                            attachment_link, map_T_hand, pose_authority = resolve_hand_pose(
                                value, explicit_transform
                            )
                            event, state = manager.attach(
                                latest_states[object_id],
                                map_T_hand=map_T_hand,
                                attachment_link=attachment_link,
                                event_seq=next_event_seq,
                                event_stamp_ns=stamp_ns,
                            )
                            next_event_seq += 1
                            next_state_seq[object_id] = max(
                                next_state_seq.get(object_id, 0), state.seq + 1
                            )
                            latest_states[object_id] = state
                            event_value = event.to_dict()
                            event_value["pose_authority"] = pose_authority
                            event_pub.send_json(event.to_dict())
                            publish_state(states_log, state)
                            append(events_log, event_value)
                            attach_events += 1
                        elif event_type == "HAND_POSE":
                            if latest_fk is not None:
                                # FK is consumed continuously above; controller
                                # HAND_POSE ticks are accepted but never override it.
                                append(
                                    events_log,
                                    {
                                        "message_type": "HAND_POSE_TICK_AUDIT",
                                        "stamp_ns": stamp_ns,
                                        "pose_authority": f"g1_fk_state_seq:{latest_fk.state_seq}",
                                    },
                                )
                            else:
                                _link, map_T_hand, pose_authority = resolve_hand_pose(
                                    value, explicit_transform
                                )
                                target_ids = (
                                    [object_id] if object_id else list(manager.snapshot())
                                )
                                for target_id in target_ids:
                                    state = manager.update_from_hand(
                                        target_id,
                                        map_T_hand=map_T_hand,
                                        seq=next_state_seq[target_id],
                                        stamp_ns=stamp_ns,
                                    )
                                    next_state_seq[target_id] += 1
                                    latest_states[target_id] = state
                                    publish_state(states_log, state)
                                    carried_states += 1
                        elif event_type in {"RELEASE_SUCCESS", "DROP_DETECTED"}:
                            _link, map_T_hand, pose_authority = resolve_hand_pose(
                                value, explicit_transform
                            )
                            release_reason = (
                                "drop_detected"
                                if event_type == "DROP_DETECTED"
                                else "confirmed_release"
                            )
                            event, state = manager.detach(
                                object_id,
                                map_T_hand=map_T_hand,
                                seq=next_state_seq[object_id],
                                event_seq=next_event_seq,
                                stamp_ns=stamp_ns,
                                provisional_parent_id=value.get("provisional_parent_id"),
                                release_reason=release_reason,
                            )
                            next_event_seq += 1
                            next_state_seq[object_id] += 1
                            latest_states[object_id] = state
                            release_pending[object_id] = stamp_ns
                            event_value = event.to_dict()
                            event_value["pose_authority"] = pose_authority
                            event_pub.send_json(event.to_dict())
                            publish_state(states_log, state)
                            append(events_log, event_value)
                            detach_events += 1
                            detected_drops += int(event_type == "DROP_DETECTED")
                    except Exception as exc:
                        rejected_inputs += 1
                        append(
                            errors_log,
                            {
                                "channel": "manipulation",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "stamp_ns": time.time_ns(),
                            },
                        )
                    processed += 1
                    last_activity = time.monotonic()
        finally:
            sockets = [state_sub, manipulation_sub, state_pub, event_pub]
            if fk_sub is not None:
                sockets.append(fk_sub)
            for socket in sockets:
                socket.close(linger=0)
            context.term()
    fk_duration_sec = (
        0.0
        if len(fk_applied_stamps_ns) < 2
        else (fk_applied_stamps_ns[-1] - fk_applied_stamps_ns[0]) * 1.0e-9
    )
    fk_verified = (
        not args.require_fk
        or (
            fk_received > 0
            and fk_rejected == 0
            and (not args.require_live_fk or live_fk_received == fk_received)
        )
    )
    report = {
        "schema_version": "dream/attachment-tracker-report/v1",
        "status": "PASS" if rejected_inputs == 0 and fk_verified else "FAIL",
        "processed_messages": processed,
        "rejected_inputs": rejected_inputs,
        "remaining_attachments": manager.snapshot(),
        "release_pending_objects": sorted(release_pending),
        "next_event_seq": next_event_seq,
        "output_dir": str(args.output_dir.resolve()),
        "input_authority": (
            "confirmed_grasp_release_plus_verified_g1_fk"
            if args.fk_subscribe_endpoint
            else "legacy_confirmed_grasp_release_plus_explicit_map_T_hand"
        ),
        "manipulation_transport": args.manipulation_transport,
        "fk_endpoint": args.fk_subscribe_endpoint or None,
        "require_fk": args.require_fk,
        "require_live_fk": args.require_live_fk,
        "fk_verified": fk_verified,
        "fk_received": fk_received,
        "fk_rejected": fk_rejected,
        "live_fk_received": live_fk_received,
        "measured_fk_hz": (
            None
            if fk_duration_sec <= 0.0
            else max(0, fk_received - 1) / fk_duration_sec
        ),
        "attach_events": attach_events,
        "carried_states": carried_states,
        "detach_events": detach_events,
        "failed_grasps": failed_grasps,
        "detected_drops": detected_drops,
        "visual_relocalizations": visual_relocalizations,
        "support_repairs": support_repairs,
        "visual_states_suppressed_while_attached": visual_states_suppressed_while_attached,
        "explicit_map_hand_poses_consumed": explicit_map_hand_poses_consumed,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
