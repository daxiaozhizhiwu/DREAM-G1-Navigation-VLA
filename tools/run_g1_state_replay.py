#!/usr/bin/env python3
"""Publish a labeled mock or recorded G1 state stream for offline acceptance."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.g1_state import G1_29_BODY_JOINT_NAMES, G1State, JointBlock, RootPose  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind-endpoint", default="tcp://127.0.0.1:56030")
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--duration-sec", type=float, default=20.0)
    parser.add_argument("--publish-hz", type=float, default=50.0)
    parser.add_argument("--record-jsonl", type=Path)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--root-offset-m", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    args = parser.parse_args()
    if args.publish_hz <= 0.0:
        parser.error("--publish-hz must be positive")
    return args


def mock_state(
    seq: int,
    stamp_ns: int,
    elapsed: float,
    *,
    root_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> G1State:
    q = np.zeros(len(G1_29_BODY_JOINT_NAMES), dtype=np.float64)
    dq = np.zeros_like(q)
    leg_omega = 2.0 * math.pi * 0.22
    leg_phase = leg_omega * elapsed
    for base, phase_sign in ((0, 1.0), (6, -1.0)):
        swing = math.sin(leg_phase) * phase_sign
        swing_velocity = leg_omega * math.cos(leg_phase) * phase_sign
        q[base + 0] = 0.16 * swing
        q[base + 1] = 0.05 * math.sin(leg_phase * 0.5) * phase_sign
        q[base + 3] = 0.20 * (0.5 + 0.5 * swing)
        q[base + 4] = -0.16 * swing - 0.10 * (0.5 + 0.5 * swing)
        dq[base + 0] = 0.16 * swing_velocity
        dq[base + 1] = 0.025 * leg_omega * math.cos(leg_phase * 0.5) * phase_sign
        dq[base + 3] = 0.10 * swing_velocity
        dq[base + 4] = -0.16 * swing_velocity - 0.05 * swing_velocity
    frequencies = (0.17, 0.23, 0.31)
    for offset, joint_index in enumerate(range(12, 29)):
        frequency = frequencies[offset % len(frequencies)]
        amplitude = 0.10 if joint_index < 15 else 0.35
        phase = offset * 0.37
        q[joint_index] = amplitude * math.sin(2.0 * math.pi * frequency * elapsed + phase)
        dq[joint_index] = amplitude * 2.0 * math.pi * frequency * math.cos(
            2.0 * math.pi * frequency * elapsed + phase
        )
    hand_phase = 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.20 * elapsed)
    left_q = np.asarray([0.45, 0.70, 0.45, -0.6, -0.5, -0.55, -0.50]) * hand_phase
    right_q = -np.asarray([0.45, 0.70, 0.45, -0.6, -0.5, -0.55, -0.50]) * (1.0 - hand_phase)
    yaw = 0.35 * math.sin(2.0 * math.pi * 0.07 * elapsed)
    root = RootPose(
        frame_id="mock_map",
        position_m=(
            root_offset_m[0] + 0.35 * math.sin(2.0 * math.pi * 0.05 * elapsed),
            root_offset_m[1] + 0.12 * math.sin(2.0 * math.pi * 0.09 * elapsed),
            root_offset_m[2] + 0.80,
        ),
        quaternion_xyzw=(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)),
        source="mock",
        stamp_ns=stamp_ns,
    )
    return G1State(
        seq=seq,
        source_wall_ns=stamp_ns,
        sent_wall_ns=stamp_ns,
        body=JointBlock(tuple(q), tuple(dq), stamp_ns),
        left_hand=JointBlock(tuple(left_q), (0.0,) * 7, stamp_ns),
        right_hand=JointBlock(tuple(right_q), (0.0,) * 7, stamp_ns),
        root_pose=root,
        imu_quaternion_xyzw=root.quaternion_xyzw,
        source="synthetic_mock",
        lowstate_tick=seq,
    )


def recorded_states(path: Path) -> Iterator[G1State]:
    with path.expanduser().resolve().open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield G1State.from_dict(json.loads(line))


def main() -> int:
    args = parse_args()
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.SNDHWM, 2)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.bind(args.bind_endpoint)
    record = None
    if args.record_jsonl is not None:
        args.record_jsonl.parent.mkdir(parents=True, exist_ok=True)
        record = args.record_jsonl.open("x", encoding="utf-8")
    print(json.dumps({"event": "mock_g1_state_replay_started", "endpoint": args.bind_endpoint}), flush=True)
    started = time.monotonic()
    seq = 0
    try:
        time.sleep(0.5)  # PUB/SUB slow joiner allowance for deterministic smoke tests.
        if args.input_jsonl is None:
            interval = 1.0 / args.publish_hz
            while time.monotonic() - started < args.duration_sec:
                loop_started = time.monotonic()
                state = mock_state(
                    seq,
                    time.time_ns(),
                    loop_started - started,
                    root_offset_m=tuple(args.root_offset_m),
                )
                payload = state.to_dict()
                publisher.send_json(payload)
                if record is not None:
                    record.write(json.dumps(payload, separators=(",", ":")) + "\n")
                seq += 1
                time.sleep(max(0.0, interval - (time.monotonic() - loop_started)))
        else:
            while True:
                any_sent = False
                for state in recorded_states(args.input_jsonl):
                    any_sent = True
                    payload = state.to_dict()
                    payload["source"] = "recorded_replay"
                    payload["seq"] = seq
                    payload["sent_wall_ns"] = time.time_ns()
                    publisher.send_json(payload)
                    if record is not None:
                        record.write(json.dumps(payload, separators=(",", ":")) + "\n")
                    seq += 1
                    time.sleep(1.0 / args.publish_hz)
                if not args.loop or not any_sent:
                    break
    finally:
        if record is not None:
            record.flush()
            record.close()
        publisher.close(linger=0)
        context.term()
    print(json.dumps({"event": "mock_g1_state_replay_finished", "sent": seq}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
