#!/usr/bin/env python3
"""Send one diagnostic ATTACH/CARRIED/DETACH input sequence.

This is a protocol fixture for process-level acceptance.  It is not a G1 grasp,
FoundationPose output, pose-accuracy sample, or performance measurement.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import zmq


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-bind-endpoint", required=True)
    parser.add_argument("--manipulation-connect-endpoint", required=True)
    parser.add_argument("--object-id", default="can_1")
    parser.add_argument("--asset-id", default="coke_can_v1")
    parser.add_argument("--settle-sec", type=float, default=1.5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic report: {args.output}")

    context = zmq.Context()
    state_pub = context.socket(zmq.PUB)
    state_pub.bind(args.state_bind_endpoint)
    manipulation_push = context.socket(zmq.PUSH)
    manipulation_push.connect(args.manipulation_connect_endpoint)
    time.sleep(max(0.1, args.settle_sec))
    stamp_ns = time.time_ns()
    state = {
        "schema_version": "1.0",
        "seq": 10,
        "stamp_ns": stamp_ns,
        "frame_id": "map",
        "object_id": args.object_id,
        "semantic_class": "cola_can",
        "asset_id": args.asset_id,
        "position_m": [0.1, 0.0, 0.8],
        "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "covariance_6x6": [0.0] * 36,
        "tracking_state": "TRACKING",
        "quality": 0.0,
        "visible_ratio": 0.0,
        "source": "diagnostic_attachment_fixture",
        "parent_id": "table_1",
        "attachment_link": None,
    }
    state_pub.send_json(state)
    time.sleep(0.25)
    base = {
        "schema_version": "dream/grasp-lifecycle/v1",
        "object_id": args.object_id,
        "attachment_link": "right_gripper",
        "map_T_hand": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.8],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }
    messages = [
        {**base, "type": "GRASP_SUCCESS", "stamp_ns": stamp_ns + 100_000_000},
        {
            **base,
            "type": "HAND_POSE",
            "stamp_ns": stamp_ns + 200_000_000,
            "map_T_hand": [
                [1.0, 0.0, 0.0, 0.2],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.8],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
        {
            **base,
            "type": "RELEASE_SUCCESS",
            "stamp_ns": stamp_ns + 300_000_000,
            "provisional_parent_id": "table_1",
            "map_T_hand": [
                [1.0, 0.0, 0.0, 0.3],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.8],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    ]
    for message in messages:
        manipulation_push.send_json(message)
        time.sleep(0.1)
    time.sleep(0.25)
    state_pub.close(linger=0)
    manipulation_push.close(linger=1000)
    context.term()
    report = {
        "schema_version": "dream/attachment-diagnostic-sender-report/v1",
        "object_states_sent": 1,
        "manipulation_messages_sent": len(messages),
        "sequence": [message["type"] for message in messages],
        "diagnostic_fixture": True,
        "real_grasp_tested": False,
        "performance_claim": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
