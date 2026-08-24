#!/usr/bin/env python3
"""Publish an explicitly synthetic Gates ObjectTwinState motion sequence."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.gates_demo import (  # noqa: E402
    SyntheticGatesScenario,
    generate_synthetic_gates_states,
)
from dream.twin.scene_snapshot import scene_graph_to_snapshot  # noqa: E402


DEFAULT_EXPERIMENT = (
    ROOT
    / "simulated experiments"
    / "gates_bedroom"
    / "gates_bedroom_ours_seed007_aaai27_frozen_v11_600cap_full_vlm"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene-graph",
        type=Path,
        default=DEFAULT_EXPERIMENT / "03_scene_graph" / "scene_graph.json",
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        default=ROOT / "configs" / "twin" / "gates_bedroom_synthetic_motion_demo.json",
    )
    parser.add_argument("--bind-endpoint", default="tcp://127.0.0.1:4463")
    parser.add_argument("--subscriber-warmup-sec", type=float, default=1.0)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--output-jsonl", type=Path)
    args = parser.parse_args()
    if args.subscriber_warmup_sec < 0.0:
        parser.error("--subscriber-warmup-sec must be non-negative")
    if args.time_scale <= 0.0:
        parser.error("--time-scale must be positive")
    if args.output_jsonl is not None and args.output_jsonl.exists():
        raise FileExistsError(f"refusing to overwrite state fixture: {args.output_jsonl}")

    snapshot = scene_graph_to_snapshot(args.scene_graph, seq=0)
    scenario = SyntheticGatesScenario.load(args.scenario)
    start_stamp_ns = time.time_ns() + int(args.subscriber_warmup_sec * 1.0e9)
    scheduled = generate_synthetic_gates_states(
        snapshot, scenario, start_stamp_ns=start_stamp_ns
    )

    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(args.bind_endpoint)
    output = None
    if args.output_jsonl is not None:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output = args.output_jsonl.open("x", encoding="utf-8")
    started = time.monotonic()
    try:
        time.sleep(args.subscriber_warmup_sec)
        motion_started = time.monotonic()
        for item in scheduled:
            target = motion_started + item.offset_sec / args.time_scale
            remaining = target - time.monotonic()
            if remaining > 0.0:
                time.sleep(remaining)
            payload = item.state.to_dict()
            socket.send_json(payload)
            if output is not None:
                output.write(json.dumps(payload, sort_keys=True, separators=(",", ":")))
                output.write("\n")
                output.flush()
    finally:
        if output is not None:
            output.close()
        socket.close(linger=0)
        context.term()

    states_by_object: dict[str, int] = {}
    occlusions = 0
    for item in scheduled:
        object_id = item.state.object_id
        states_by_object[object_id] = states_by_object.get(object_id, 0) + 1
        if item.state.tracking_state.value == "OCCLUDED":
            occlusions += 1
    report = {
        "schema_version": "dream/synthetic-gates-publisher-report/v1",
        "scenario_id": scenario.scenario_id,
        "synthetic_fixture": True,
        "source": "synthetic_gates_perception_fixture",
        "states": len(scheduled),
        "states_by_object": dict(sorted(states_by_object.items())),
        "occlusion_markers": occlusions,
        "configured_stamp_rate_hz": scenario.rate_hz,
        "elapsed_wall_sec": time.monotonic() - started,
        "endpoint": args.bind_endpoint,
        "output_jsonl": None if args.output_jsonl is None else str(args.output_jsonl),
        "real_perception_tested": False,
        "pose_accuracy_claim": False,
        "performance_claim": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
