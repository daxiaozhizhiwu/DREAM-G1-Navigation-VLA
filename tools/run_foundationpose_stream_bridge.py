#!/usr/bin/env python3
"""Bridge approved FoundationPose JSON measurements to ObjectTwinState PUB."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from dream.twin.foundationpose_stream import (  # noqa: E402
    FoundationPoseMeasurement,
    FoundationPoseStateProjector,
)


def parse_parent(value: str) -> tuple[str, str | None]:
    object_id, separator, parent_id = value.partition("=")
    if not separator or not object_id:
        raise ValueError("--parent must use object_id=parent_id")
    return object_id, parent_id or None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement-endpoint", required=True)
    parser.add_argument("--state-publish-endpoint", required=True)
    parser.add_argument("--asset-registry", required=True, type=Path)
    parser.add_argument("--mapping-run-dir", type=Path)
    parser.add_argument("--parent", action="append", default=[])
    parser.add_argument("--max-pose-age-ms", type=float, default=250.0)
    parser.add_argument("--max-camera-stamp-delta-ms", type=float, default=50.0)
    parser.add_argument("--max-messages", type=int, default=0)
    parser.add_argument("--idle-timeout-sec", type=float, default=0.0)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    args = parser.parse_args()
    if args.output_jsonl.exists():
        raise FileExistsError(f"refusing to overwrite state stream: {args.output_jsonl}")
    parents = dict(parse_parent(value) for value in args.parent)
    registry = AssetRegistry.load(args.asset_registry)
    projector = FoundationPoseStateProjector(
        require_production_asset=True,
        max_pose_age_ns=int(args.max_pose_age_ms * 1.0e6),
    )

    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.setsockopt(zmq.SUBSCRIBE, b"")
    subscriber.setsockopt(zmq.RCVTIMEO, 200)
    subscriber.connect(args.measurement_endpoint)
    publisher = context.socket(zmq.PUB)
    publisher.bind(args.state_publish_endpoint)
    poller = zmq.Poller()
    poller.register(subscriber, zmq.POLLIN)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_jsonl.with_name(
        f".{args.output_jsonl.name}.{os.getpid()}.tmp"
    )
    accepted = 0
    stale_or_duplicate = 0
    started = time.monotonic()
    last_message = started
    with temporary.open("x", encoding="utf-8") as stream:
        try:
            while args.max_messages <= 0 or accepted < args.max_messages:
                ready = dict(poller.poll(200))
                now_mono = time.monotonic()
                if subscriber not in ready:
                    if args.idle_timeout_sec > 0 and now_mono - last_message >= args.idle_timeout_sec:
                        break
                    continue
                value = subscriber.recv_json()
                last_message = now_mono
                measurement = FoundationPoseMeasurement.from_dict(value)
                map_T_camera = measurement.map_T_camera
                if map_T_camera is None:
                    if args.mapping_run_dir is None:
                        raise ValueError(
                            "measurement lacks map_T_camera and no --mapping-run-dir was supplied"
                        )
                    pose_path = (
                        args.mapping_run_dir
                        / "camera_pose"
                        / f"{measurement.obs_id:06d}.npy"
                    )
                    map_T_camera = np.load(pose_path, allow_pickle=False)
                    frame_records = args.mapping_run_dir / "frames.jsonl"
                    # The .npy and measurement share obs_id; the producer must also
                    # keep their timestamps within the configured tolerance.
                    matching_stamp = None
                    for line in frame_records.read_text(encoding="utf-8").splitlines():
                        record = json.loads(line)
                        if int(record.get("obs_id", -1)) == measurement.obs_id:
                            matching_stamp = int(round(float(record["rgb_stamp"]) * 1.0e9))
                    if matching_stamp is None:
                        raise ValueError(f"obs_id {measurement.obs_id} missing from frames.jsonl")
                    delta = abs(matching_stamp - measurement.stamp_ns)
                    if delta > int(args.max_camera_stamp_delta_ms * 1.0e6):
                        raise ValueError(f"camera/measurement stamp mismatch: {delta} ns")
                state = projector.project(
                    measurement,
                    asset=registry.get(measurement.asset_id),
                    map_T_camera=map_T_camera,
                    parent_id=parents.get(measurement.object_id),
                    received_ns=time.time_ns(),
                )
                if state is None:
                    stale_or_duplicate += 1
                    continue
                encoded = state.to_dict()
                encoded["bridge_received_ns"] = time.time_ns()
                publisher.send_json(encoded)
                stream.write(json.dumps(encoded, sort_keys=True, separators=(",", ":")))
                stream.write("\n")
                stream.flush()
                accepted += 1
        finally:
            subscriber.close(linger=0)
            publisher.close(linger=0)
            context.term()
    os.replace(temporary, args.output_jsonl)
    report = {
        "schema_version": "dream/foundationpose-stream-bridge-report/v1",
        "accepted_states": accepted,
        "stale_or_duplicate_states": stale_or_duplicate,
        "elapsed_wall_sec": time.monotonic() - started,
        "output_jsonl": str(args.output_jsonl.resolve()),
        "source_required": "approved_foundationpose_deployment_runtime",
        "diagnostic_fixture_allowed": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
