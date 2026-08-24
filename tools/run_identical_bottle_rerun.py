#!/usr/bin/env python3
"""Show persistent tracks for three identical bottles in Rerun."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    IDENTICAL_COLOR_RGB,
    IDENTICAL_ESTIMATE_SCHEMA_VERSION,
    TRACK_IDS,
)
from dream.twin.coke_can_validation_demo import COKE_CAN_EXTENTS_M  # noqa: E402
from dream.twin.pose_validation_demo import (  # noqa: E402
    BOTTLE_EXTENTS_M,
    TABLE_CENTER_Z_M,
    TABLE_SIZE_M,
)
from dream.twin.schemas import ObjectTwinState  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimate-subscribe-endpoint", default="tcp://127.0.0.1:4492")
    parser.add_argument("--rerun-connect-url", default="rerun+http://127.0.0.1:9890/proxy")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--post-eos-hold-sec", type=float, default=3.0)
    parser.add_argument(
        "--asset-profile",
        choices=("temporary_proxy", "coke_can_v1"),
        default="temporary_proxy",
    )
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    return args


def main() -> int:
    args = parse_args()
    import rerun as rr

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rr.init("DREAM_identical_object_no_oracle_tracking", spawn=False)
    rr.connect_grpc(args.rerun_connect_url)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "world/table",
        rr.Boxes3D(
            centers=[[0.0, 0.04, TABLE_CENTER_Z_M]],
            sizes=[TABLE_SIZE_M],
            colors=[[112, 69, 38]],
            labels=["table"],
            show_labels=True,
        ),
        static=True,
    )
    rr.log(
        "summary",
        rr.TextDocument(
            "# Three identical Coke cans: no-oracle tracking\n\n"
            "- The source and twin use the same measured 58 x 58 x 96 mm asset.\n"
            "- Track IDs are initialized left-to-right from unlabeled depth components.\n"
            "- Later association uses predicted 6D pose and Hungarian matching.\n"
            "- No source ID, instance mask, or source object pose reaches this process.\n"
            + (
                "- Rerun boxes are centered above the bottom-center object origin."
                if args.asset_profile == "coke_can_v1"
                else "- Geometry is the legacy temporary metric proxy."
            ),
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.setsockopt(zmq.RCVHWM, 1000)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(args.estimate_subscribe_endpoint)
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    count = 0
    per_track = {track_id: 0 for track_id in TRACK_IDS}
    eos_at: float | None = None
    started = time.monotonic()
    try:
        while not stopped["value"]:
            if eos_at is not None and time.monotonic() - eos_at >= args.post_eos_hold_sec:
                break
            ready = dict(poller.poll(100))
            if socket not in ready:
                continue
            payload = socket.recv_json()
            if payload.get("message_type") == "EOS":
                eos_at = time.monotonic()
                continue
            if payload.get("schema_version") != IDENTICAL_ESTIMATE_SCHEMA_VERSION:
                continue
            state = ObjectTwinState.from_dict(payload["state"])
            if state.object_id not in TRACK_IDS:
                continue
            rr.set_time("source_frame", sequence=int(payload["source_frame_seq"]))
            rr.set_time("sensor_time", timestamp=int(payload["sensor_stamp_ns"]) * 1.0e-9)
            entity = f"world/estimated/{state.object_id}"
            rr.log(
                entity,
                rr.Transform3D(
                    translation=state.position_m,
                    quaternion=rr.Quaternion(xyzw=state.quaternion_xyzw),
                    axis_length=0.12,
                ),
            )
            association = payload.get("association", {})
            distance = association.get("distance_m")
            label = f"{state.object_id}\n{payload.get('mode', 'unknown')}"
            if distance is not None:
                label += f"  assoc={float(distance):.3f}m"
            rr.log(
                f"{entity}/cube",
                rr.Boxes3D(
                    centers=[
                        [0.0, 0.0, COKE_CAN_EXTENTS_M[2] * 0.5]
                        if args.asset_profile == "coke_can_v1"
                        else [0.0, 0.0, 0.0]
                    ],
                    sizes=[
                        COKE_CAN_EXTENTS_M
                        if args.asset_profile == "coke_can_v1"
                        else BOTTLE_EXTENTS_M
                    ],
                    colors=[list(IDENTICAL_COLOR_RGB)],
                    labels=[label],
                    show_labels=True,
                    fill_mode="solid",
                ),
            )
            rr.log(
                f"metrics/{state.object_id}/source_to_estimate_ms",
                rr.Scalars(float(payload["source_to_estimate_ms"])),
            )
            if distance is not None:
                rr.log(
                    f"metrics/{state.object_id}/association_distance_m",
                    rr.Scalars(float(distance)),
                )
            count += 1
            per_track[state.object_id] += 1
    finally:
        socket.close(linger=0)
        context.term()
    report = {
        "schema_version": "dream/foundationpose-identical-rerun-report/v1",
        "estimates_visualized": count,
        "estimates_by_track": per_track,
        "elapsed_wall_sec": time.monotonic() - started,
        "geometry": "three same-color oriented cubes from estimated persistent tracks",
        "ground_truth_consumed": False,
        "asset_profile": args.asset_profile,
        "connect_url": args.rerun_connect_url,
    }
    (args.output_dir / "rerun_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if count > 0 and all(per_track.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
