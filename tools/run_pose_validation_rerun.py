#!/usr/bin/env python3
"""Visualize live FoundationPose estimates as oriented cubes in Rerun."""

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

from dream.twin.pose_validation_demo import (  # noqa: E402
    BOTTLE_EXTENTS_M,
    BOTTLE_SPECS,
    ESTIMATE_SCHEMA_VERSION,
    TABLE_CENTER_Z_M,
    TABLE_SIZE_M,
)
from dream.twin.schemas import ObjectTwinState  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimate-subscribe-endpoint", default="tcp://127.0.0.1:4472")
    parser.add_argument("--rerun-connect-url", default="rerun+http://127.0.0.1:9879/proxy")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--post-eos-hold-sec", type=float, default=3.0)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    return args


def main() -> int:
    args = parse_args()
    import rerun as rr

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rr.init("DREAM_FoundationPose_RGBD_6D_validation", spawn=False)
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
            "# FoundationPose RGB-D → object twin\n\n"
            "- Cubes are driven only by live FoundationPose estimates.\n"
            "- Source simulator ground truth is withheld from this process.\n"
            "- The mask is simulator semantic ground truth and is used only to isolate pose estimation.\n"
            "- Temporary asymmetric bottle proxies are not production Coke assets.",
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )
    colors = {spec.object_id: list(spec.color_rgb) for spec in BOTTLE_SPECS}
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.setsockopt(zmq.RCVHWM, 100)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(args.estimate_subscribe_endpoint)
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    stop = {"value": False}

    def request_stop(_signum: int, _frame: Any) -> None:
        stop["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    count = 0
    eos_at: float | None = None
    started = time.monotonic()
    try:
        while not stop["value"]:
            if eos_at is not None and time.monotonic() - eos_at >= args.post_eos_hold_sec:
                break
            ready = dict(poller.poll(100))
            if socket not in ready:
                continue
            payload = socket.recv_json()
            if payload.get("message_type") == "EOS":
                eos_at = time.monotonic()
                continue
            if payload.get("schema_version") != ESTIMATE_SCHEMA_VERSION:
                continue
            state = ObjectTwinState.from_dict(payload["state"])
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
            rr.log(
                f"{entity}/cube",
                rr.Boxes3D(
                    centers=[[0.0, 0.0, 0.0]],
                    sizes=[BOTTLE_EXTENTS_M],
                    colors=[colors[state.object_id]],
                    labels=[f"{state.object_id}\n{payload['mode']}"],
                    show_labels=True,
                    fill_mode="solid",
                ),
            )
            rr.log("metrics/inference_ms", rr.Scalars(float(payload["inference_duration_ms"])))
            rr.log("metrics/source_to_estimate_ms", rr.Scalars(float(payload["source_to_estimate_ms"])))
            count += 1
    finally:
        socket.close(linger=0)
        context.term()
    report = {
        "schema_version": "dream/foundationpose-sim-rerun-report/v1",
        "estimates_visualized": count,
        "elapsed_wall_sec": time.monotonic() - started,
        "geometry": "oriented_cube_from_estimated_6d_pose",
        "ground_truth_consumed": False,
        "connect_url": args.rerun_connect_url,
    }
    (args.output_dir / "rerun_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if count > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
