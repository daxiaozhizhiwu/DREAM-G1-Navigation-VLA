#!/usr/bin/env python3
"""Replay a saved nvblox PLY as progressive incremental Mesh blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
import trimesh
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.nvblox_mesh import NvbloxMeshUpdate, encode_mesh_update  # noqa: E402
from dream.twin.nvblox_geometry_quality import (  # noqa: E402
    audit_mesh_ground_geometry,
)
from dream.twin.nvblox_ply_replay import triangle_mesh_to_blocks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-ply", required=True, type=Path)
    parser.add_argument("--bind-endpoint", default="tcp://0.0.0.0:56330")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--block-size-m", type=float, default=0.40)
    parser.add_argument("--publish-hz", type=float, default=3.0)
    parser.add_argument("--maximum-blocks-per-update", type=int, default=8)
    parser.add_argument("--subscriber-warmup-sec", type=float, default=2.0)
    parser.add_argument("--hold-sec", type=float, default=60.0)
    parser.add_argument(
        "--geometry-quality-policy",
        choices=("unchecked", "require", "suppress-invalid"),
        default="unchecked",
        help=(
            "Audit the lower ground surface before replay. suppress-invalid sends "
            "only a clear update so the simulator's known-flat ground remains visible."
        ),
    )
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if args.block_size_m <= 0.0 or args.publish_hz <= 0.0:
        parser.error("block size and publish rate must be positive")
    if args.maximum_blocks_per_update < 1:
        parser.error("--maximum-blocks-per-update must be positive")
    if args.subscriber_warmup_sec < 0.0 or args.hold_sec < 0.0:
        parser.error("warmup and hold durations cannot be negative")
    return args


def main() -> int:
    args = parse_args()
    mesh_path = args.mesh_ply.expanduser().resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    raw_colors = getattr(mesh.visual, "vertex_colors", None)
    colors = None if raw_colors is None or len(raw_colors) != len(vertices) else raw_colors
    geometry_quality = audit_mesh_ground_geometry(vertices, faces)
    invalid_geometry = geometry_quality["status"] != "PASS"
    if invalid_geometry and args.geometry_quality_policy == "require":
        report = {
            "schema_version": "dream/saved-nvblox-mesh-replay-report/v1",
            "status": "FAIL",
            "scope": "saved nvblox mesh rejected before replay",
            "source": "recorded_nvblox_ply_replay",
            "mesh_ply": str(mesh_path),
            "geometry_quality_policy": args.geometry_quality_policy,
            "geometry_quality": geometry_quality,
            "visualization_action": "rejected_invalid_mesh",
            "collision_enabled": False,
        }
        (args.output_dir / "report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 3
    suppressed = invalid_geometry and args.geometry_quality_policy == "suppress-invalid"
    blocks = (
        ()
        if suppressed
        else triangle_mesh_to_blocks(
            vertices,
            faces,
            block_size_m=args.block_size_m,
            vertex_normals=normals,
            vertex_colors=colors,
        )
    )
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.SNDHWM, 4)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.bind(args.bind_endpoint)
    stopped = {"value": False}

    def stop(_signum: int, _frame: object) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()
    updates = 0
    published_blocks = 0
    time.sleep(args.subscriber_warmup_sec)
    try:
        if suppressed:
            update = NvbloxMeshUpdate(
                seq=0,
                stamp_ns=time.time_ns(),
                frame_id="map",
                block_size_m=args.block_size_m,
                clear=True,
                blocks=(),
                source="recorded_nvblox_ply_replay_geometry_suppressed",
            )
            publisher.send_multipart(encode_mesh_update(update))
            updates = 1
        for start in range(0, len(blocks), args.maximum_blocks_per_update):
            if stopped["value"]:
                break
            selected = blocks[start : start + args.maximum_blocks_per_update]
            update = NvbloxMeshUpdate(
                seq=updates,
                stamp_ns=time.time_ns(),
                frame_id="map",
                block_size_m=args.block_size_m,
                clear=updates == 0,
                blocks=selected,
                source="recorded_nvblox_ply_replay",
            )
            publisher.send_multipart(encode_mesh_update(update))
            updates += 1
            published_blocks += len(selected)
            time.sleep(1.0 / args.publish_hz)
        hold_started = time.monotonic()
        while not stopped["value"] and time.monotonic() - hold_started < args.hold_sec:
            time.sleep(0.05)
    finally:
        publisher.close(linger=0)
        context.term()

    elapsed = time.monotonic() - started
    transport_passed = (
        (suppressed and updates == 1 and published_blocks == 0)
        or (not suppressed and published_blocks == len(blocks) and updates > 0)
    )
    report = {
        "schema_version": "dream/saved-nvblox-mesh-replay-report/v1",
        "status": "PASS" if transport_passed else "FAIL",
        "scope": "offline transport and rendering validation from a saved nvblox PLY",
        "source": "recorded_nvblox_ply_replay",
        "live_sensor_claim": False,
        "ground_truth_consumed": False,
        "mesh_ply": str(mesh_path),
        "bind_endpoint": args.bind_endpoint,
        "vertices": len(vertices),
        "triangles": len(faces),
        "visualized_vertices": 0 if suppressed else len(vertices),
        "visualized_triangles": 0 if suppressed else len(faces),
        "spatial_blocks": len(blocks),
        "published_blocks": published_blocks,
        "updates": updates,
        "configured_publish_hz": args.publish_hz,
        "measured_update_hz_including_hold": updates / max(elapsed, 1.0e-9),
        "collision_enabled": False,
        "geometry_quality_policy": args.geometry_quality_policy,
        "geometry_quality": geometry_quality,
        "visualization_action": (
            "suppressed_invalid_mesh_use_simulator_ground"
            if suppressed
            else "replayed_source_mesh"
        ),
        "invalid_geometry_suppressed": suppressed,
        "safe_visualization": bool(not invalid_geometry or suppressed),
        "elapsed_wall_sec": elapsed,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
