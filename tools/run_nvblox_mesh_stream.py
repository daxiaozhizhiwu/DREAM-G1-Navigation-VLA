#!/usr/bin/env python3
"""Bridge official ``nvblox_msgs/Mesh`` updates to DREAM's ZMQ transport."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.live_source_gate import require_live_source  # noqa: E402
from dream.twin.nvblox_mesh import (  # noqa: E402
    MeshBlock,
    MeshChunkStore,
    NvbloxMeshUpdate,
    chunk_incremental_mesh_update,
    encode_mesh_update,
)


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def ros_mesh_to_update(message: Any, *, seq: int, source: str) -> NvbloxMeshUpdate:
    if len(message.block_indices) != len(message.blocks):
        raise ValueError("nvblox Mesh block_indices and blocks lengths differ")
    blocks = []
    for index, block in zip(message.block_indices, message.blocks, strict=True):
        blocks.append(
            MeshBlock(
                index=(index.x, index.y, index.z),
                vertices_m=[[value.x, value.y, value.z] for value in block.vertices],
                triangles=block.triangles,
                normals=[[value.x, value.y, value.z] for value in block.normals],
                colors_rgba=[[value.r, value.g, value.b, value.a] for value in block.colors],
            )
        )
    return NvbloxMeshUpdate(
        seq=seq,
        stamp_ns=int(message.header.stamp.sec) * 1_000_000_000
        + int(message.header.stamp.nanosec),
        frame_id=str(message.header.frame_id),
        block_size_m=float(message.block_size_m),
        clear=bool(message.clear),
        blocks=tuple(blocks),
        source=source,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-topic", default="/nvblox_node/mesh")
    parser.add_argument("--bind-endpoint", default="tcp://0.0.0.0:56050")
    parser.add_argument(
        "--source",
        choices=["live_ros", "recorded_rosbag", "simulated_rgbd"],
        required=True,
        help=(
            "Provenance label carried into every mesh update. simulated_rgbd "
            "means an online simulator sensor stream and is never accepted by "
            "--require-live."
        ),
    )
    parser.add_argument("--require-live", action="store_true")
    parser.add_argument("--accepted-frame-id", action="append", default=["map"])
    parser.add_argument(
        "--full-snapshot-period-sec",
        type=float,
        default=60.0,
        help="Periodic recovery snapshot interval; 0 disables periodic snapshots.",
    )
    parser.add_argument(
        "--maximum-blocks-per-message",
        type=int,
        default=64,
        help="Bound incremental transport/USD work; clear snapshots remain atomic.",
    )
    parser.add_argument(
        "--coalesce-period-sec",
        type=float,
        default=0.0,
        help=(
            "Merge repeated updates of the same block before transport. Zero "
            "preserves every ROS Mesh callback; positive values reduce USD hitches."
        ),
    )
    parser.add_argument("--maximum-blocks", type=int, default=100_000)
    parser.add_argument("--maximum-vertices", type=int, default=10_000_000)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.require_live:
        require_live_source(args.source, allowed={"live_ros"})
    if args.full_snapshot_period_sec < 0.0:
        parser.error("--full-snapshot-period-sec must be non-negative")
    if not 1 <= args.maximum_blocks_per_message <= args.maximum_blocks:
        parser.error("--maximum-blocks-per-message must be in [1, --maximum-blocks]")
    if args.coalesce_period_sec < 0.0 or args.coalesce_period_sec > 10.0:
        parser.error("--coalesce-period-sec must be within [0, 10]")

    import rclpy
    from nvblox_msgs.msg import Mesh
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    context = zmq.Context()
    # XPUB is wire-compatible with SUB and additionally reports new
    # subscriptions. That lets a late-joining renderer receive one immediate
    # recovery snapshot instead of forcing all subscribers to absorb a full
    # scene rewrite every two seconds.
    publisher = context.socket(zmq.XPUB)
    publisher.setsockopt(zmq.XPUB_VERBOSE, 1)
    publisher.setsockopt(zmq.SNDHWM, 100)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.bind(args.bind_endpoint)
    store = MeshChunkStore()
    stopped = {"value": False}
    received = 0
    published = 0
    rejected = 0
    full_snapshots = 0
    periodic_full_snapshots = 0
    subscription_full_snapshots = 0
    subscription_events = 0
    incremental_chunks = 0
    transport_seq = 0
    last_update: NvbloxMeshUpdate | None = None
    callback_ms: list[float] = []
    encoded_bytes: list[float] = []
    first_stamp_ns: int | None = None
    last_stamp_ns: int | None = None
    pending_blocks = {}
    pending_template: NvbloxMeshUpdate | None = None
    pending_clear = False
    coalesced_flushes = 0
    coalesced_input_updates = 0
    maximum_pending_blocks = 0

    rclpy.init()
    node = Node("dream_nvblox_mesh_stream")
    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )
    events = (args.output_dir / "updates.jsonl").open("x", encoding="utf-8")

    def publish(update: NvbloxMeshUpdate, message_type: str) -> None:
        nonlocal published
        frames = encode_mesh_update(update)
        publisher.send_multipart(frames)
        published += 1
        encoded_bytes.append(float(sum(len(frame) for frame in frames)))
        events.write(
            json.dumps(
                {
                    "message_type": message_type,
                    "seq": update.seq,
                    "stamp_ns": update.stamp_ns,
                    "clear": update.clear,
                    "blocks": len(update.blocks),
                    "vertices": sum(len(block.vertices_m) for block in update.blocks),
                    "encoded_bytes": int(encoded_bytes[-1]),
                },
                sort_keys=True,
            )
            + "\n"
        )
        events.flush()

    def emit_incremental(update: NvbloxMeshUpdate) -> None:
        nonlocal transport_seq, last_update, incremental_chunks
        normalized = NvbloxMeshUpdate(
            seq=transport_seq,
            stamp_ns=update.stamp_ns,
            frame_id=update.frame_id,
            block_size_m=update.block_size_m,
            clear=update.clear,
            blocks=update.blocks,
            source=update.source,
        )
        chunks = chunk_incremental_mesh_update(
            normalized, args.maximum_blocks_per_message
        )
        for chunk in chunks:
            store.apply(chunk)
            publish(
                chunk,
                "INCREMENTAL_CHUNK" if len(chunks) > 1 else "INCREMENTAL",
            )
            last_update = chunk
            transport_seq = chunk.seq + 1
        incremental_chunks += len(chunks)

    def flush_pending() -> None:
        nonlocal pending_template, pending_clear, coalesced_flushes
        if pending_template is None:
            return
        update = NvbloxMeshUpdate(
            seq=transport_seq,
            stamp_ns=pending_template.stamp_ns,
            frame_id=pending_template.frame_id,
            block_size_m=pending_template.block_size_m,
            clear=pending_clear,
            blocks=tuple(pending_blocks[index] for index in sorted(pending_blocks)),
            source=pending_template.source,
        )
        emit_incremental(update)
        pending_blocks.clear()
        pending_template = None
        pending_clear = False
        coalesced_flushes += 1

    def on_mesh(message: Mesh) -> None:
        nonlocal received, rejected, first_stamp_ns, last_stamp_ns
        nonlocal pending_template, pending_clear, coalesced_input_updates
        nonlocal maximum_pending_blocks
        received += 1
        started = time.perf_counter_ns()
        try:
            update = ros_mesh_to_update(message, seq=0, source=args.source)
            if update.frame_id not in set(args.accepted_frame_id):
                raise ValueError(f"rejected nvblox mesh frame_id {update.frame_id!r}")
            if len(update.blocks) > args.maximum_blocks:
                raise ValueError("mesh update exceeds maximum block count")
            if sum(len(block.vertices_m) for block in update.blocks) > args.maximum_vertices:
                raise ValueError("mesh update exceeds maximum vertex count")
            if args.coalesce_period_sec > 0.0:
                if update.clear:
                    pending_blocks.clear()
                    pending_clear = True
                for block in update.blocks:
                    pending_blocks[block.index] = block
                pending_template = update
                coalesced_input_updates += 1
                maximum_pending_blocks = max(
                    maximum_pending_blocks, len(pending_blocks)
                )
            else:
                emit_incremental(update)
            first_stamp_ns = update.stamp_ns if first_stamp_ns is None else first_stamp_ns
            last_stamp_ns = update.stamp_ns
        except Exception as exc:
            rejected += 1
            events.write(
                json.dumps(
                    {
                        "message_type": "REJECTED",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "received_index": received,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            events.flush()
        finally:
            callback_ms.append((time.perf_counter_ns() - started) * 1.0e-6)

    def publish_full_snapshot(reason: str = "periodic") -> None:
        nonlocal full_snapshots, periodic_full_snapshots
        nonlocal subscription_full_snapshots, transport_seq, last_update
        flush_pending()
        if last_update is None:
            return
        snapshot = store.snapshot(last_update, seq=transport_seq)
        # A snapshot occupies a transport sequence number as well.  Applying it
        # locally keeps sequence-gap accounting aligned with what subscribers
        # actually receive; clear+reinsert is idempotent for the current cache.
        store.apply(snapshot)
        publish(snapshot, f"FULL_SNAPSHOT_{reason.upper()}")
        last_update = snapshot
        transport_seq += 1
        full_snapshots += 1
        if reason == "subscription":
            subscription_full_snapshots += 1
        else:
            periodic_full_snapshots += 1

    node.create_subscription(Mesh, args.mesh_topic, on_mesh, qos)
    if args.coalesce_period_sec > 0.0:
        node.create_timer(args.coalesce_period_sec, flush_pending)
    if args.full_snapshot_period_sec > 0.0:
        node.create_timer(args.full_snapshot_period_sec, publish_full_snapshot)

    def request_stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    started_wall = time.monotonic()
    try:
        while rclpy.ok() and not stopped["value"]:
            rclpy.spin_once(node, timeout_sec=0.05)
            while True:
                try:
                    subscription = publisher.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                subscription_events += 1
                subscribed = bool(subscription and subscription[0] == 1)
                events.write(
                    json.dumps(
                        {
                            "message_type": "SUBSCRIPTION_EVENT",
                            "subscribed": subscribed,
                            "topic_bytes": len(subscription[1:]),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                events.flush()
                if subscribed:
                    publish_full_snapshot("subscription")
    finally:
        flush_pending()
        elapsed = time.monotonic() - started_wall
        events.close()
        node.destroy_node()
        rclpy.shutdown()
        publisher.close(linger=0)
        context.term()
    summary = store.summary()
    source_duration_sec = (
        None
        if first_stamp_ns is None or last_stamp_ns is None
        else max(0.0, (last_stamp_ns - first_stamp_ns) * 1.0e-9)
    )
    report = {
        "schema_version": "dream/nvblox-mesh-stream-report/v1",
        "status": "PASS" if received > 0 and published > 0 and rejected == 0 else "FAIL",
        "source": args.source,
        "require_live": args.require_live,
        "mesh_topic": args.mesh_topic,
        "bind_endpoint": args.bind_endpoint,
        "accepted_frame_ids": list(dict.fromkeys(args.accepted_frame_id)),
        "received_updates": received,
        "published_updates": published,
        "incremental_chunks": incremental_chunks,
        "full_snapshots": full_snapshots,
        "periodic_full_snapshots": periodic_full_snapshots,
        "subscription_full_snapshots": subscription_full_snapshots,
        "subscription_events": subscription_events,
        "full_snapshot_period_sec": args.full_snapshot_period_sec,
        "maximum_blocks_per_message": args.maximum_blocks_per_message,
        "coalesce_period_sec": args.coalesce_period_sec,
        "coalesced_input_updates": coalesced_input_updates,
        "coalesced_flushes": coalesced_flushes,
        "maximum_pending_blocks": maximum_pending_blocks,
        "rejected_updates": rejected,
        "callback_ms": distribution(callback_ms),
        "encoded_bytes": distribution(encoded_bytes),
        "source_duration_sec": source_duration_sec,
        "measured_input_hz": (
            None
            if source_duration_sec is None or source_duration_sec <= 0.0
            else max(0, received - 1) / source_duration_sec
        ),
        "block_size_m": None if last_update is None else last_update.block_size_m,
        "elapsed_wall_sec": elapsed,
        "collision_enabled": False,
        **summary,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
