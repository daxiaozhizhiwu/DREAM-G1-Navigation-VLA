#!/usr/bin/env python3
"""Continuously mirror live DREAM scene graphs and active object states."""

from __future__ import annotations

import argparse
import json
import os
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

from dream.twin.live_pipeline import (  # noqa: E402
    LiveSceneTwinEngine,
    LiveTwinBatch,
    newest_admissible_snapshot,
)
from dream.twin.metrics import LiveTwinMetrics  # noqa: E402
from dream.twin.scene_snapshot import scene_graph_to_snapshot  # noqa: E402
from dream.twin.schemas import ObjectTwinState, TwinEvent  # noqa: E402
from dream.twin.sim_map_calibration import SimMapCalibration  # noqa: E402
from dream.twin.zmq_protocol import TwinCommandClient  # noqa: E402


def stable_color(name: str) -> list[int]:
    import hashlib

    digest = hashlib.sha1(name.encode("utf-8")).digest()
    return [70 + int(component * 185 / 255) for component in digest[:3]]


class LiveRerunSink:
    def __init__(self, mode: str, output: Path | None, connect_url: str | None) -> None:
        self.enabled = mode != "none"
        if not self.enabled:
            return
        import rerun as rr

        self.rr = rr
        rr.init("DREAM_live_object_level_scene_twin", spawn=False)
        if mode == "save":
            if output is None:
                raise ValueError("Rerun save mode requires --rerun-output")
            if output.exists():
                raise FileExistsError(f"refusing to overwrite Rerun output: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            rr.save(output)
        elif mode == "spawn":
            rr.spawn()
        elif mode == "connect":
            rr.connect_grpc(connect_url)

    def snapshot(self, snapshot: Any) -> None:
        if not self.enabled:
            return
        rr = self.rr
        rr.set_time("scene_snapshot_seq", sequence=snapshot.seq)
        rr.set_time("sensor_time", timestamp=snapshot.stamp_ns * 1.0e-9)
        objects = list(snapshot.objects)
        for item in objects:
            token = "".join(
                character if character.isalnum() else "_"
                for character in item.object_id
            )
            entity = f"/world/objects/{token}"
            rr.log(
                entity,
                rr.Transform3D(
                    translation=item.position_m,
                    quaternion=rr.Quaternion(xyzw=item.quaternion_xyzw),
                    axis_length=0.12,
                ),
            )
            rr.log(
                f"{entity}/proxy",
                rr.Boxes3D(
                    centers=[[0.0, 0.0, 0.0]],
                    sizes=[item.proxy.size_m],
                    colors=[stable_color(item.semantic_class)],
                    labels=[f"{item.object_id}\n{item.semantic_class}"],
                    fill_mode="solid",
                ),
            )
        rr.log(
            "/audit/scene",
            rr.TextLog(
                f"snapshot={snapshot.snapshot_id} objects={len(objects)} "
                "geometry=observed_proxy_not_asset"
            ),
        )

    def state(self, state: ObjectTwinState) -> None:
        if not self.enabled:
            return
        rr = self.rr
        rr.set_time("object_state_seq", sequence=state.seq)
        rr.set_time("sensor_time", timestamp=state.stamp_ns * 1.0e-9)
        token = "".join(character if character.isalnum() else "_" for character in state.object_id)
        rr.log(
            f"/world/objects/{token}",
            rr.Transform3D(
                translation=state.position_m,
                quaternion=rr.Quaternion(xyzw=state.quaternion_xyzw),
                axis_length=0.12,
            ),
        )
        rr.log(
            f"/audit/object_states/{token}",
            rr.TextLog(
                f"{state.tracking_state.value} quality={state.quality:.3f} "
                f"visible={state.visible_ratio:.3f} source={state.source}"
            ),
        )


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(stream: Any, value: Any) -> None:
    stream.write(json.dumps(value, sort_keys=True, separators=(",", ":")))
    stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping-run-dir", required=True, type=Path)
    parser.add_argument(
        "--initial-scene-graph",
        type=Path,
        help="Process this admissible saved PBD scene graph once before watching the run directory.",
    )
    parser.add_argument("--initial-scene-seq", type=int, default=0)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--allow-diagnostic-calibration", action="store_true")
    parser.add_argument("--sim-endpoint")
    parser.add_argument(
        "--sim-timeout-sec",
        type=float,
        default=60.0,
        help="REQ/REP timeout; initial simulator Prim creation can be slower than pose updates",
    )
    parser.add_argument("--dry-run-no-simulator", action="store_true")
    parser.add_argument("--state-subscribe-endpoint")
    parser.add_argument("--event-subscribe-endpoint")
    parser.add_argument("--poll-sec", type=float, default=0.2)
    parser.add_argument(
        "--snapshot-poll-sec",
        type=float,
        default=0.2,
        help="Independent cadence for filesystem scene-graph discovery.",
    )
    parser.add_argument(
        "--metrics-write-sec",
        type=float,
        default=0.5,
        help="Minimum interval between metrics_latest.json rewrites.",
    )
    parser.add_argument(
        "--log-flush-sec",
        type=float,
        default=0.2,
        help="Flush append-only JSONL audit streams at this cadence.",
    )
    parser.add_argument(
        "--state-receive-hwm",
        type=int,
        default=10_000,
        help="ZMQ receive high-water mark for bursty multi-object state streams.",
    )
    parser.add_argument(
        "--max-state-messages-per-tick",
        type=int,
        default=64,
        help="Drain this many queued object states before returning to file polling.",
    )
    parser.add_argument(
        "--bootstrap-spawn-interval-sec",
        type=float,
        default=0.0,
        help="Optional presentation delay between initial simulator ACTIVATE commands.",
    )
    parser.add_argument("--max-snapshots", type=int, default=0)
    parser.add_argument("--idle-timeout-sec", type=float, default=0.0)
    parser.add_argument("--shared-clock-domain", action="store_true")
    parser.add_argument(
        "--rerun-mode", choices=["none", "save", "spawn", "connect"], default="none"
    )
    parser.add_argument("--rerun-output", type=Path)
    parser.add_argument("--rerun-connect-url")
    args = parser.parse_args()
    if args.poll_sec <= 0.0:
        parser.error("--poll-sec must be positive")
    if args.snapshot_poll_sec <= 0.0:
        parser.error("--snapshot-poll-sec must be positive")
    if args.metrics_write_sec <= 0.0:
        parser.error("--metrics-write-sec must be positive")
    if args.log_flush_sec <= 0.0:
        parser.error("--log-flush-sec must be positive")
    if args.state_receive_hwm <= 0:
        parser.error("--state-receive-hwm must be positive")
    if args.max_state_messages_per_tick <= 0:
        parser.error("--max-state-messages-per-tick must be positive")
    if bool(args.sim_endpoint) == bool(args.dry_run_no_simulator):
        parser.error("choose exactly one of --sim-endpoint or --dry-run-no-simulator")
    if args.sim_endpoint and args.calibration is None:
        parser.error("--calibration is required when sending to a simulator")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "snapshots").mkdir(exist_ok=True)
    calibration = None if args.calibration is None else SimMapCalibration.load(args.calibration)
    if (
        calibration is not None
        and calibration.readiness not in {"surveyed", "identity_by_construction"}
        and not args.allow_diagnostic_calibration
    ):
        raise ValueError(
            "diagnostic T_sim_map is forbidden for live simulator output; "
            "use surveyed landmarks or explicit test-only override"
        )
    engine = LiveSceneTwinEngine(calibration)
    metrics = LiveTwinMetrics(shared_clock_domain=args.shared_clock_domain)
    rerun = LiveRerunSink(args.rerun_mode, args.rerun_output, args.rerun_connect_url)
    sim_client = (
        None
        if args.sim_endpoint is None
        else TwinCommandClient(
            args.sim_endpoint, timeout_ms=max(1, int(args.sim_timeout_sec * 1000))
        )
    )

    context = zmq.Context()
    poller = zmq.Poller()
    state_socket = None
    event_socket = None
    if args.state_subscribe_endpoint:
        state_socket = context.socket(zmq.SUB)
        state_socket.setsockopt(zmq.SUBSCRIBE, b"")
        state_socket.setsockopt(zmq.RCVHWM, args.state_receive_hwm)
        state_socket.connect(args.state_subscribe_endpoint)
        poller.register(state_socket, zmq.POLLIN)
    if args.event_subscribe_endpoint:
        event_socket = context.socket(zmq.SUB)
        event_socket.setsockopt(zmq.SUBSCRIBE, b"")
        event_socket.connect(args.event_subscribe_endpoint)
        poller.register(event_socket, zmq.POLLIN)

    stop = {"value": False}

    def request_stop(_signum, _frame):
        stop["value"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    streams = {
        name: (args.output_dir / name).open("x", encoding="utf-8")
        for name in (
            "events.jsonl",
            "commands_map.jsonl",
            "commands_sim.jsonl",
            "acks.jsonl",
            "object_states.jsonl",
            "errors.jsonl",
        )
    }
    seen_hashes: set[str] = set()
    snapshot_count = 0
    state_count = 0
    simulator_representations: dict[str, int] = {}
    started_ns = time.time_ns()
    last_activity = time.monotonic()
    next_snapshot_poll = 0.0
    next_metrics_write = 0.0
    next_log_flush = 0.0

    def apply_batch(batch: LiveTwinBatch) -> None:
        nonlocal last_activity
        if batch.snapshot is not None:
            snapshot_path = (
                args.output_dir / "snapshots" / f"scene_{batch.snapshot.seq:08d}.json"
            )
            snapshot_path.write_text(
                batch.snapshot.to_json(indent=2) + "\n", encoding="utf-8"
            )
            rerun.snapshot(batch.snapshot)
        for event in batch.events:
            append_jsonl(streams["events.jsonl"], event.to_dict())
        for command in batch.map_commands:
            append_jsonl(streams["commands_map.jsonl"], command.to_dict())
        for command in batch.sim_commands:
            append_jsonl(streams["commands_sim.jsonl"], command.to_dict())
            if sim_client is not None:
                ack, round_trip_ns = sim_client.send(command)
                append_jsonl(
                    streams["acks.jsonl"],
                    {**ack.to_dict(), "client_round_trip_ns": round_trip_ns},
                )
                metrics.record_ack(
                    ack,
                    round_trip_ns=round_trip_ns,
                    source_stamp_ns=command.stamp_ns,
                )
                representation = ack.readback.get("representation")
                if representation is not None:
                    key = str(representation)
                    simulator_representations[key] = (
                        simulator_representations.get(key, 0) + 1
                    )
                if not ack.applied:
                    raise RuntimeError(f"simulator rejected {command.command_id}: {ack.error}")
                if (
                    batch.snapshot is not None
                    and args.bootstrap_spawn_interval_sec > 0.0
                ):
                    time.sleep(args.bootstrap_spawn_interval_sec)
        last_activity = time.monotonic()

    try:
        if args.initial_scene_graph is not None:
            initial_snapshot = scene_graph_to_snapshot(
                args.initial_scene_graph,
                seq=args.initial_scene_seq,
            )
            seen_hashes.add(initial_snapshot.source_graph_sha256)
            apply_batch(engine.process_snapshot(initial_snapshot))
            snapshot_count += 1
        while not stop["value"]:
            now = time.monotonic()
            if now >= next_snapshot_poll:
                previous_seq = (
                    None if engine.previous_snapshot is None else engine.previous_snapshot.seq
                )
                snapshot, discovery_errors = newest_admissible_snapshot(
                    args.mapping_run_dir,
                    seen_source_sha256=seen_hashes,
                    previous_seq=previous_seq,
                )
                for error in discovery_errors:
                    append_jsonl(
                        streams["errors.jsonl"],
                        {"time_ns": time.time_ns(), "error": error},
                    )
                if snapshot is not None:
                    seen_hashes.add(snapshot.source_graph_sha256)
                    apply_batch(engine.process_snapshot(snapshot))
                    snapshot_count += 1
                next_snapshot_poll = time.monotonic() + args.snapshot_poll_sec
            ready = dict(poller.poll(timeout=max(1, int(args.poll_sec * 1000))))
            if state_socket is not None and state_socket in ready:
                for index in range(args.max_state_messages_per_tick):
                    if index > 0 and not state_socket.poll(timeout=0, flags=zmq.POLLIN):
                        break
                    state = ObjectTwinState.from_dict(state_socket.recv_json())
                    append_jsonl(streams["object_states.jsonl"], state.to_dict())
                    metrics.record_state(state)
                    rerun.state(state)
                    batch = engine.process_state(state)
                    if batch is not None:
                        apply_batch(batch)
                    last_activity = time.monotonic()
                    state_count += 1
            if event_socket is not None and event_socket in ready:
                event = TwinEvent.from_dict(event_socket.recv_json())
                apply_batch(engine.process_event(event))
            now = time.monotonic()
            if now >= next_metrics_write:
                atomic_json(args.output_dir / "metrics_latest.json", metrics.report())
                next_metrics_write = now + args.metrics_write_sec
            if now >= next_log_flush:
                for stream in streams.values():
                    stream.flush()
                next_log_flush = now + args.log_flush_sec
            if args.max_snapshots > 0 and snapshot_count >= args.max_snapshots:
                break
            if (
                args.idle_timeout_sec > 0
                and time.monotonic() - last_activity >= args.idle_timeout_sec
            ):
                break
    finally:
        atomic_json(args.output_dir / "metrics_latest.json", metrics.report())
        for stream in streams.values():
            stream.flush()
            stream.close()
        if sim_client is not None:
            sim_client.close()
        for socket in (state_socket, event_socket):
            if socket is not None:
                socket.close(linger=0)
        context.term()
    report = {
        "schema_version": "dream/live-scene-twin-report/v1",
        "started_ns": started_ns,
        "finished_ns": time.time_ns(),
        "snapshots": snapshot_count,
        "object_states": state_count,
        "known_objects": len(engine.known_object_ids),
        "next_event_seq": engine.next_event_seq,
        "next_command_seq": engine.next_command_seq,
        "calibration_id": None if calibration is None else calibration.calibration_id,
        "simulator_connected": sim_client is not None,
        "metrics": metrics.report(),
        "simulator_readback_representations": dict(
            sorted(simulator_representations.items())
        ),
        "mesh_status": (
            "omnigibson_dataset_object_readback"
            if simulator_representations.get("dataset_object", 0) > 0
            else (
                "primitive_proxy_or_no_representation_readback"
                if sim_client is not None
                else "simulator_not_connected; Rerun uses observed proxies"
            )
        ),
        "performance_claim": False,
    }
    atomic_json(args.output_dir / "run_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
