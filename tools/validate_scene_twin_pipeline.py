#!/usr/bin/env python3
"""Acceptance validator for the offline scene-twin proxy closed loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.object_pool import (  # noqa: E402
    ObjectPoolAction,
    ObjectPoolCommand,
    TwinObjectPoolDryRun,
    bootstrap_commands,
    event_commands,
    prim_path_for_object,
)
from dream.twin.scene_diff import diff_scene_snapshots, load_events_jsonl  # noqa: E402
from dream.twin.scene_snapshot import (  # noqa: E402
    SceneTwinSnapshot,
    scene_graph_to_snapshot,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_commands(path: Path) -> list[ObjectPoolCommand]:
    commands = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            commands.append(ObjectPoolCommand.from_dict(json.loads(line)))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid command at line {line_number}: {exc}") from exc
    return commands


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--snapshot",
        required=True,
        type=Path,
        action="append",
        help="Snapshot in timeline order; specify at least twice",
    )
    parser.add_argument(
        "--events",
        required=True,
        type=Path,
        action="append",
        help="One event JSONL for each adjacent snapshot pair",
    )
    parser.add_argument("--commands", required=True, type=Path)
    parser.add_argument("--rerun", required=True, type=Path)
    parser.add_argument("--forbidden-scene-graph", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite acceptance report: {args.output}")

    require(len(args.snapshot) >= 2, "at least two snapshots are required")
    require(
        len(args.events) == len(args.snapshot) - 1,
        "exactly one event stream is required per adjacent snapshot pair",
    )
    snapshots = [SceneTwinSnapshot.load(path) for path in args.snapshot]
    event_batches = [load_events_jsonl(path) for path in args.events]
    events = [event for batch in event_batches for event in batch]
    commands = load_commands(args.commands)
    checks: dict[str, bool] = {}

    require(
        all(left.seq < right.seq for left, right in zip(snapshots, snapshots[1:])),
        "snapshot seq order is invalid",
    )
    checks["snapshot_sequence_increases"] = True
    require(
        all(left.seq < right.seq for left, right in zip(events, events[1:])),
        "event seq order is invalid",
    )
    checks["event_sequence_increases"] = True
    require(not any(snapshot.scripted_demo for snapshot in snapshots), "scripted flag found")
    checks["snapshots_are_non_scripted"] = True
    for snapshot in snapshots:
        source = Path(snapshot.source_graph)
        require(source.is_file(), f"source graph missing: {source}")
        require(sha256(source) == snapshot.source_graph_sha256, f"source hash mismatch: {source}")
        require(
            all(item.proxy.metric_status == "observed_proxy_not_asset" for item in snapshot.objects),
            "snapshot falsely labels proxy geometry as an asset",
        )
    checks["source_graph_hashes_match"] = True
    checks["geometry_is_explicitly_proxy_only"] = True

    regenerated_snapshots = [
        scene_graph_to_snapshot(
            Path(snapshot.source_graph),
            seq=snapshot.seq,
            stamp_ns=snapshot.stamp_ns,
            frame_id=snapshot.frame_id,
        )
        for snapshot in snapshots
    ]
    require(
        [item.to_dict() for item in snapshots]
        == [item.to_dict() for item in regenerated_snapshots],
        "snapshot export is non-deterministic",
    )
    checks["snapshot_export_is_deterministic"] = True

    regenerated_events = []
    next_event_seq = event_batches[0][0].seq if event_batches and event_batches[0] else 0
    for previous, current, batch in zip(snapshots, snapshots[1:], event_batches):
        batch_start_seq = batch[0].seq if batch else next_event_seq
        regenerated_batch = diff_scene_snapshots(
            previous,
            current,
            start_event_seq=batch_start_seq,
        )
        regenerated_events.extend(regenerated_batch)
        if batch:
            next_event_seq = batch[-1].seq + 1
    require(
        [item.to_dict() for item in events] == [item.to_dict() for item in regenerated_events],
        "saved event stream does not match deterministic default-threshold diff",
    )
    require(all(item.type.value not in {"REMOVE", "RETIRE"} for item in events), "destructive event found")
    checks["events_match_deterministic_diff"] = True
    checks["no_destructive_events"] = True

    expected_commands = bootstrap_commands(snapshots[0])
    expected_commands += event_commands(events, start_command_seq=len(expected_commands))
    require(
        [item.to_dict() for item in commands]
        == [item.to_dict() for item in expected_commands],
        "saved object-pool commands do not match snapshot/events",
    )
    require(
        all(item.prim_path == prim_path_for_object(item.object_id) for item in commands),
        "unstable object-to-Prim mapping found",
    )
    activate_commands = [item for item in commands if item.action == ObjectPoolAction.ACTIVATE]
    require(
        all(
            item.payload.get("physics_mode") == "kinematic_proxy"
            and item.payload.get("collision_enabled") is False
            and item.payload.get("asset_readiness") == "proxy_only_no_registered_mesh_usd"
            for item in activate_commands
        ),
        "unsafe or incorrectly labelled activation command found",
    )
    checks["commands_match_snapshot_and_events"] = True
    checks["prim_paths_are_deterministic"] = True
    checks["activation_is_kinematic_noncolliding_proxy"] = True

    pool = TwinObjectPoolDryRun()
    pool.apply_all(commands)
    pool_report = pool.report()
    expected_pool = TwinObjectPoolDryRun()
    expected_pool.apply_all(expected_commands)
    expected_pool_report = expected_pool.report()
    require(pool_report == expected_pool_report, "dry-run final lifecycle state mismatch")
    checks["dry_run_lifecycle_is_consistent"] = True

    require(args.rerun.is_file() and args.rerun.stat().st_size > 0, "Rerun recording is empty")
    checks["rerun_recording_is_nonempty"] = True
    try:
        scene_graph_to_snapshot(args.forbidden_scene_graph, seq=0)
    except ValueError as exc:
        require("scripted/fixed" in str(exc), "forbidden graph failed for unrelated reason")
    else:
        raise ValueError("scripted/fixed graph was incorrectly accepted")
    checks["scripted_fixture_is_rejected"] = True

    report = {
        "schema_version": "dream/scene-twin-acceptance-report/v1",
        "status": "PASS",
        "checks": checks,
        "measured_file_counts": {
            "snapshot_seqs": [snapshot.seq for snapshot in snapshots],
            "objects_per_snapshot": [len(snapshot.objects) for snapshot in snapshots],
            "events": len(events),
            "event_types": dict(sorted(Counter(item.type.value for item in events).items())),
            "commands": len(commands),
            "command_actions": dict(
                sorted(Counter(item.action.value for item in commands).items())
            ),
            "final_pool_total": pool_report["total_slots"],
            "final_pool_active": pool_report["active_slots"],
            "final_pool_lost": pool_report["lost_slots"],
            "rerun_bytes": args.rerun.stat().st_size,
        },
        "artifact_sha256": {
            "snapshots": {
                str(path): sha256(path) for path in args.snapshot
            },
            "events": {str(path): sha256(path) for path in args.events},
            "commands": sha256(args.commands),
            "rerun": sha256(args.rerun),
        },
        "scope": "offline_saved_scene_graph_proxy_closed_loop",
        "live_isaac_verified": False,
        "live_omnigibson_verified": False,
        "mesh_usd_verified": False,
        "pose_accuracy_verified": False,
        "performance_claim": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
