#!/usr/bin/env python3
"""Verify that faulted object updates recover at the OmniGibson consumer."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Iterator


def records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fault-events", type=Path, required=True)
    parser.add_argument("--omnigibson-object-states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.output}")

    fault_events = list(records(args.fault_events))
    applied = [
        value
        for value in records(args.omnigibson_object_states)
        if value.get("status") == "APPLIED"
    ]
    applied_by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    slots_by_id: dict[str, set[str]] = defaultdict(set)
    for value in applied:
        try:
            key = (str(value["object_id"]), int(value["source_frame_seq"]))
        except (KeyError, TypeError, ValueError):
            continue
        applied_by_key[key].append(value)
        if value.get("pool_slot") is not None:
            slots_by_id[key[0]].add(str(value["pool_slot"]))

    dropped_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    forwarded_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for value in fault_events:
        object_id = value.get("object_id")
        if not object_id:
            continue
        decision = str(value.get("decision") or "")
        if decision.startswith("DROP"):
            dropped_by_id[str(object_id)].append(value)
        elif decision.startswith("FORWARD"):
            forwarded_by_id[str(object_id)].append(value)

    recovery: dict[str, dict[str, Any]] = {}
    latency_ms: list[float] = []
    for object_id, dropped in sorted(dropped_by_id.items()):
        last_drop_index = max(int(value["message_index"]) for value in dropped)
        candidates = [
            value
            for value in forwarded_by_id.get(object_id, [])
            if int(value["message_index"]) > last_drop_index
        ]
        matched_event = None
        matched_state = None
        for candidate in candidates:
            key = (object_id, int(candidate["source_frame_seq"]))
            downstream = applied_by_key.get(key, [])
            if downstream:
                matched_event = candidate
                matched_state = downstream[0]
                break
        measured_latency_ms = None
        if matched_event is not None and matched_state is not None:
            forwarded_ns = matched_event.get("forwarded_ns")
            applied_ns = matched_state.get("applied_ns")
            if isinstance(forwarded_ns, int) and isinstance(applied_ns, int):
                measured_latency_ms = max(0.0, (applied_ns - forwarded_ns) * 1.0e-6)
                latency_ms.append(measured_latency_ms)
        recovery[object_id] = {
            "dropped_messages": len(dropped),
            "last_dropped_message_index": last_drop_index,
            "first_recovered_source_frame_seq": (
                None if matched_event is None else int(matched_event["source_frame_seq"])
            ),
            "downstream_applied": matched_state is not None,
            "forward_to_apply_ms": measured_latency_ms,
            "pool_slots_seen": sorted(slots_by_id.get(object_id, set())),
            "stable_pool_slot": len(slots_by_id.get(object_id, set())) == 1,
        }

    target_ids = sorted(dropped_by_id)
    recovered_ids = sorted(
        object_id
        for object_id, value in recovery.items()
        if value["downstream_applied"] and value["stable_pool_slot"]
    )
    downstream_verified = bool(target_ids) and recovered_ids == target_ids
    report = {
        "schema_version": "dream/object-fault-downstream-recovery-report/v1",
        "status": "PASS" if downstream_verified else "FAIL",
        "downstream_twin_recovery_verified": downstream_verified,
        "faulted_object_ids": target_ids,
        "recovered_object_ids": recovered_ids,
        "recovery_by_object": recovery,
        "forward_to_apply_ms": {
            "count": len(latency_ms),
            "max": max(latency_ms) if latency_ms else None,
        },
        "identity_mutations": sum(
            max(0, len(slots_by_id.get(object_id, set())) - 1)
            for object_id in target_ids
        ),
        "interpretation": (
            "same object_id and source sequence observed in OmniGibson after an "
            "injected drop; this is diagnostic transport recovery, not pose truth"
        ),
        "inputs": {
            "fault_events": str(args.fault_events.resolve()),
            "omnigibson_object_states": str(
                args.omnigibson_object_states.resolve()
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if downstream_verified else 2


if __name__ == "__main__":
    raise SystemExit(main())
