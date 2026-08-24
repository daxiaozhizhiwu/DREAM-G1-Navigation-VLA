"""Deterministic structural differences between two scene twin snapshots."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from .scene_snapshot import SceneTwinObject, SceneTwinSnapshot
from .schemas import TwinEvent, TwinEventType


def _translation_distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)))


def _quaternion_angle_rad(left: Sequence[float], right: Sequence[float]) -> float:
    dot = abs(sum(float(a) * float(b) for a, b in zip(left, right)))
    return 2.0 * math.acos(min(1.0, max(-1.0, dot)))


def _maximum_size_delta(left: SceneTwinObject, right: SceneTwinObject) -> float:
    return max(abs(a - b) for a, b in zip(left.proxy.size_m, right.proxy.size_m))


def diff_scene_snapshots(
    previous: SceneTwinSnapshot,
    current: SceneTwinSnapshot,
    *,
    start_event_seq: int = 0,
    translation_threshold_m: float = 0.05,
    rotation_threshold_rad: float = math.radians(5.0),
    size_threshold_m: float = 0.05,
) -> list[TwinEvent]:
    """Create graph-delta events without interpreting them as physical truth.

    An object absent from the next graph becomes ``LOST`` rather than ``REMOVE``.
    This preserves the last simulator pose because a graph omission is not proof
    that the physical object ceased to exist.
    """

    if current.seq <= previous.seq:
        raise ValueError("current snapshot seq must be greater than previous seq")
    if previous.frame_id != current.frame_id:
        raise ValueError("snapshots must use the same frame_id")
    if start_event_seq < 0:
        raise ValueError("start_event_seq must be non-negative")
    for name, value in {
        "translation_threshold_m": translation_threshold_m,
        "rotation_threshold_rad": rotation_threshold_rad,
        "size_threshold_m": size_threshold_m,
    }.items():
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")

    old = previous.object_map()
    new = current.object_map()
    specifications: list[tuple[TwinEventType, str, dict[str, Any]]] = []

    for object_id in sorted(new.keys() - old.keys()):
        specifications.append(
            (
                TwinEventType.SPAWN,
                object_id,
                {
                    "current_object": new[object_id].to_dict(),
                    "frame_id": current.frame_id,
                    "reason": "present_in_current_snapshot_only",
                    "source_snapshot_id": current.snapshot_id,
                },
            )
        )
    for object_id in sorted(old.keys() - new.keys()):
        specifications.append(
            (
                TwinEventType.LOST,
                object_id,
                {
                    "previous_object": old[object_id].to_dict(),
                    "reason": "missing_from_current_snapshot_no_visibility_proof",
                    "source_snapshot_id": current.snapshot_id,
                },
            )
        )
    for object_id in sorted(old.keys() & new.keys()):
        before = old[object_id]
        after = new[object_id]
        if (before.parent_id, before.parent_relation) != (
            after.parent_id,
            after.parent_relation,
        ):
            specifications.append(
                (
                    TwinEventType.REPARENT,
                    object_id,
                    {
                        "previous_parent_id": before.parent_id,
                        "current_parent_id": after.parent_id,
                        "previous_parent_relation": before.parent_relation,
                        "current_parent_relation": after.parent_relation,
                        "source_snapshot_id": current.snapshot_id,
                    },
                )
            )
        translation_delta = _translation_distance(before.position_m, after.position_m)
        rotation_delta = _quaternion_angle_rad(
            before.quaternion_xyzw, after.quaternion_xyzw
        )
        size_delta = _maximum_size_delta(before, after)
        changes = []
        if translation_delta > translation_threshold_m:
            changes.append("translation")
        if rotation_delta > rotation_threshold_rad:
            changes.append("rotation")
        if size_delta > size_threshold_m:
            changes.append("proxy_size")
        if changes:
            specifications.append(
                (
                    TwinEventType.MOVE,
                    object_id,
                    {
                        "current_object": after.to_dict(),
                        "frame_id": current.frame_id,
                        "changes": changes,
                        "translation_delta_m": translation_delta,
                        "rotation_delta_rad": rotation_delta,
                        "proxy_size_delta_m": size_delta,
                        "source_snapshot_id": current.snapshot_id,
                        "interpretation": "scene_graph_delta_not_physical_ground_truth",
                    },
                )
            )

    events: list[TwinEvent] = []
    for offset, (event_type, object_id, delta) in enumerate(specifications):
        seq = start_event_seq + offset
        events.append(
            TwinEvent(
                event_id=f"evt_{seq:08d}",
                seq=seq,
                stamp_ns=current.stamp_ns,
                type=event_type,
                object_id=object_id,
                state_delta=delta,
            )
        )
    return events


def write_events_jsonl(events: Iterable[TwinEvent], path: Path) -> Path:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing event stream: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":")))
            stream.write("\n")
    return output


def load_events_jsonl(path: Path) -> list[TwinEvent]:
    events: list[TwinEvent] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        try:
            events.append(TwinEvent.from_dict(value))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid event at line {line_number}: {exc}") from exc
    return events


__all__ = ["diff_scene_snapshots", "load_events_jsonl", "write_events_jsonl"]
