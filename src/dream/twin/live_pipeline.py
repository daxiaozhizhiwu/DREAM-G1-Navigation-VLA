"""Stateful live scene-twin engine shared by file watchers and tests."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .object_pool import (
    ObjectPoolAction,
    ObjectPoolCommand,
    bootstrap_commands,
    event_commands,
    prim_path_for_object,
)
from .scene_diff import diff_scene_snapshots
from .scene_snapshot import SceneTwinSnapshot, scene_graph_to_snapshot
from .schemas import ObjectStateSequenceGate, ObjectTwinState, TwinEvent, TwinEventType
from .sim_command_transform import state_pose_command, transform_command_to_sim
from .sim_map_calibration import SimMapCalibration


@dataclass(frozen=True)
class LiveTwinBatch:
    snapshot: SceneTwinSnapshot | None
    events: tuple[TwinEvent, ...]
    map_commands: tuple[ObjectPoolCommand, ...]
    sim_commands: tuple[ObjectPoolCommand, ...]


class LiveSceneTwinEngine:
    def __init__(self, calibration: SimMapCalibration | None) -> None:
        self.calibration = calibration
        self.previous_snapshot: SceneTwinSnapshot | None = None
        self.next_event_seq = 0
        self.next_command_seq = 0
        self.known_object_ids: set[str] = set()
        self._state_gate = ObjectStateSequenceGate()

    def _sim_commands(
        self, commands: list[ObjectPoolCommand]
    ) -> tuple[ObjectPoolCommand, ...]:
        if self.calibration is None:
            return ()
        return tuple(
            transform_command_to_sim(command, self.calibration) for command in commands
        )

    def process_snapshot(self, snapshot: SceneTwinSnapshot) -> LiveTwinBatch:
        if self.previous_snapshot is None:
            events: list[TwinEvent] = []
            commands = bootstrap_commands(
                snapshot, start_command_seq=self.next_command_seq
            )
        else:
            events = diff_scene_snapshots(
                self.previous_snapshot,
                snapshot,
                start_event_seq=self.next_event_seq,
            )
            commands = event_commands(
                events, start_command_seq=self.next_command_seq
            )
        self.next_event_seq += len(events)
        self.next_command_seq += len(commands)
        self.known_object_ids.update(item.object_id for item in snapshot.objects)
        self.previous_snapshot = snapshot
        return LiveTwinBatch(
            snapshot=snapshot,
            events=tuple(events),
            map_commands=tuple(commands),
            sim_commands=self._sim_commands(commands),
        )

    def process_state(self, state: ObjectTwinState) -> LiveTwinBatch | None:
        if state.object_id not in self.known_object_ids:
            raise ValueError(
                f"pose state references object not initialized by scene graph: {state.object_id}"
            )
        if not self._state_gate.accept(state):
            return None
        if state.tracking_state.value in {"OCCLUDED", "LOST"}:
            command = ObjectPoolCommand(
                command_id=f"cmd_{self.next_command_seq:08d}",
                seq=self.next_command_seq,
                stamp_ns=state.stamp_ns,
                action=ObjectPoolAction.MARK_LOST,
                object_id=state.object_id,
                prim_path=prim_path_for_object(state.object_id),
                payload={
                    "tracking_state": state.tracking_state.value,
                    "retain_last_pose": True,
                    "source_state_seq": state.seq,
                    "source": state.source,
                },
            )
        else:
            command = state_pose_command(state, command_seq=self.next_command_seq)
        self.next_command_seq += 1
        commands = [command]
        return LiveTwinBatch(
            snapshot=None,
            events=(),
            map_commands=(command,),
            sim_commands=self._sim_commands(commands),
        )

    def process_event(self, event: TwinEvent) -> LiveTwinBatch:
        if event.object_id not in self.known_object_ids:
            raise ValueError(f"event references unknown object: {event.object_id}")
        if event.type not in {TwinEventType.ATTACH, TwinEventType.DETACH}:
            raise ValueError("live external event input only accepts ATTACH or DETACH")
        if event.seq < self.next_event_seq:
            raise ValueError("external event seq is stale or collides with scene events")
        self.next_event_seq = event.seq + 1
        commands = event_commands([event], start_command_seq=self.next_command_seq)
        self.next_command_seq += len(commands)
        return LiveTwinBatch(
            snapshot=None,
            events=(event,),
            map_commands=tuple(commands),
            sim_commands=self._sim_commands(commands),
        )


def infer_graph_sequence(path: Path, previous_seq: int | None) -> int:
    candidates = re.findall(r"auto_(\d+)", str(path))
    inferred = int(candidates[-1]) if candidates else 0
    if previous_seq is None:
        return inferred
    return max(previous_seq + 1, inferred)


def scene_graph_candidates(mapping_run_dir: Path) -> list[Path]:
    run_dir = Path(mapping_run_dir)
    candidates: list[Path] = []
    total = run_dir / "total_scene_graph_latest.json"
    if total.is_file():
        candidates.append(total)
    latest_auto = run_dir / "auto_scene_graph_latest.json"
    if latest_auto.is_file():
        try:
            payload = json.loads(latest_auto.read_text(encoding="utf-8"))
            output = payload.get("scene_graph_output_dir")
            if output:
                candidates.append(Path(str(output)) / "scene_graph.json")
        except (OSError, json.JSONDecodeError):
            pass
    relation_root = run_dir / "relation_graph"
    if relation_root.is_dir():
        candidates.extend(relation_root.glob("auto_*/scene_graph.json"))
    unique: dict[str, Path] = {str(path.resolve()): path.resolve() for path in candidates if path.is_file()}
    return sorted(unique.values(), key=lambda path: path.stat().st_mtime_ns, reverse=True)


def newest_admissible_snapshot(
    mapping_run_dir: Path,
    *,
    seen_source_sha256: set[str],
    previous_seq: int | None,
) -> tuple[SceneTwinSnapshot | None, list[str]]:
    errors: list[str] = []
    for path in scene_graph_candidates(mapping_run_dir):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen_source_sha256:
            # Candidates are newest-first. Once the newest admissible source is
            # already consumed, older historical snapshots must not be replayed
            # backwards by the live watcher.
            return None, errors
        seq = infer_graph_sequence(path, previous_seq)
        try:
            return scene_graph_to_snapshot(path, seq=seq), errors
        except (OSError, ValueError) as exc:
            errors.append(f"{path}: {exc}")
            seen_source_sha256.add(digest)
    return None, errors


__all__ = [
    "LiveSceneTwinEngine",
    "LiveTwinBatch",
    "infer_graph_sequence",
    "newest_admissible_snapshot",
    "scene_graph_candidates",
]
