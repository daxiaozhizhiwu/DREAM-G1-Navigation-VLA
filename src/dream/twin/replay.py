"""Deterministic conversion from recorded observations and poses to twin states."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .frame_conventions import map_from_object_direct, pose_components
from .pose_backend import OfflinePoseBackend
from .recording import G1MappingRecording, G1RecordingFrame
from .schemas import ObjectTwinState


def replay_states(
    recording: G1MappingRecording,
    backend: OfflinePoseBackend,
    *,
    object_id: str,
    semantic_class: str,
    asset_id: str,
    parent_id: str | None,
    symmetry_equivalence: str | None = None,
    max_frames: int = 0,
) -> tuple[list[ObjectTwinState], list[G1RecordingFrame]]:
    states: list[ObjectTwinState] = []
    used_frames: list[G1RecordingFrame] = []
    for frame in recording.frames():
        if max_frames > 0 and len(used_frames) >= max_frames:
            break
        measurement = backend.measurement_for(frame)
        if measurement is None:
            continue
        map_T_object = map_from_object_direct(
            frame.load_map_from_camera(), measurement.camera_T_object
        )
        position, quaternion = pose_components(map_T_object)
        states.append(
            ObjectTwinState(
                seq=len(states),
                stamp_ns=measurement.stamp_ns,
                frame_id="map",
                object_id=object_id,
                semantic_class=semantic_class,
                asset_id=asset_id,
                position_m=position,  # type: ignore[arg-type]
                quaternion_xyzw=quaternion,  # type: ignore[arg-type]
                covariance_6x6=measurement.covariance_6x6,
                tracking_state=measurement.tracking_state,
                quality=measurement.quality,
                visible_ratio=measurement.visible_ratio,
                source=measurement.source,
                parent_id=parent_id,
                symmetry_equivalence=symmetry_equivalence,
            )
        )
        used_frames.append(frame)
    return states, used_frames


def write_states_jsonl(states: Iterable[ObjectTwinState], path: str | Path) -> Path:
    destination = Path(path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing state log: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        for state in states:
            handle.write(state.to_json())
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    return destination


def read_states_jsonl(path: str | Path) -> list[ObjectTwinState]:
    source = Path(path).expanduser().resolve()
    result: list[ObjectTwinState] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                result.append(ObjectTwinState.from_dict(json.loads(line)))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid twin state at line {line_number}: {exc}") from exc
    return result


def write_rerun_recording(
    states: list[ObjectTwinState],
    frames: list[G1RecordingFrame],
    path: str | Path,
) -> Path:
    if len(states) != len(frames):
        raise ValueError("Rerun export requires one source frame per twin state")
    destination = Path(path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing Rerun file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    import rerun as rr

    rr.init("dream_object_twin_offline", spawn=False)
    rr.save(str(destination))
    trajectory: list[tuple[float, float, float]] = []
    for state, frame in zip(states, frames):
        rr.set_time("twin_seq", sequence=state.seq)
        rr.set_time("sensor_time", timestamp=state.stamp_ns * 1.0e-9)
        rgb = frame.load_rgb()
        depth_m = frame.load_depth_m()
        rr.log("sensor/rgb", rr.Image(rgb))
        rr.log("sensor/depth", rr.DepthImage(depth_m, meter=1.0))
        rr.log(
            f"map/objects/{state.object_id}",
            rr.Transform3D(
                translation=state.position_m,
                quaternion=rr.Quaternion(xyzw=state.quaternion_xyzw),
                axis_length=0.10,
            ),
        )
        trajectory.append(state.position_m)
        rr.log(
            f"map/objects/{state.object_id}/trajectory",
            rr.Points3D(trajectory, radii=0.008),
        )
        rr.log(
            "audit/state",
            rr.TextLog(
                f"{state.tracking_state.value} source={state.source} "
                f"quality={state.quality:.3f} visible={state.visible_ratio:.3f}"
            ),
        )
    return destination


__all__ = [
    "read_states_jsonl",
    "replay_states",
    "write_rerun_recording",
    "write_states_jsonl",
]
