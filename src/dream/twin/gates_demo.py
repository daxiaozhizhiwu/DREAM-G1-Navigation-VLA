"""Explicitly synthetic Gates motion fixtures for integration demonstrations."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .scene_snapshot import SceneTwinSnapshot
from .schemas import ObjectTwinState, TrackingState


GATES_SYNTHETIC_SCENARIO_SCHEMA_VERSION = "dream/synthetic-gates-perception/v1"
SYNTHETIC_GATES_SOURCE = "synthetic_gates_perception_fixture"


def _finite_vector(value: Any, length: int, name: str) -> tuple[float, ...]:
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain {length} finite values") from exc
    if len(result) != length or not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must contain {length} finite values")
    return result


def _quaternion_multiply_xyzw(
    left: Sequence[float], right: Sequence[float]
) -> tuple[float, float, float, float]:
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    result = (
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    )
    norm = math.sqrt(sum(component * component for component in result))
    return tuple(component / norm for component in result)  # type: ignore[return-value]


@dataclass(frozen=True)
class SyntheticKeyframe:
    time_sec: float
    delta_position_m: tuple[float, float, float]
    delta_yaw_deg: float

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SyntheticKeyframe":
        time_sec = float(value["time_sec"])
        delta_yaw_deg = float(value.get("delta_yaw_deg", 0.0))
        if not math.isfinite(time_sec) or time_sec < 0.0:
            raise ValueError("synthetic keyframe time_sec must be finite and non-negative")
        if not math.isfinite(delta_yaw_deg):
            raise ValueError("synthetic keyframe delta_yaw_deg must be finite")
        return cls(
            time_sec=time_sec,
            delta_position_m=_finite_vector(
                value.get("delta_position_m", [0.0, 0.0, 0.0]),
                3,
                "keyframe delta_position_m",
            ),  # type: ignore[arg-type]
            delta_yaw_deg=delta_yaw_deg,
        )


@dataclass(frozen=True)
class SyntheticMotion:
    object_id: str
    start_delay_sec: float
    duration_sec: float
    delta_position_m: tuple[float, float, float]
    delta_yaw_deg: float
    occlusion_start_sec: float | None = None
    occlusion_duration_sec: float = 0.0
    keyframes: tuple[SyntheticKeyframe, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SyntheticMotion":
        raw_keyframes = value.get("keyframes")
        keyframes: tuple[SyntheticKeyframe, ...] = ()
        if raw_keyframes is not None:
            if not isinstance(raw_keyframes, list) or len(raw_keyframes) < 2:
                raise ValueError("synthetic motion keyframes must contain at least two entries")
            keyframes = tuple(SyntheticKeyframe.from_dict(item) for item in raw_keyframes)
            if abs(keyframes[0].time_sec) > 1.0e-9:
                raise ValueError("synthetic motion keyframes must start at time_sec=0")
            if any(
                right.time_sec <= left.time_sec
                for left, right in zip(keyframes, keyframes[1:])
            ):
                raise ValueError("synthetic motion keyframe times must be strictly increasing")
            duration = float(value.get("duration_sec", keyframes[-1].time_sec))
            if abs(duration - keyframes[-1].time_sec) > 1.0e-6:
                raise ValueError("duration_sec must match the final keyframe time_sec")
            final_delta_position = keyframes[-1].delta_position_m
            final_delta_yaw = keyframes[-1].delta_yaw_deg
        else:
            duration = float(value["duration_sec"])
            final_delta_position = _finite_vector(
                value.get("delta_position_m", [0.0, 0.0, 0.0]),
                3,
                "delta_position_m",
            )
            final_delta_yaw = float(value.get("delta_yaw_deg", 0.0))
        start_delay = float(value.get("start_delay_sec", 0.0))
        occlusion = value.get("occlusion")
        occlusion_start = None
        occlusion_duration = 0.0
        if occlusion is not None:
            if not isinstance(occlusion, Mapping):
                raise ValueError("occlusion must be an object")
            occlusion_start = float(occlusion["start_sec"])
            occlusion_duration = float(occlusion["duration_sec"])
        scalars = (start_delay, duration, final_delta_yaw, occlusion_duration)
        if not all(math.isfinite(component) for component in scalars):
            raise ValueError("synthetic motion timing and yaw must be finite")
        if start_delay < 0.0 or duration <= 0.0 or occlusion_duration < 0.0:
            raise ValueError("synthetic motion needs non-negative delay and positive duration")
        if occlusion_start is not None:
            if not math.isfinite(occlusion_start) or occlusion_start < 0.0:
                raise ValueError("occlusion start_sec must be finite and non-negative")
            if occlusion_start + occlusion_duration >= duration:
                raise ValueError("occlusion must end before the motion duration")
        return cls(
            object_id=str(value["object_id"]),
            start_delay_sec=start_delay,
            duration_sec=duration,
            delta_position_m=final_delta_position,
            delta_yaw_deg=final_delta_yaw,
            occlusion_start_sec=occlusion_start,
            occlusion_duration_sec=occlusion_duration,
            keyframes=keyframes,
        )


@dataclass(frozen=True)
class SyntheticGatesScenario:
    scenario_id: str
    rate_hz: float
    motions: tuple[SyntheticMotion, ...]
    description: str
    source_path: Path

    @property
    def duration_sec(self) -> float:
        return max(item.start_delay_sec + item.duration_sec for item in self.motions)

    @classmethod
    def load(cls, path: str | Path) -> "SyntheticGatesScenario":
        source = Path(path).expanduser().resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("synthetic Gates scenario root must be an object")
        if payload.get("schema_version") != GATES_SYNTHETIC_SCENARIO_SCHEMA_VERSION:
            raise ValueError("unsupported synthetic Gates scenario schema_version")
        if payload.get("synthetic_fixture") is not True:
            raise ValueError("Gates demo scenario must explicitly set synthetic_fixture=true")
        raw_motions = payload.get("motions")
        if not isinstance(raw_motions, list) or not raw_motions:
            raise ValueError("synthetic Gates scenario needs a non-empty motions list")
        motions = tuple(SyntheticMotion.from_dict(item) for item in raw_motions)
        object_ids = [item.object_id for item in motions]
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("one synthetic scenario may contain only one motion per object")
        rate = float(payload["rate_hz"])
        if not math.isfinite(rate) or rate <= 0.0 or rate > 120.0:
            raise ValueError("rate_hz must be finite and within (0, 120]")
        return cls(
            scenario_id=str(payload["scenario_id"]),
            rate_hz=rate,
            motions=motions,
            description=str(payload.get("description") or ""),
            source_path=source,
        )


@dataclass(frozen=True)
class ScheduledTwinState:
    offset_sec: float
    state: ObjectTwinState


def _smoothstep(value: float) -> float:
    clamped = min(1.0, max(0.0, value))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def _motion_offset(
    motion: SyntheticMotion, local_time: float
) -> tuple[tuple[float, float, float], float]:
    if not motion.keyframes:
        progress = _smoothstep(local_time / motion.duration_sec)
        return (
            tuple(progress * component for component in motion.delta_position_m),  # type: ignore[return-value]
            progress * motion.delta_yaw_deg,
        )
    if local_time <= motion.keyframes[0].time_sec:
        first = motion.keyframes[0]
        return first.delta_position_m, first.delta_yaw_deg
    if local_time >= motion.keyframes[-1].time_sec:
        last = motion.keyframes[-1]
        return last.delta_position_m, last.delta_yaw_deg
    for left, right in zip(motion.keyframes, motion.keyframes[1:]):
        if local_time <= right.time_sec:
            progress = _smoothstep(
                (local_time - left.time_sec) / (right.time_sec - left.time_sec)
            )
            position = tuple(
                start + progress * (end - start)
                for start, end in zip(
                    left.delta_position_m, right.delta_position_m
                )
            )
            yaw = left.delta_yaw_deg + progress * (
                right.delta_yaw_deg - left.delta_yaw_deg
            )
            return position, yaw  # type: ignore[return-value]
    raise AssertionError("unreachable synthetic keyframe interpolation")


def generate_synthetic_gates_states(
    snapshot: SceneTwinSnapshot,
    scenario: SyntheticGatesScenario,
    *,
    start_stamp_ns: int,
) -> tuple[ScheduledTwinState, ...]:
    """Generate standard states while making fixture provenance unambiguous."""

    if start_stamp_ns < 0:
        raise ValueError("start_stamp_ns must be non-negative")
    objects = snapshot.object_map()
    pending: list[tuple[float, str, TrackingState, tuple[float, ...], tuple[float, ...]]] = []
    period = 1.0 / scenario.rate_hz
    for motion in scenario.motions:
        item = objects.get(motion.object_id)
        if item is None:
            raise KeyError(f"scenario references unknown snapshot object: {motion.object_id}")
        steps = max(1, int(math.ceil(motion.duration_sec * scenario.rate_hz)))
        occlusion_emitted = False
        occlusion_start = motion.occlusion_start_sec
        occlusion_end = (
            None
            if occlusion_start is None
            else occlusion_start + motion.occlusion_duration_sec
        )
        for index in range(steps + 1):
            local_time = min(motion.duration_sec, index * period)
            delta_position, delta_yaw_deg = _motion_offset(motion, local_time)
            position = tuple(
                start + delta
                for start, delta in zip(item.position_m, delta_position)
            )
            yaw = math.radians(delta_yaw_deg)
            yaw_quaternion = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
            quaternion = _quaternion_multiply_xyzw(
                yaw_quaternion, item.quaternion_xyzw
            )
            if (
                occlusion_start is not None
                and occlusion_end is not None
                and occlusion_start <= local_time < occlusion_end
            ):
                if occlusion_emitted:
                    continue
                tracking = TrackingState.OCCLUDED
                occlusion_emitted = True
            else:
                tracking = TrackingState.TRACKING
            pending.append(
                (
                    motion.start_delay_sec + local_time,
                    motion.object_id,
                    tracking,
                    position,
                    quaternion,
                )
            )
    pending.sort(key=lambda item: (item[0], item[1]))
    next_seq: dict[str, int] = {}
    scheduled: list[ScheduledTwinState] = []
    for offset, object_id, tracking, position, quaternion in pending:
        item = objects[object_id]
        seq = next_seq.get(object_id, 0)
        next_seq[object_id] = seq + 1
        scheduled.append(
            ScheduledTwinState(
                offset_sec=offset,
                state=ObjectTwinState(
                    seq=seq,
                    stamp_ns=start_stamp_ns + int(round(offset * 1.0e9)),
                    frame_id=snapshot.frame_id,
                    object_id=object_id,
                    semantic_class=item.semantic_class,
                    asset_id=item.asset_id,
                    position_m=position,  # type: ignore[arg-type]
                    quaternion_xyzw=quaternion,  # type: ignore[arg-type]
                    covariance_6x6=tuple([0.0] * 36),
                    tracking_state=tracking,
                    quality=0.0,
                    visible_ratio=(0.0 if tracking == TrackingState.OCCLUDED else 1.0),
                    source=SYNTHETIC_GATES_SOURCE,
                    parent_id=item.parent_id,
                ),
            )
        )
    return tuple(scheduled)


__all__ = [
    "GATES_SYNTHETIC_SCENARIO_SCHEMA_VERSION",
    "SYNTHETIC_GATES_SOURCE",
    "ScheduledTwinState",
    "SyntheticGatesScenario",
    "SyntheticKeyframe",
    "SyntheticMotion",
    "generate_synthetic_gates_states",
]
