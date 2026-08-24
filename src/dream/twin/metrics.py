"""Measured stream timing, pose error, and occlusion-recovery statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .schemas import ObjectTwinState, TrackingState
from .zmq_protocol import TwinCommandAck


def _stats(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def quaternion_error_rad(
    predicted_xyzw: Sequence[float],
    ground_truth_xyzw: Sequence[float],
    *,
    symmetry_equivalence: str | None = None,
) -> float:
    from .frame_conventions import quaternion_xyzw_to_matrix

    predicted = quaternion_xyzw_to_matrix(predicted_xyzw)
    truth = quaternion_xyzw_to_matrix(ground_truth_xyzw)
    if symmetry_equivalence == "axial_z":
        predicted_axis = predicted[:, 2]
        truth_axis = truth[:, 2]
        dot = float(np.clip(np.dot(predicted_axis, truth_axis), -1.0, 1.0))
        return float(math.acos(dot))
    relative = predicted.T @ truth
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(math.acos(cosine))


@dataclass(frozen=True)
class PoseErrorSample:
    object_id: str
    stamp_ns: int
    translation_error_m: float
    rotation_error_rad: float


def evaluate_pose_pairs(
    predicted: Sequence[ObjectTwinState],
    ground_truth: Sequence[ObjectTwinState],
    *,
    max_stamp_delta_ns: int = 50_000_000,
) -> dict[str, Any]:
    """Nearest-timestamp pose evaluation with explicit source provenance."""

    truth_by_object: dict[str, list[ObjectTwinState]] = {}
    for state in ground_truth:
        truth_by_object.setdefault(state.object_id, []).append(state)
    for states in truth_by_object.values():
        states.sort(key=lambda item: item.stamp_ns)
    samples: list[PoseErrorSample] = []
    unmatched = 0
    for state in predicted:
        candidates = truth_by_object.get(state.object_id, [])
        if not candidates:
            unmatched += 1
            continue
        truth = min(candidates, key=lambda item: abs(item.stamp_ns - state.stamp_ns))
        if abs(truth.stamp_ns - state.stamp_ns) > max_stamp_delta_ns:
            unmatched += 1
            continue
        translation = float(
            np.linalg.norm(np.asarray(state.position_m) - np.asarray(truth.position_m))
        )
        rotation = quaternion_error_rad(
            state.quaternion_xyzw,
            truth.quaternion_xyzw,
            symmetry_equivalence=state.symmetry_equivalence,
        )
        samples.append(
            PoseErrorSample(state.object_id, state.stamp_ns, translation, rotation)
        )
    predicted_sources = sorted({state.source for state in predicted})
    truth_sources = sorted({state.source for state in ground_truth})
    diagnostic = any("diagnostic" in source or "fixture" in source for source in predicted_sources + truth_sources)
    return {
        "schema_version": "dream/twin-pose-accuracy-report/v1",
        "matched_samples": len(samples),
        "unmatched_predictions": unmatched,
        "translation_error_m": _stats([item.translation_error_m for item in samples]),
        "rotation_error_deg": _stats(
            [math.degrees(item.rotation_error_rad) for item in samples]
        ),
        "predicted_sources": predicted_sources,
        "ground_truth_sources": truth_sources,
        "max_stamp_delta_ns": int(max_stamp_delta_ns),
        "real_measurement_claim_allowed": bool(samples) and not diagnostic,
        "diagnostic_or_fixture_input": diagnostic,
    }


class LiveTwinMetrics:
    def __init__(self, *, shared_clock_domain: bool) -> None:
        self.shared_clock_domain = bool(shared_clock_domain)
        self.round_trip_ms: list[float] = []
        self.server_processing_ms: list[float] = []
        self.end_to_end_ms: list[float] = []
        self.pose_stamps: dict[str, list[int]] = {}
        self.command_applied = 0
        self.command_rejected = 0
        self._occlusion_started: dict[str, int] = {}
        self.occlusion_recovery_ms: list[float] = []

    def record_ack(
        self,
        ack: TwinCommandAck,
        *,
        round_trip_ns: int,
        source_stamp_ns: int,
    ) -> None:
        self.round_trip_ms.append(round_trip_ns * 1.0e-6)
        self.server_processing_ms.append(ack.server_processing_ns * 1.0e-6)
        if ack.applied:
            self.command_applied += 1
            if self.shared_clock_domain and ack.applied_ns >= source_stamp_ns:
                self.end_to_end_ms.append((ack.applied_ns - source_stamp_ns) * 1.0e-6)
        else:
            self.command_rejected += 1

    def record_state(self, state: ObjectTwinState) -> None:
        stamps = self.pose_stamps.setdefault(state.object_id, [])
        if not stamps or state.stamp_ns > stamps[-1]:
            stamps.append(state.stamp_ns)
        if state.tracking_state in {TrackingState.OCCLUDED, TrackingState.LOST}:
            self._occlusion_started.setdefault(state.object_id, state.stamp_ns)
        elif state.tracking_state == TrackingState.TRACKING:
            started = self._occlusion_started.pop(state.object_id, None)
            if started is not None and state.stamp_ns >= started:
                self.occlusion_recovery_ms.append((state.stamp_ns - started) * 1.0e-6)

    def report(self) -> dict[str, Any]:
        rates: dict[str, float | None] = {}
        for object_id, stamps in sorted(self.pose_stamps.items()):
            duration = (stamps[-1] - stamps[0]) * 1.0e-9 if len(stamps) >= 2 else 0.0
            rates[object_id] = (
                None if duration <= 0.0 else float((len(stamps) - 1) / duration)
            )
        return {
            "schema_version": "dream/live-twin-metrics/v1",
            "command_applied": self.command_applied,
            "command_rejected": self.command_rejected,
            "round_trip_ms": _stats(self.round_trip_ms),
            "server_processing_ms": _stats(self.server_processing_ms),
            "end_to_end_ms": _stats(self.end_to_end_ms),
            "end_to_end_clock_basis": (
                "shared_unix_clock" if self.shared_clock_domain else "not_computed"
            ),
            "pose_update_rate_hz_by_object": rates,
            "occlusion_recovery_ms": _stats(self.occlusion_recovery_ms),
            "open_occlusions": sorted(self._occlusion_started),
            "measured_samples_present": bool(self.command_applied or self.pose_stamps),
            "performance_claim": False,
        }


__all__ = [
    "LiveTwinMetrics",
    "PoseErrorSample",
    "evaluate_pose_pairs",
    "quaternion_error_rad",
]
