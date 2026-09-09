#!/usr/bin/env python3
"""Measure entry/exit latency of recorded SONIC navigation primitives."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def yaw_rad_wxyz(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values / np.maximum(np.linalg.norm(values, axis=1)[:, None], 1e-9)
    w, x, y, z = values.T
    return np.unwrap(np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    ))


def first_sustained(mask: np.ndarray, samples: int) -> int | None:
    if len(mask) < samples:
        return None
    counts = np.convolve(
        np.asarray(mask, dtype=np.int8),
        np.ones(samples, dtype=np.int8),
        mode="valid",
    )
    matches = np.flatnonzero(counts >= samples)
    return int(matches[0]) if matches.size else None


def inferred_boundaries(archive, rate_hz: float) -> dict[str, int]:
    leg = np.sqrt(np.nanmean(archive["body_dq"][:, :12] ** 2, axis=1))
    angular = np.linalg.norm(archive["base_ang_vel"], axis=1)
    activity = np.nan_to_num(leg) + 0.35 * np.nan_to_num(angular)
    activity = np.convolve(activity, np.ones(5) / 5.0, mode="same")
    active = np.flatnonzero(activity >= 0.12)
    if not active.size:
        raise ValueError("no sustained body motion")
    motion_start = int(active[0])
    motion_end = int(active[-1]) + 1
    margin = max(1, int(round(0.75 * rate_hz)))
    return {
        "motion_start": motion_start,
        "loop_start": motion_start + margin,
        "loop_end": motion_end - margin,
        "motion_end": motion_end,
    }


def latency(index: int | None, start: int, dt_s: float) -> float | None:
    return None if index is None else round((index - start) * dt_s, 4)


def analyze_recording(path: Path) -> dict[str, object]:
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    with np.load(path / "frames.npz") as archive:
        timestamps = np.asarray(archive["timestamp_unix"], dtype=np.float64)
        dt_s = float(np.median(np.diff(timestamps)))
        rate_hz = 1.0 / dt_s
        boundaries = metadata.get("phase_boundaries")
        if not isinstance(boundaries, dict):
            boundaries = inferred_boundaries(archive, rate_hz)
        boundaries = {key: int(value) for key, value in boundaries.items()}
        motion_start = boundaries["motion_start"]
        loop_start = boundaries["loop_start"]
        loop_end = boundaries["loop_end"]
        motion_end = boundaries["motion_end"]
        # ContinuousTokenNavigationSequencer begins ten frames before the
        # annotated motion onset to preserve the recorded entry posture.
        command_start = max(0, motion_start - 10)
        sustained_samples = max(2, int(round(0.16 * rate_hz)))

        leg_activity = np.sqrt(
            np.nanmean(archive["body_dq"][:, :12] ** 2, axis=1)
        )
        base_yaw = yaw_rad_wxyz(archive["base_quat"])
        torso_yaw = yaw_rad_wxyz(archive["body_torso_quat"])
        waist_yaw = np.asarray(archive["body_q_measured"][:, 12], dtype=float)
        xy = np.asarray(archive["base_trans_measured"][:, :2], dtype=float)

        def onset(values: np.ndarray, threshold: float) -> int | None:
            relative = np.abs(values - values[command_start])
            hit = first_sustained(
                relative[command_start:] >= threshold,
                sustained_samples,
            )
            return None if hit is None else command_start + hit

        leg_hit = first_sustained(
            leg_activity[command_start:] >= 0.12,
            sustained_samples,
        )
        leg_hit = None if leg_hit is None else command_start + leg_hit
        displacement = np.linalg.norm(xy - xy[command_start], axis=1)
        translation_observable = bool(np.nanmax(displacement) >= 0.001)
        move_hit = (
            first_sustained(
                displacement[command_start:] >= 0.01,
                sustained_samples,
            )
            if translation_observable
            else None
        )
        move_hit = None if move_hit is None else command_start + move_hit
        one_degree = math.radians(1.0)
        return {
            "recording": path.name,
            "primitive": metadata["primitive"],
            "repetition": metadata.get("repetition"),
            "sample_rate_hz": round(rate_hz, 3),
            "command_to_leg_activity_s": latency(leg_hit, command_start, dt_s),
            "command_to_base_yaw_1deg_s": latency(
                onset(base_yaw, one_degree), command_start, dt_s
            ),
            "command_to_torso_yaw_1deg_s": latency(
                onset(torso_yaw, one_degree), command_start, dt_s
            ),
            "command_to_waist_yaw_1deg_s": latency(
                onset(waist_yaw, one_degree), command_start, dt_s
            ),
            "command_to_translation_1cm_s": latency(
                move_hit, command_start, dt_s
            ),
            "translation_observable": translation_observable,
            "command_to_stable_loop_s": round(
                (loop_start - command_start) * dt_s, 4
            ),
            "recorded_exit_to_stand_s": round(
                (motion_end - loop_end) * dt_s, 4
            ),
        }


def summarize(records: list[dict[str, object]]) -> dict[str, object]:
    result = {}
    numeric_keys = (
        "command_to_leg_activity_s",
        "command_to_base_yaw_1deg_s",
        "command_to_torso_yaw_1deg_s",
        "command_to_waist_yaw_1deg_s",
        "command_to_translation_1cm_s",
        "command_to_stable_loop_s",
        "recorded_exit_to_stand_s",
    )
    for primitive in sorted({str(record["primitive"]) for record in records}):
        group = [record for record in records if record["primitive"] == primitive]
        metrics = {"samples": len(group)}
        for key in numeric_keys:
            values = [float(record[key]) for record in group if record[key] is not None]
            metrics[key] = None if not values else {
                "median": round(float(np.median(values)), 4),
                "minimum": round(min(values), 4),
                "maximum": round(max(values), 4),
            }
        result[primitive] = metrics
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.recording_root.glob("*/frames.npz"))
    records = []
    for frames in paths:
        metadata = json.loads(
            (frames.parent / "metadata.json").read_text(encoding="utf-8")
        )
        primitive = str(metadata.get("primitive", ""))
        if primitive.startswith(("forward_", "turn_")):
            records.append(analyze_recording(frames.parent))
    document = {
        "format": "sonic_token_motion_latency_v1",
        "source": str(args.recording_root.resolve()),
        "measurement_notes": [
            "Latency is measured from the token sequencer enter_start frame.",
            "Onsets must persist for 0.16 s to reject one-frame motion noise.",
            "Real recordings expose IMU/base yaw and joints but no global XY translation; null translation latency is not zero displacement.",
        ],
        "records": records,
        "summary": summarize(records),
    }
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
