"""Readers and validators for existing offline RGB-D + pose recordings."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import cv2
import numpy as np

from .frame_conventions import validate_rigid_transform


LEGACY_G1_RECORDING_SCHEMA = "dream/g1-mapping-recording-audit/v1"


@dataclass(frozen=True)
class G1RecordingFrame:
    recording_dir: Path
    obs_id: int
    stamp_ns: int
    source_record: Mapping[str, Any]

    @property
    def stem(self) -> str:
        return f"{self.obs_id:06d}"

    @property
    def rgb_path(self) -> Path:
        return self.recording_dir / "rgb" / f"{self.stem}.png"

    @property
    def depth_path(self) -> Path:
        return self.recording_dir / "depth" / f"{self.stem}.png"

    @property
    def intrinsics_path(self) -> Path:
        return self.recording_dir / "intrinsics" / f"{self.stem}.npy"

    @property
    def camera_pose_path(self) -> Path:
        return self.recording_dir / "camera_pose" / f"{self.stem}.npy"

    @property
    def base_pose_path(self) -> Path:
        return self.recording_dir / "base_pose" / f"{self.stem}.npy"

    def load_rgb(self) -> np.ndarray:
        bgr = cv2.imread(str(self.rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"failed to read RGB image: {self.rgb_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def load_depth_m(self) -> np.ndarray:
        depth_mm = cv2.imread(str(self.depth_path), cv2.IMREAD_UNCHANGED)
        if depth_mm is None or depth_mm.ndim != 2 or depth_mm.dtype != np.uint16:
            raise ValueError(f"expected uint16 millimetre depth PNG: {self.depth_path}")
        return depth_mm.astype(np.float32) * 1.0e-3

    def load_intrinsics(self) -> np.ndarray:
        intrinsics = np.load(self.intrinsics_path, allow_pickle=False)
        if intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics)):
            raise ValueError(f"invalid camera intrinsics: {self.intrinsics_path}")
        if float(intrinsics[0, 0]) <= 0.0 or float(intrinsics[1, 1]) <= 0.0:
            raise ValueError(f"non-positive focal length: {self.intrinsics_path}")
        return np.asarray(intrinsics, dtype=np.float64)

    def load_map_from_camera(self) -> np.ndarray:
        return validate_rigid_transform(
            np.load(self.camera_pose_path, allow_pickle=False),
            f"map_T_camera[{self.obs_id}]",
        )


class G1MappingRecording:
    """The legacy G1 layout emitted by ``live_g1_dream_mapping.py``.

    Depth PNGs in this layout are millimetres, as confirmed by the producer
    code.  The reader converts them to metres at its boundary.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.manifest_path = self.path / "frames.jsonl"
        if not self.path.is_dir():
            raise FileNotFoundError(f"recording directory does not exist: {self.path}")
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"recording has no frames.jsonl: {self.manifest_path}")

    def frames(self) -> Iterator[G1RecordingFrame]:
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid JSON at {self.manifest_path}:{line_number}"
                    ) from exc
                if not isinstance(record, Mapping):
                    raise ValueError(f"frame record {line_number} must be an object")
                obs_id = record.get("obs_id")
                stamp = record.get("rgb_stamp")
                if isinstance(obs_id, bool) or not isinstance(obs_id, int) or obs_id < 0:
                    raise ValueError(f"frame record {line_number} has invalid obs_id")
                if not isinstance(stamp, (int, float)) or not math.isfinite(float(stamp)):
                    raise ValueError(f"frame record {line_number} has invalid rgb_stamp")
                stamp_ns = int(round(float(stamp) * 1.0e9))
                yield G1RecordingFrame(self.path, obs_id, stamp_ns, record)

    def audit(self, *, max_frames: int = 0) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []
        checked = 0
        previous_obs: int | None = None
        previous_stamp: int | None = None
        first_stamp: int | None = None
        last_stamp: int | None = None
        rgb_shapes: set[tuple[int, ...]] = set()
        depth_shapes: set[tuple[int, ...]] = set()
        depth_valid_pixels = 0
        depth_total_pixels = 0
        sync_delta_values: list[float] = []
        for frame in self.frames():
            if max_frames > 0 and checked >= max_frames:
                break
            checked += 1
            if previous_obs is not None and frame.obs_id <= previous_obs:
                errors.append(f"obs_id is duplicate or reordered at {frame.obs_id}")
            if previous_stamp is not None and frame.stamp_ns <= previous_stamp:
                errors.append(f"rgb_stamp is duplicate or reordered at obs_id {frame.obs_id}")
            previous_obs = frame.obs_id
            previous_stamp = frame.stamp_ns
            first_stamp = frame.stamp_ns if first_stamp is None else first_stamp
            last_stamp = frame.stamp_ns
            missing = [
                str(path)
                for path in (
                    frame.rgb_path,
                    frame.depth_path,
                    frame.intrinsics_path,
                    frame.camera_pose_path,
                    frame.base_pose_path,
                )
                if not path.is_file()
            ]
            if missing:
                errors.append(f"obs_id {frame.obs_id} missing assets: {missing}")
                continue
            try:
                rgb = frame.load_rgb()
                depth = frame.load_depth_m()
                intrinsics = frame.load_intrinsics()
                frame.load_map_from_camera()
                validate_rigid_transform(
                    np.load(frame.base_pose_path, allow_pickle=False),
                    f"map_T_base[{frame.obs_id}]",
                )
                if rgb.shape[:2] != depth.shape:
                    raise ValueError("RGB and depth dimensions differ")
                height, width = depth.shape
                cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
                if not (0.0 <= cx < width and 0.0 <= cy < height):
                    raise ValueError("camera principal point is outside the image")
                rgb_shapes.add(tuple(rgb.shape))
                depth_shapes.add(tuple(depth.shape))
                valid = np.isfinite(depth) & (depth > 0.0)
                depth_valid_pixels += int(np.count_nonzero(valid))
                depth_total_pixels += int(depth.size)
            except (OSError, ValueError) as exc:
                errors.append(f"obs_id {frame.obs_id}: {exc}")
            sync = frame.source_record.get("sync")
            if isinstance(sync, Mapping):
                if sync.get("matched") is not True:
                    warnings.append(f"obs_id {frame.obs_id} was not marked synchronized")
                delta = sync.get("rgb_odom_delta_sec")
                if isinstance(delta, (int, float)) and math.isfinite(float(delta)):
                    sync_delta_values.append(abs(float(delta)))
        duration_sec = (
            0.0
            if first_stamp is None or last_stamp is None
            else max(0.0, (last_stamp - first_stamp) * 1.0e-9)
        )
        capture_rate_hz = (
            None if checked < 2 or duration_sec <= 0.0 else (checked - 1) / duration_sec
        )
        if checked == 0:
            errors.append("recording contains no frame records")
        if len(rgb_shapes) > 1 or len(depth_shapes) > 1:
            warnings.append("recording contains multiple RGB/depth resolutions")
        return {
            "schema_version": LEGACY_G1_RECORDING_SCHEMA,
            "recording_dir": str(self.path),
            "recording_kind": "legacy_g1_mapping_rgbd_map_pose",
            "checked_frames": checked,
            "valid": not errors,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "errors": errors[:50],
            "warnings": warnings[:50],
            "first_stamp_ns": first_stamp,
            "last_stamp_ns": last_stamp,
            "duration_sec": duration_sec,
            "recorded_capture_rate_hz": capture_rate_hz,
            "rgb_shapes": [list(shape) for shape in sorted(rgb_shapes)],
            "depth_shapes": [list(shape) for shape in sorted(depth_shapes)],
            "depth_encoding": "png_16UC1_mm_zero_invalid",
            "depth_scale_m_per_unit": 0.001,
            "depth_valid_ratio": (
                0.0 if depth_total_pixels == 0 else depth_valid_pixels / depth_total_pixels
            ),
            "rgb_odom_delta_sec_max": (
                None if not sync_delta_values else max(sync_delta_values)
            ),
            "rgb_odom_delta_sec_median": (
                None if not sync_delta_values else float(np.median(sync_delta_values))
            ),
            "metric_scope": (
                "recording integrity and recorded capture cadence only; "
                "not object-pose accuracy or live twin latency"
            ),
        }


__all__ = ["G1MappingRecording", "G1RecordingFrame", "LEGACY_G1_RECORDING_SCHEMA"]
