#!/usr/bin/env python3
"""Capture a high-quality handheld RealSense D435i RGB-D baseline dataset.

The saved RGB filenames are directly suitable for COLMAP. Every RGB image has
an aligned uint16 depth PNG with the same stem plus ``_depth`` and a metadata
record describing synchronization, intrinsics, depth scale, and image quality.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError as exc:  # Keep --help useful on a laptop before setup.
    rs = None
    REALSENSE_IMPORT_ERROR = exc
else:
    REALSENSE_IMPORT_ERROR = None


WINDOW_NAME = "D435i handheld baseline capture"


@dataclass
class QualityMetrics:
    blur_score: float
    valid_depth_ratio: float
    median_depth_m: float | None
    mean_brightness: float
    dark_ratio: float
    bright_ratio: float
    score: float
    accepted: bool
    rejection_reasons: list[str]


@dataclass
class CapturedFrame:
    color_bgr: np.ndarray
    aligned_depth: np.ndarray
    raw_depth: np.ndarray | None
    color_timestamp_ms: float
    depth_timestamp_ms: float
    color_frame_number: int
    depth_frame_number: int
    quality: QualityMetrics


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def atomic_write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def stream_intrinsics_payload(intrinsics: Any) -> dict[str, Any]:
    return {
        "width": int(intrinsics.width),
        "height": int(intrinsics.height),
        "fx": float(intrinsics.fx),
        "fy": float(intrinsics.fy),
        "ppx": float(intrinsics.ppx),
        "ppy": float(intrinsics.ppy),
        "distortion_model": str(intrinsics.model),
        "distortion_coefficients": [float(value) for value in intrinsics.coeffs],
        "K": [
            [float(intrinsics.fx), 0.0, float(intrinsics.ppx)],
            [0.0, float(intrinsics.fy), float(intrinsics.ppy)],
            [0.0, 0.0, 1.0],
        ],
    }


def extrinsics_payload(extrinsics: Any) -> dict[str, Any]:
    rotation = np.asarray(extrinsics.rotation, dtype=np.float64).reshape((3, 3))
    translation = np.asarray(extrinsics.translation, dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return {
        "rotation_row_major": rotation.tolist(),
        "translation_m": translation.tolist(),
        "T_target_from_source": transform.tolist(),
    }


def evaluate_quality(
    color_bgr: np.ndarray,
    aligned_depth: np.ndarray,
    depth_scale_m: float,
    *,
    min_depth_m: float,
    max_depth_m: float,
    min_blur_score: float,
    min_valid_depth_ratio: float,
    max_clipped_ratio: float,
) -> QualityMetrics:
    gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    dark_ratio = float(np.mean(gray <= 5))
    bright_ratio = float(np.mean(gray >= 250))
    depth_m = aligned_depth.astype(np.float32) * float(depth_scale_m)
    valid = np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    valid_depth_ratio = float(np.mean(valid))
    median_depth_m = float(np.median(depth_m[valid])) if np.any(valid) else None

    reasons: list[str] = []
    if blur_score < min_blur_score:
        reasons.append("blur")
    if valid_depth_ratio < min_valid_depth_ratio:
        reasons.append("low_depth_coverage")
    if dark_ratio > max_clipped_ratio:
        reasons.append("underexposed")
    if bright_ratio > max_clipped_ratio:
        reasons.append("overexposed")

    # Log scaling keeps one high-frequency texture from overwhelming depth and
    # exposure quality while still selecting the sharpest frame in a burst.
    score = (
        math.log1p(max(0.0, blur_score))
        + 2.0 * valid_depth_ratio
        - 2.0 * dark_ratio
        - 2.0 * bright_ratio
    )
    return QualityMetrics(
        blur_score=blur_score,
        valid_depth_ratio=valid_depth_ratio,
        median_depth_m=median_depth_m,
        mean_brightness=mean_brightness,
        dark_ratio=dark_ratio,
        bright_ratio=bright_ratio,
        score=float(score),
        accepted=not reasons,
        rejection_reasons=reasons,
    )


def thumbnail(gray_or_bgr: np.ndarray) -> np.ndarray:
    if gray_or_bgr.ndim == 3:
        gray_or_bgr = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray_or_bgr, (96, 54), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32)


def novelty_score(current: np.ndarray, previous: np.ndarray | None) -> float:
    if previous is None:
        return float("inf")
    return float(np.mean(np.abs(thumbnail(current) - previous)))


def device_info(device: Any) -> dict[str, str | None]:
    fields = {
        "name": rs.camera_info.name,
        "serial_number": rs.camera_info.serial_number,
        "firmware_version": rs.camera_info.firmware_version,
        "product_id": rs.camera_info.product_id,
        "usb_type_descriptor": rs.camera_info.usb_type_descriptor,
    }
    result: dict[str, str | None] = {}
    for key, field in fields.items():
        try:
            result[key] = device.get_info(field) if device.supports(field) else None
        except RuntimeError:
            result[key] = None
    return result


def list_devices() -> int:
    if rs is None:
        print(f"pyrealsense2 is unavailable: {REALSENSE_IMPORT_ERROR}", file=sys.stderr)
        return 2
    try:
        devices = list(rs.context().query_devices())
    except RuntimeError as exc:
        print(
            "RealSense device discovery failed. Check that the camera is connected, "
            "librealsense udev rules are installed, and no container blocks udev.\n"
            f"SDK error: {exc}",
            file=sys.stderr,
        )
        return 2
    if not devices:
        print("No RealSense device found.")
        return 1
    for index, device in enumerate(devices):
        print(json.dumps({"index": index, **device_info(device)}, ensure_ascii=False, indent=2))
    return 0


class CaptureSession:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = self._make_output_dir(args)
        self.rgb_dir = self.output_dir / "rgb"
        self.depth_dir = self.output_dir / "depth"
        self.raw_depth_dir = self.output_dir / "depth_raw"
        self.metadata_dir = self.output_dir / "metadata"
        self.calibration_dir = self.output_dir / "calibration"
        for directory in (self.rgb_dir, self.depth_dir, self.metadata_dir, self.calibration_dir):
            directory.mkdir(parents=True, exist_ok=False)
        if args.save_raw_depth:
            self.raw_depth_dir.mkdir(parents=True, exist_ok=False)

        self.pipeline = rs.pipeline()
        self.align = rs.align(rs.stream.color)
        self.active_records: list[dict[str, Any]] = []
        self.next_index = 0
        self.last_saved_thumb: np.ndarray | None = None
        self.auto_enabled = bool(args.start_auto)
        self.last_trigger_monotonic = 0.0
        self.message = "SPACE/click: capture | A: auto | D: delete last | Q/ESC: finish"
        self.mouse_capture_requested = False
        self.profile = None
        self.depth_scale_m = 0.001
        self.session_payload: dict[str, Any] = {}
        self.finished = False

    @staticmethod
    def _make_output_dir(args: argparse.Namespace) -> Path:
        root = Path(args.output_root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        name = args.session_name.strip() if args.session_name else datetime.now().strftime("d435i_%Y%m%d_%H%M%S")
        destination = root / name
        if destination.exists():
            raise FileExistsError(
                f"Output session already exists: {destination}. Use a new --session-name."
            )
        destination.mkdir(parents=False)
        return destination

    def start(self) -> None:
        config = rs.config()
        if self.args.serial:
            config.enable_device(self.args.serial)
        config.enable_stream(
            rs.stream.color,
            self.args.color_width,
            self.args.color_height,
            rs.format.bgr8,
            self.args.fps,
        )
        config.enable_stream(
            rs.stream.depth,
            self.args.depth_width,
            self.args.depth_height,
            rs.format.z16,
            self.args.fps,
        )
        if self.args.record_bag:
            config.enable_record_to_file(str(self.output_dir / "realsense_raw.bag"))

        self.profile = self.pipeline.start(config)
        device = self.profile.get_device()
        depth_sensor = device.first_depth_sensor()
        self.depth_scale_m = float(depth_sensor.get_depth_scale())
        self._configure_depth_sensor(depth_sensor)

        color_profile = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        depth_profile = self.profile.get_stream(rs.stream.depth).as_video_stream_profile()
        color_intrinsics = color_profile.get_intrinsics()
        depth_intrinsics = depth_profile.get_intrinsics()
        depth_to_color = depth_profile.get_extrinsics_to(color_profile)
        color_payload = stream_intrinsics_payload(color_intrinsics)
        depth_payload = stream_intrinsics_payload(depth_intrinsics)

        np.save(self.calibration_dir / "color_K.npy", np.asarray(color_payload["K"], dtype=np.float32))
        np.save(self.calibration_dir / "aligned_depth_K.npy", np.asarray(color_payload["K"], dtype=np.float32))
        atomic_write_json(self.calibration_dir / "color_intrinsics.json", color_payload)
        atomic_write_json(self.calibration_dir / "depth_intrinsics.json", depth_payload)
        atomic_write_json(
            self.calibration_dir / "depth_to_color_extrinsics.json",
            extrinsics_payload(depth_to_color),
        )

        self.session_payload = {
            "schema_version": "dream_d435i_handheld_capture/v1",
            "created_at": now_iso(),
            "finished_at": None,
            "output_dir": str(self.output_dir),
            "device": device_info(device),
            "capture_profile": {
                "color": [self.args.color_width, self.args.color_height, self.args.fps],
                "depth": [self.args.depth_width, self.args.depth_height, self.args.fps],
                "aligned_depth_resolution": [self.args.color_width, self.args.color_height],
                "rgb_format": self.args.rgb_format,
                "jpeg_quality": self.args.jpeg_quality if self.args.rgb_format == "jpg" else None,
                "depth_format": "uint16_png",
                "depth_scale_m_per_unit": self.depth_scale_m,
                "depth_divisor_to_meters": 1.0 / self.depth_scale_m,
            },
            "quality_thresholds": {
                "min_blur_score": self.args.min_blur_score,
                "min_valid_depth_ratio": self.args.min_valid_depth_ratio,
                "min_depth_m": self.args.min_depth_m,
                "max_depth_m": self.args.max_depth_m,
                "max_clipped_ratio": self.args.max_clipped_ratio,
                "min_novelty_score": self.args.min_novelty_score,
            },
            "controls": {
                "capture": "left mouse button, SPACE, or C",
                "toggle_auto": "A",
                "delete_last": "D",
                "finish": "Q or ESC",
            },
            "paths": {
                "rgb": "rgb/<frame>.jpg|png",
                "aligned_depth": "depth/<frame>_depth.png",
                "metadata": "metadata/<frame>.json",
                "captures": "captures.json",
                "calibration": "calibration/",
            },
            "active_capture_count": 0,
            "deleted_capture_count": 0,
            "captures": [],
        }
        self._write_session()

        usb_type = self.session_payload["device"].get("usb_type_descriptor")
        if usb_type and not str(usb_type).startswith("3"):
            print(f"[warning] Camera reports USB {usb_type}; USB3 is strongly recommended.")
        print(f"[capture] output: {self.output_dir}")
        print(f"[capture] depth scale: {self.depth_scale_m:.9f} m/unit")
        print(f"[capture] warming up auto exposure for {self.args.warmup_frames} frames...")
        for _ in range(self.args.warmup_frames):
            self.pipeline.wait_for_frames(timeout_ms=5000)

    def _configure_depth_sensor(self, sensor: Any) -> None:
        presets = {
            "default": rs.rs400_visual_preset.default,
            "high_accuracy": rs.rs400_visual_preset.high_accuracy,
            "high_density": rs.rs400_visual_preset.high_density,
            "medium_density": rs.rs400_visual_preset.medium_density,
        }
        try:
            if sensor.supports(rs.option.visual_preset):
                sensor.set_option(rs.option.visual_preset, float(presets[self.args.depth_preset]))
            if sensor.supports(rs.option.emitter_enabled):
                sensor.set_option(rs.option.emitter_enabled, 1.0)
            if sensor.supports(rs.option.laser_power):
                option_range = sensor.get_option_range(rs.option.laser_power)
                sensor.set_option(rs.option.laser_power, float(option_range.max))
        except RuntimeError as exc:
            print(f"[warning] Could not apply all depth options: {exc}")

    def _wait_frame(self) -> CapturedFrame:
        frames = self.pipeline.wait_for_frames(timeout_ms=5000)
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        if not color or not depth:
            raise RuntimeError("Incomplete RGB-D frameset")
        aligned = self.align.process(frames)
        aligned_depth = aligned.get_depth_frame()
        aligned_color = aligned.get_color_frame()
        if not aligned_depth or not aligned_color:
            raise RuntimeError("Depth-to-color alignment failed")
        color_bgr = np.asanyarray(aligned_color.get_data()).copy()
        depth_array = np.asanyarray(aligned_depth.get_data()).copy()
        raw_depth = np.asanyarray(depth.get_data()).copy() if self.args.save_raw_depth else None
        quality = evaluate_quality(
            color_bgr,
            depth_array,
            self.depth_scale_m,
            min_depth_m=self.args.min_depth_m,
            max_depth_m=self.args.max_depth_m,
            min_blur_score=self.args.min_blur_score,
            min_valid_depth_ratio=self.args.min_valid_depth_ratio,
            max_clipped_ratio=self.args.max_clipped_ratio,
        )
        return CapturedFrame(
            color_bgr=color_bgr,
            aligned_depth=depth_array,
            raw_depth=raw_depth,
            color_timestamp_ms=float(aligned_color.get_timestamp()),
            depth_timestamp_ms=float(aligned_depth.get_timestamp()),
            color_frame_number=int(aligned_color.get_frame_number()),
            depth_frame_number=int(aligned_depth.get_frame_number()),
            quality=quality,
        )

    def collect_best_burst(self) -> CapturedFrame:
        candidates: list[CapturedFrame] = []
        for index in range(self.args.burst_count):
            candidate = self._wait_frame()
            candidates.append(candidate)
            if self.args.burst_interval_ms > 0 and index + 1 < self.args.burst_count:
                time.sleep(self.args.burst_interval_ms / 1000.0)
        accepted = [item for item in candidates if item.quality.accepted]
        pool = accepted or candidates
        return max(pool, key=lambda item: item.quality.score)

    def save(self, frame: CapturedFrame, trigger: str, novelty: float) -> bool:
        if not frame.quality.accepted and not self.args.accept_low_quality:
            reasons = ",".join(frame.quality.rejection_reasons)
            self.message = f"REJECTED: {reasons}; hold still/reframe and retry"
            print(f"[capture] {self.message}")
            return False
        if trigger == "auto" and novelty < self.args.min_novelty_score:
            self.message = f"AUTO SKIP: scene change {novelty:.2f} is too small"
            return False

        index = self.next_index
        self.next_index += 1
        stem = f"{index:06d}"
        rgb_name = f"{stem}.{self.args.rgb_format}"
        rgb_path = self.rgb_dir / rgb_name
        depth_path = self.depth_dir / f"{stem}_depth.png"
        raw_depth_path = self.raw_depth_dir / f"{stem}_depth_raw.png"

        rgb_temp = rgb_path.with_name(f".{rgb_path.stem}.tmp{rgb_path.suffix}")
        depth_temp = depth_path.with_name(f".{depth_path.stem}.tmp.png")
        rgb_options = (
            [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality]
            if self.args.rgb_format == "jpg"
            else [cv2.IMWRITE_PNG_COMPRESSION, self.args.png_compression]
        )
        if not cv2.imwrite(str(rgb_temp), frame.color_bgr, rgb_options):
            raise RuntimeError(f"Failed to write {rgb_temp}")
        if not cv2.imwrite(str(depth_temp), frame.aligned_depth):
            raise RuntimeError(f"Failed to write {depth_temp}")
        os.replace(rgb_temp, rgb_path)
        os.replace(depth_temp, depth_path)
        if self.args.save_raw_depth and frame.raw_depth is not None:
            raw_temp = raw_depth_path.with_name(f".{raw_depth_path.stem}.tmp.png")
            if not cv2.imwrite(str(raw_temp), frame.raw_depth):
                raise RuntimeError(f"Failed to write {raw_temp}")
            os.replace(raw_temp, raw_depth_path)

        record = {
            "capture_index": index,
            "capture_id": stem,
            "captured_at": now_iso(),
            "trigger": trigger,
            "rgb_path": str(rgb_path.relative_to(self.output_dir)),
            "depth_path": str(depth_path.relative_to(self.output_dir)),
            "raw_depth_path": (
                str(raw_depth_path.relative_to(self.output_dir))
                if self.args.save_raw_depth and frame.raw_depth is not None
                else None
            ),
            "color_timestamp_ms": frame.color_timestamp_ms,
            "depth_timestamp_ms": frame.depth_timestamp_ms,
            "rgb_depth_delta_ms": abs(frame.color_timestamp_ms - frame.depth_timestamp_ms),
            "color_frame_number": frame.color_frame_number,
            "depth_frame_number": frame.depth_frame_number,
            "novelty_score": None if math.isinf(novelty) else novelty,
            "quality": asdict(frame.quality),
            "depth_scale_m_per_unit": self.depth_scale_m,
            "intrinsics_path": "calibration/color_intrinsics.json",
        }
        atomic_write_json(self.metadata_dir / f"{stem}.json", record)
        self.active_records.append(record)
        self.last_saved_thumb = thumbnail(frame.color_bgr)
        with (self.output_dir / "capture_events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "capture", **record}, ensure_ascii=False) + "\n")
        self._write_session()
        warning = " WARNING" if not frame.quality.accepted else ""
        self.message = (
            f"SAVED {rgb_name}{warning} | sharp={frame.quality.blur_score:.0f} "
            f"depth={frame.quality.valid_depth_ratio:.0%}"
        )
        print(f"[capture] {self.message}")
        return True

    def delete_last(self) -> None:
        if not self.active_records:
            self.message = "Nothing to delete"
            return
        record = self.active_records.pop()
        paths = [record["rgb_path"], record["depth_path"], record.get("raw_depth_path")]
        for raw in paths:
            if raw:
                (self.output_dir / raw).unlink(missing_ok=True)
        (self.metadata_dir / f"{record['capture_id']}.json").unlink(missing_ok=True)
        with (self.output_dir / "capture_events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"event": "delete", "capture_id": record["capture_id"], "deleted_at": now_iso()},
                    ensure_ascii=False,
                )
                + "\n"
            )
        self.session_payload["deleted_capture_count"] += 1
        if self.active_records:
            last_rgb = cv2.imread(str(self.output_dir / self.active_records[-1]["rgb_path"]))
            self.last_saved_thumb = thumbnail(last_rgb) if last_rgb is not None else None
        else:
            self.last_saved_thumb = None
        self._write_session()
        self.message = f"Deleted {record['capture_id']}"
        print(f"[capture] {self.message}")

    def _write_session(self) -> None:
        self.session_payload["active_capture_count"] = len(self.active_records)
        self.session_payload["captures"] = self.active_records
        atomic_write_json(self.output_dir / "captures.json", self.session_payload)

    def _mouse_callback(self, event: int, _x: int, _y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse_capture_requested = True

    def render(self, frame: CapturedFrame) -> np.ndarray:
        preview = frame.color_bgr.copy()
        depth_m = frame.aligned_depth.astype(np.float32) * self.depth_scale_m
        depth_vis = np.clip(depth_m / max(self.args.max_depth_m, 0.1), 0.0, 1.0)
        depth_vis = cv2.applyColorMap((255.0 * (1.0 - depth_vis)).astype(np.uint8), cv2.COLORMAP_TURBO)
        invalid = frame.aligned_depth == 0
        depth_vis[invalid] = 0
        depth_vis = cv2.resize(depth_vis, (preview.shape[1], preview.shape[0]))
        canvas = np.hstack((preview, depth_vis))
        status_color = (60, 220, 60) if frame.quality.accepted else (40, 80, 255)
        lines = [
            f"captures: {len(self.active_records)}   auto: {'ON' if self.auto_enabled else 'OFF'}",
            (
                f"sharpness: {frame.quality.blur_score:.0f} "
                f"(min {self.args.min_blur_score:.0f})   "
                f"valid depth: {frame.quality.valid_depth_ratio:.0%}"
            ),
            self.message,
        ]
        for row, line in enumerate(lines):
            y = 30 + row * 30
            cv2.putText(canvas, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(
                canvas,
                line,
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color if row == 1 else (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas

    def run(self) -> None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, self.args.preview_width, self.args.preview_height)
        cv2.setMouseCallback(WINDOW_NAME, self._mouse_callback)
        try:
            while True:
                live = self._wait_frame()
                cv2.imshow(WINDOW_NAME, self.render(live))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("a"):
                    self.auto_enabled = not self.auto_enabled
                    self.message = f"Auto capture {'enabled' if self.auto_enabled else 'disabled'}"
                elif key == ord("d"):
                    self.delete_last()

                manual = key in (ord(" "), ord("c")) or self.mouse_capture_requested
                self.mouse_capture_requested = False
                due_auto = self.auto_enabled and (
                    time.monotonic() - self.last_trigger_monotonic >= self.args.auto_interval_sec
                )
                if manual or due_auto:
                    trigger = "manual" if manual else "auto"
                    novelty = novelty_score(live.color_bgr, self.last_saved_thumb)
                    self.last_trigger_monotonic = time.monotonic()
                    best = self.collect_best_burst()
                    self.save(best, trigger, novelty)
                    if self.args.max_captures > 0 and len(self.active_records) >= self.args.max_captures:
                        self.message = f"Reached --max-captures={self.args.max_captures}"
                        break
        finally:
            self.finish()

    def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        self.session_payload["finished_at"] = now_iso()
        qualities = [record["quality"] for record in self.active_records]
        self.session_payload["summary"] = {
            "capture_count": len(self.active_records),
            "accepted_quality_count": sum(bool(item["accepted"]) for item in qualities),
            "median_blur_score": (
                float(np.median([item["blur_score"] for item in qualities])) if qualities else None
            ),
            "median_valid_depth_ratio": (
                float(np.median([item["valid_depth_ratio"] for item in qualities])) if qualities else None
            ),
            "colmap_image_dir": str(self.rgb_dir),
            "dream_depth_dir": str(self.depth_dir),
            "recommended_depth_divisor": 1.0 / self.depth_scale_m,
        }
        self._write_session()
        try:
            self.pipeline.stop()
        except RuntimeError:
            pass
        cv2.destroyAllWindows()
        print(f"[done] captures: {len(self.active_records)}")
        print(f"[done] dataset: {self.output_dir}")
        print(f"[done] manifest: {self.output_dir / 'captures.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="~/DREAM_handheld_captures")
    parser.add_argument("--session-name", default="")
    parser.add_argument("--serial", default="", help="Optional RealSense serial number")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--color-width", type=int, default=1920)
    parser.add_argument("--color-height", type=int, default=1080)
    parser.add_argument("--depth-width", type=int, default=848)
    parser.add_argument("--depth-height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--rgb-format", choices=("jpg", "png"), default="jpg")
    parser.add_argument("--jpeg-quality", type=int, default=97)
    parser.add_argument("--png-compression", type=int, default=2)
    parser.add_argument("--save-raw-depth", action="store_true")
    parser.add_argument("--record-bag", action="store_true")
    parser.add_argument(
        "--depth-preset",
        choices=("default", "high_accuracy", "high_density", "medium_density"),
        default="high_density",
    )
    parser.add_argument("--warmup-frames", type=int, default=60)
    parser.add_argument("--burst-count", type=int, default=6)
    parser.add_argument("--burst-interval-ms", type=int, default=20)
    parser.add_argument("--min-blur-score", type=float, default=80.0)
    parser.add_argument("--min-valid-depth-ratio", type=float, default=0.15)
    parser.add_argument("--min-depth-m", type=float, default=0.25)
    parser.add_argument("--max-depth-m", type=float, default=5.0)
    parser.add_argument("--max-clipped-ratio", type=float, default=0.20)
    parser.add_argument("--accept-low-quality", action="store_true")
    parser.add_argument("--start-auto", action="store_true")
    parser.add_argument("--auto-interval-sec", type=float, default=0.8)
    parser.add_argument("--min-novelty-score", type=float, default=3.0)
    parser.add_argument("--max-captures", type=int, default=0, help="0 means unlimited")
    parser.add_argument("--preview-width", type=int, default=1500)
    parser.add_argument("--preview-height", type=int, default=520)
    args = parser.parse_args()
    if args.burst_count <= 0 or args.fps <= 0 or args.auto_interval_sec <= 0:
        parser.error("--burst-count, --fps, and --auto-interval-sec must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be in [1, 100]")
    return args


def main() -> None:
    args = parse_args()
    if args.list_devices:
        raise SystemExit(list_devices())
    if rs is None:
        raise SystemExit(
            "pyrealsense2 is required. Install it with: pip install pyrealsense2\n"
            f"Import error: {REALSENSE_IMPORT_ERROR}"
        )
    session: CaptureSession | None = None
    try:
        session = CaptureSession(args)
        session.start()
        session.run()
    except KeyboardInterrupt:
        if session is not None:
            session.finish()
    except Exception:
        if session is not None:
            try:
                session.pipeline.stop()
            except RuntimeError:
                pass
            cv2.destroyAllWindows()
        raise


if __name__ == "__main__":
    main()
