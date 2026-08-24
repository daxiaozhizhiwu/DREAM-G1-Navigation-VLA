"""Strict, ROS-free recording core for S2 Stage-1 observations.

The live ROS entry point is deliberately kept in ``tools/``.  This module
contains only validation, transform composition, map hashing, and atomic
filesystem output so the safety and replay contract can be unit-tested without
ROS.  It never creates semantic proposals: an empty proposal list means that
the semantic adapter has not run, not that the scene contains no fixtures.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml
from PIL import Image

from dream.s2_camera_tcp_config import S2CameraTcpConfig, frozen_camera_info
from dream.s2_camera_tcp_protocol import (
    CAMERA_AUDIT_SCHEMA_VERSION,
    CAMERA_NAV_CONTEXT_SCHEMA_VERSION,
    CameraProtocolError,
    stamp_delta_seconds,
    validate_nav_context_against_session_state,
    validate_session_id,
)
from dream.s2_relay_protocol import (
    decode_session_state,
    encode_map_packet,
    normalize_origin,
)


RECORDER_SCHEMA_VERSION = "dream/s2-stage1-observation-recorder/v1"
MANIFEST_SCHEMA_VERSION = "dream/s2-stage1-observation-manifest/v1"
EXTRINSIC_SCHEMA_VERSION = "dream/s2-base-camera-extrinsic/v1"


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError("recording metadata is not finite canonical JSON") from error


def _decode_json_object(value: str | bytes | Mapping[str, Any], name: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        raw = _canonical_json_bytes(value)
    elif isinstance(value, str):
        raw = value.encode("utf-8")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
    else:
        raise ValueError(f"{name} must be JSON text or a mapping")
    try:
        decoded = json.loads(
            raw.decode("utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"{name} contains non-finite JSON constant {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, RecursionError) as error:
        raise ValueError(f"{name} is not valid UTF-8 JSON") from error
    if not isinstance(decoded, dict):
        raise ValueError(f"{name} must be a JSON object")
    return decoded


def normalize_stamp(value: Mapping[str, Any], name: str = "stamp") -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if set(value) != {"sec", "nanosec"}:
        raise ValueError(f"{name} must contain only sec and nanosec")
    if (
        isinstance(value["sec"], bool)
        or isinstance(value["nanosec"], bool)
        or not isinstance(value["sec"], numbers.Integral)
        or not isinstance(value["nanosec"], numbers.Integral)
    ):
        raise ValueError(f"{name} fields must be integers")
    sec = int(value["sec"])
    nanosec = int(value["nanosec"])
    if sec < 0 or not 0 <= nanosec < 1_000_000_000:
        raise ValueError(f"{name} is outside the ROS Time range")
    return {"sec": sec, "nanosec": nanosec}


def stamp_ns(value: Mapping[str, Any], name: str = "stamp") -> int:
    stamp = normalize_stamp(value, name)
    return int(stamp["sec"]) * 1_000_000_000 + int(stamp["nanosec"])


def stamp_seconds(value: Mapping[str, Any], name: str = "stamp") -> float:
    stamp = normalize_stamp(value, name)
    return float(stamp["sec"]) + float(stamp["nanosec"]) * 1.0e-9


def normalize_audit_capture_stamp(
    value: Mapping[str, Any],
    name: str = "camera_audit.capture_stamp",
) -> dict[str, int]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if set(value) != {"clock_domain", "sec", "nanosec"}:
        raise ValueError(
            f"{name} must contain clock_domain, sec, and nanosec"
        )
    if str(value["clock_domain"]) != "host_wall_clock":
        raise ValueError(f"{name} must use host_wall_clock")
    return normalize_stamp(
        {"sec": value["sec"], "nanosec": value["nanosec"]},
        name,
    )


def _finite_vector(value: Any, length: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain {length} finite values")
    return result


def _quaternion_rotation_matrix(quaternion_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = _finite_vector(
        quaternion_xyzw,
        4,
        "quaternion_xyzw",
    ).tolist()
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not 0.99 <= norm <= 1.01:
        raise ValueError(
            "extrinsic quaternion must already be normalized within one percent"
        )
    x, y, z, w = (component / norm for component in (x, y, z, w))
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_matrix(
    position_xyz: Sequence[float],
    quaternion_xyzw: Sequence[float],
) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _quaternion_rotation_matrix(quaternion_xyzw)
    transform[:3, 3] = _finite_vector(position_xyz, 3, "position_xyz")
    return transform


@dataclass(frozen=True)
class ValidatedBaseCameraExtrinsic:
    """Physically validated, immutable ``T_base_camera`` calibration."""

    parent_frame: str
    child_frame: str
    translation_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    calibration_id: str
    validated_at_utc: str
    validation_method: str
    source_path: Path

    @property
    def matrix(self) -> np.ndarray:
        return pose_matrix(self.translation_m, self.quaternion_xyzw)

    @property
    def descriptor(self) -> dict[str, Any]:
        return {
            "schema_version": EXTRINSIC_SCHEMA_VERSION,
            "parent_frame": self.parent_frame,
            "child_frame": self.child_frame,
            "translation_m": list(self.translation_m),
            "quaternion_xyzw": list(self.quaternion_xyzw),
            "physically_validated": True,
            "calibration_id": self.calibration_id,
            "validated_at_utc": self.validated_at_utc,
            "validation_method": self.validation_method,
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical_json_bytes(self.descriptor)).hexdigest()


def load_validated_base_camera_extrinsic(
    path: str | Path,
) -> ValidatedBaseCameraExtrinsic:
    source = Path(path).expanduser().resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("base-camera extrinsic file must contain a mapping")
    expected = {
        "schema_version",
        "parent_frame",
        "child_frame",
        "translation_m",
        "quaternion_xyzw",
        "physically_validated",
        "calibration_id",
        "validated_at_utc",
        "validation_method",
    }
    if set(payload) != expected:
        raise ValueError(
            "base-camera extrinsic fields differ from the frozen schema: "
            f"missing={sorted(expected - set(payload))}, "
            f"extra={sorted(set(payload) - expected)}"
        )
    if payload["schema_version"] != EXTRINSIC_SCHEMA_VERSION:
        raise ValueError("unsupported base-camera extrinsic schema")
    if payload["physically_validated"] is not True:
        raise ValueError(
            "base-camera extrinsic is not physically validated; refusing to "
            "materialize T_map_camera"
        )
    parent = str(payload["parent_frame"] or "").strip()
    child = str(payload["child_frame"] or "").strip()
    if parent != "base_link" or child != "camera_front_optical":
        raise ValueError(
            "base-camera extrinsic must be base_link -> camera_front_optical"
        )
    calibration_id = str(payload["calibration_id"] or "").strip()
    validated_at = str(payload["validated_at_utc"] or "").strip()
    method = str(payload["validation_method"] or "").strip()
    if not calibration_id or not validated_at or not method:
        raise ValueError("extrinsic provenance fields must be non-empty")
    translation = _finite_vector(
        payload["translation_m"],
        3,
        "translation_m",
    )
    quaternion = _finite_vector(
        payload["quaternion_xyzw"],
        4,
        "quaternion_xyzw",
    )
    _quaternion_rotation_matrix(quaternion)
    return ValidatedBaseCameraExtrinsic(
        parent_frame=parent,
        child_frame=child,
        translation_m=tuple(float(value) for value in translation),
        quaternion_xyzw=tuple(float(value) for value in quaternion),
        calibration_id=calibration_id,
        validated_at_utc=validated_at,
        validation_method=method,
        source_path=source,
    )


@dataclass(frozen=True)
class OccupancyGridSnapshot:
    """ROS-independent copy of one materialized OccupancyGrid."""

    frame_id: str
    source_stamp: dict[str, int]
    map_load_time: dict[str, int]
    width: int
    height: int
    resolution: float
    origin: dict[str, Any]
    occupancy: np.ndarray

    def __post_init__(self) -> None:
        frame = str(self.frame_id or "").strip()
        if frame != "map":
            raise ValueError("recorded OccupancyGrid must use frame_id=map")
        width = int(self.width)
        height = int(self.height)
        if width < 1 or height < 1:
            raise ValueError("OccupancyGrid dimensions must be positive")
        resolution = float(self.resolution)
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("OccupancyGrid resolution must be positive")
        occupancy = np.asarray(self.occupancy)
        if occupancy.size != width * height:
            raise ValueError("OccupancyGrid cell count differs from width*height")
        occupancy_i16 = occupancy.astype(np.int16, copy=False).reshape(height, width)
        if np.any(occupancy_i16 < -1) or np.any(occupancy_i16 > 100):
            raise ValueError("OccupancyGrid values must be in [-1,100]")
        object.__setattr__(self, "frame_id", frame)
        object.__setattr__(self, "source_stamp", normalize_stamp(self.source_stamp))
        object.__setattr__(
            self,
            "map_load_time",
            normalize_stamp(self.map_load_time, "map_load_time"),
        )
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "origin", normalize_origin(self.origin))
        object.__setattr__(
            self,
            "occupancy",
            np.ascontiguousarray(occupancy_i16.astype(np.int8)),
        )

    @cached_property
    def content_sha256(self) -> str:
        packet = encode_map_packet(
            session_id="content_hash_only",
            revision=1,
            sequence=0,
            source_topic="/s2_relay/map",
            source_stamp=self.source_stamp,
            frame_id=self.frame_id,
            width=self.width,
            height=self.height,
            resolution=self.resolution,
            origin=self.origin,
            occupancy=self.occupancy.reshape(-1).astype(int).tolist(),
            map_load_time=self.map_load_time,
            sent_wall_time=0.0,
            compression_level=0,
        )
        return str(packet.header["content_sha256"])

    def metadata(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "source_stamp": dict(self.source_stamp),
            "map_load_time": dict(self.map_load_time),
            "width": self.width,
            "height": self.height,
            "resolution": self.resolution,
            "origin": self.origin,
            "occupancy_encoding": "ros_int8",
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True)
class SynchronizedS2Capture:
    """One exact-stamp camera/pose bundle plus its current map binding."""

    capture_stamp: dict[str, int]
    rgb: np.ndarray
    rgb_encoding: str
    depth_m: np.ndarray
    depth_encoding: str
    camera_info: dict[str, Any]
    camera_audit: str | bytes | Mapping[str, Any]
    capture_odom: dict[str, Any]
    relay_session_state: str | bytes | Mapping[str, Any]
    map_snapshot: OccupancyGridSnapshot


@dataclass
class RecordedStage1Observation:
    """Lightweight replay payload without importing semantic/torch modules."""

    frame: int
    capture_stamp: float
    map_session_id: str
    map_revision: int
    map_available: bool
    rgb: np.ndarray
    sparse_depth_m: np.ndarray
    intrinsics: np.ndarray
    camera_pose: np.ndarray
    proposals: list[dict[str, Any]]
    source: dict[str, Any]
    map_metadata: dict[str, Any]

    def validate(self) -> None:
        if int(self.frame) < 0:
            raise ValueError("recorded observation frame must be non-negative")
        if not math.isfinite(float(self.capture_stamp)):
            raise ValueError("recorded capture stamp must be finite")
        if not re.fullmatch(
            r"[A-Za-z0-9_.:-]{1,128}",
            str(self.map_session_id),
        ):
            raise ValueError("recorded map session ID is unsafe")
        if int(self.map_revision) < 1 or not self.map_available:
            raise ValueError("recorded observation requires a materialized map")
        rgb = np.asarray(self.rgb)
        depth = np.asarray(self.sparse_depth_m)
        intrinsics = np.asarray(self.intrinsics)
        pose = np.asarray(self.camera_pose)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("recorded RGB must be HxWx3 uint8")
        if (
            depth.dtype != np.float32
            or depth.shape != rgb.shape[:2]
            or np.isinf(depth).any()
        ):
            raise ValueError("recorded sparse depth must be matching float32")
        finite = np.isfinite(depth)
        if np.any(depth[finite] <= 0.0):
            raise ValueError("recorded finite sparse depth must be positive")
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
            raise ValueError("recorded intrinsics must be finite 3x3")
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(
                pose[3],
                [0.0, 0.0, 0.0, 1.0],
                rtol=0.0,
                atol=1.0e-6,
            )
        ):
            raise ValueError("recorded T_map_camera is invalid")
        if self.proposals:
            raise ValueError(
                "sensor recorder must not create semantic proposals"
            )
        if self.source.get("semantic_adapter_status") != "not_run":
            raise ValueError("sensor recorder must mark semantic adapter not_run")
        if self.source.get("semantic_proposals_generated") is not False:
            raise ValueError("sensor recorder must not claim semantic proposals")
        if self.source.get("ground_truth_used") is not False:
            raise ValueError("sensor recorder forbids ground-truth inputs")
        relay_state = self.map_metadata.get("relay_session_state")
        if not isinstance(relay_state, Mapping):
            raise ValueError("recorded observation lacks relay session state")
        if (
            str(relay_state.get("session_id")) != self.map_session_id
            or int(relay_state.get("map_revision", -1)) != self.map_revision
            or str(relay_state.get("map_content_sha256", "")).lower()
            != str(self.map_metadata.get("map_content_sha256", "")).lower()
        ):
            raise ValueError("recorded observation map binding is inconsistent")


@dataclass(frozen=True)
class ValidatedS2Capture:
    observation: RecordedStage1Observation
    relay_session_state: dict[str, Any]
    camera_audit: dict[str, Any]
    nav_context: dict[str, Any]
    camera_transport_session_id: str
    camera_sequence: int
    capture_stamp: dict[str, int]
    map_from_base: np.ndarray
    pose_covariance: tuple[float, ...]


def _session_state_object(
    value: str | bytes | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(value, Mapping):
        value = _canonical_json_bytes(value)
    return decode_session_state(value)


def _validate_camera_info(
    actual: Mapping[str, Any],
    config: S2CameraTcpConfig,
) -> np.ndarray:
    expected = frozen_camera_info(config)
    if set(actual) != set(expected):
        raise ValueError("CameraInfo fields differ from the frozen recorder schema")
    if (
        int(actual["width"]) != int(expected["width"])
        or int(actual["height"]) != int(expected["height"])
        or str(actual["distortion_model"]) != str(expected["distortion_model"])
    ):
        raise ValueError("CameraInfo identity differs from frozen calibration")
    for field in ("d", "k", "r", "p"):
        left = np.asarray(actual[field], dtype=np.float64)
        right = np.asarray(expected[field], dtype=np.float64)
        if left.shape != right.shape or not np.allclose(
            left,
            right,
            rtol=0.0,
            atol=1.0e-10,
        ):
            raise ValueError(f"CameraInfo {field} differs from frozen calibration")
    return np.asarray(actual["k"], dtype=np.float32).reshape(3, 3)


def _pose_components(pose: Mapping[str, Any], name: str) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(pose, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if set(pose) != {"position", "orientation"}:
        raise ValueError(f"{name} fields differ from position/orientation")
    position = pose["position"]
    orientation = pose["orientation"]
    if not isinstance(position, Mapping) or set(position) != {"x", "y", "z"}:
        raise ValueError(f"{name}.position is invalid")
    if not isinstance(orientation, Mapping) or set(orientation) != {
        "x",
        "y",
        "z",
        "w",
    }:
        raise ValueError(f"{name}.orientation is invalid")
    xyz = _finite_vector(
        [position[axis] for axis in ("x", "y", "z")],
        3,
        f"{name}.position",
    )
    quaternion = _finite_vector(
        [orientation[axis] for axis in ("x", "y", "z", "w")],
        4,
        f"{name}.orientation",
    )
    return xyz, quaternion


def validate_synchronized_capture(
    capture: SynchronizedS2Capture,
    *,
    camera_config: S2CameraTcpConfig,
    extrinsic: ValidatedBaseCameraExtrinsic,
) -> ValidatedS2Capture:
    """Validate every camera/nav/map binding before an observation is writable."""

    capture_stamp = normalize_stamp(capture.capture_stamp, "capture_stamp")
    if str(capture.rgb_encoding).lower() != "rgb8":
        raise ValueError("live relay RGB must be rgb8")
    if str(capture.depth_encoding).lower() != "32fc1":
        raise ValueError("live relay sparse depth must be 32FC1")
    rgb = np.asarray(capture.rgb)
    depth = np.asarray(capture.depth_m)
    expected_shape = (camera_config.height, camera_config.width)
    if rgb.dtype != np.uint8 or rgb.shape != (*expected_shape, 3):
        raise ValueError("RGB shape/dtype differs from frozen camera contract")
    if not np.issubdtype(depth.dtype, np.floating) or depth.shape != expected_shape:
        raise ValueError("depth shape/dtype differs from frozen camera contract")
    if np.isinf(depth).any():
        raise ValueError("depth contains infinity")
    finite_depth = np.isfinite(depth)
    if np.any(depth[finite_depth] <= 0.0):
        raise ValueError("observed sparse depth must be positive")
    if np.any(depth[finite_depth] < camera_config.min_depth_m - 0.00051):
        raise ValueError("sparse depth is below the frozen minimum")
    if np.any(depth[finite_depth] > camera_config.max_depth_m + 0.00051):
        raise ValueError("sparse depth is above the frozen maximum")
    intrinsics = _validate_camera_info(capture.camera_info, camera_config)

    session_state = _session_state_object(capture.relay_session_state)
    if (
        session_state["global_frame"] != camera_config.nav_global_frame
        or session_state["base_frame"] != camera_config.nav_base_frame
    ):
        raise ValueError("relay session state frame contract differs from camera config")
    if int(session_state["map_revision"]) < 1:
        raise ValueError("relay session state has no materialized map")
    actual_map_sha = capture.map_snapshot.content_sha256
    if actual_map_sha != str(session_state["map_content_sha256"]).lower():
        raise ValueError(
            "actual OccupancyGrid content checksum differs from relay session state"
        )

    audit = _decode_json_object(capture.camera_audit, "camera_audit")
    required_audit = {
        "schema_version",
        "sequence",
        "pairing",
        "capture_stamp",
        "standardized_frame_id",
        "calibration_sha256",
        "depth",
        "nav_context",
        "transport_receiver",
    }
    missing_audit = sorted(required_audit - set(audit))
    if missing_audit:
        raise ValueError(f"camera audit lacks required fields: {missing_audit}")
    if audit["schema_version"] != CAMERA_AUDIT_SCHEMA_VERSION:
        raise ValueError("camera audit schema is unsupported")
    if normalize_audit_capture_stamp(audit["capture_stamp"]) != capture_stamp:
        raise ValueError("camera audit capture stamp differs from synchronized messages")
    if str(audit["standardized_frame_id"]) != camera_config.frame_id:
        raise ValueError("camera audit frame differs from camera contract")
    if str(audit["calibration_sha256"]).lower() != camera_config.calibration_sha256:
        raise ValueError("camera audit calibration checksum differs")
    if isinstance(audit["sequence"], bool) or not isinstance(
        audit["sequence"],
        numbers.Integral,
    ):
        raise ValueError("camera audit sequence must be an integer")
    sequence = int(audit["sequence"])
    if sequence < 0:
        raise ValueError("camera audit sequence must be non-negative")
    transport = audit["transport_receiver"]
    if not isinstance(transport, Mapping):
        raise ValueError("camera audit transport_receiver must be a mapping")
    transport_session = validate_session_id(transport.get("session_id"))
    transport_sequence = transport.get("sequence")
    if isinstance(transport_sequence, bool) or not isinstance(
        transport_sequence,
        numbers.Integral,
    ):
        raise ValueError("receiver transport sequence must be an integer")
    if int(transport_sequence) != sequence:
        raise ValueError("receiver transport sequence differs from camera audit")
    if str(transport.get("published_rgb_encoding", "")).lower() != "rgb8":
        raise ValueError("receiver audit does not report rgb8")
    if str(transport.get("published_depth_encoding", "")).lower() != "32fc1":
        raise ValueError("receiver audit does not report 32FC1")
    if str(transport.get("published_invalid_depth", "")).lower() != "nan":
        raise ValueError("receiver audit does not report NaN missing depth")

    pairing = audit["pairing"]
    if not isinstance(pairing, Mapping):
        raise ValueError("camera audit pairing must be a mapping")
    required_pair = {
        "rgb_source_stamp",
        "cloud_source_stamp",
        "source_delta_sec",
    }
    if not required_pair.issubset(pairing):
        raise ValueError("camera audit pairing fields are incomplete")
    pair_delta = stamp_delta_seconds(
        pairing["rgb_source_stamp"],
        pairing["cloud_source_stamp"],
    )
    if abs(pair_delta - float(pairing["source_delta_sec"])) > 1.0e-8:
        raise ValueError("camera source-pair delta is inconsistent")
    if pair_delta > camera_config.max_pair_delta_ns / 1.0e9:
        raise ValueError("camera source-pair delta exceeds the frozen gate")

    nav_context = validate_nav_context_against_session_state(
        audit["nav_context"],
        session_state,
        max_pose_capture_delta_sec=camera_config.max_pose_capture_delta_sec,
    )
    if nav_context["schema_version"] != CAMERA_NAV_CONTEXT_SCHEMA_VERSION:
        raise CameraProtocolError("camera nav context schema is unsupported")
    if normalize_stamp(
        nav_context["capture_reference_stamp"],
        "nav_context.capture_reference_stamp",
    ) != capture_stamp:
        raise ValueError(
            "camera nav-context reference differs from receiver capture stamp"
        )
    rgb_received_host_ns = pairing.get("rgb_received_host_ns")
    if isinstance(rgb_received_host_ns, bool) or not isinstance(
        rgb_received_host_ns,
        numbers.Integral,
    ):
        raise ValueError("camera audit rgb_received_host_ns must be an integer")
    rgb_received_host_ns = int(rgb_received_host_ns)
    if rgb_received_host_ns < 0:
        raise ValueError("camera audit rgb_received_host_ns must be non-negative")
    expected_capture_reference = {
        "sec": rgb_received_host_ns // 1_000_000_000,
        "nanosec": rgb_received_host_ns % 1_000_000_000,
    }
    if normalize_stamp(
        nav_context["capture_reference_stamp"],
        "nav_context.capture_reference_stamp",
    ) != expected_capture_reference:
        raise ValueError(
            "camera nav-context reference is not the RGB host-receive stamp"
        )
    actual_pose_source_delta = stamp_delta_seconds(
        nav_context["pose_source_stamp"],
        nav_context["capture_reference_stamp"],
    )
    if (
        abs(actual_pose_source_delta - nav_context["pose_capture_delta_sec"])
        > 1.0e-8
    ):
        raise ValueError("camera nav-context pose/source delta is inconsistent")

    depth_audit = audit["depth"]
    if not isinstance(depth_audit, Mapping):
        raise ValueError("camera audit depth must be a mapping")
    if int(depth_audit.get("observed_pixels", -1)) != int(
        np.count_nonzero(finite_depth)
    ):
        raise ValueError("recorded sparse-depth count differs from camera audit")
    if (
        str(depth_audit.get("encoding", "")).lower() != "32fc1"
        or str(depth_audit.get("unit", "")).lower() != "meter"
        or str(depth_audit.get("invalid_value", "")).lower() != "nan"
        or depth_audit.get("completion_applied") is not False
    ):
        raise ValueError("camera audit does not describe raw sparse metric depth")

    odom = capture.capture_odom
    required_odom = {
        "stamp",
        "frame_id",
        "child_frame_id",
        "pose",
        "pose_covariance",
    }
    if not isinstance(odom, Mapping) or set(odom) != required_odom:
        raise ValueError("capture_odom fields differ from the frozen adapter schema")
    if normalize_stamp(odom["stamp"], "capture_odom.stamp") != capture_stamp:
        raise ValueError("capture_odom is not exact-stamp synchronized")
    if (
        str(odom["frame_id"]) != camera_config.nav_global_frame
        or str(odom["child_frame_id"]) != camera_config.nav_base_frame
    ):
        raise ValueError("capture_odom frame contract differs")
    odom_xyz, odom_quaternion = _pose_components(
        odom["pose"],
        "capture_odom.pose",
    )
    nav_xyz, nav_quaternion = _pose_components(
        nav_context["pose"],
        "nav_context.pose",
    )
    if not np.allclose(odom_xyz, nav_xyz, rtol=0.0, atol=1.0e-9):
        raise ValueError("capture_odom translation differs from signed camera nav context")
    if not (
        np.allclose(odom_quaternion, nav_quaternion, rtol=0.0, atol=1.0e-9)
        or np.allclose(odom_quaternion, -nav_quaternion, rtol=0.0, atol=1.0e-9)
    ):
        raise ValueError("capture_odom rotation differs from signed camera nav context")
    covariance = _finite_vector(
        odom["pose_covariance"],
        36,
        "capture_odom.pose_covariance",
    )
    map_from_base = pose_matrix(odom_xyz, odom_quaternion)

    source = {
        "mode": "s2_stage1_live_read_only_recorder",
        "ground_truth_used": False,
        "semantic_proposals_generated": False,
        "semantic_adapter_status": "not_run",
        "proposal_count": 0,
        "camera_transport_session_id": transport_session,
        "camera_sequence": sequence,
        "capture_sync_policy": "exact_receiver_capture_stamp",
        "pose_source": nav_context["pose_source"],
        "pose_source_stamp": nav_context["pose_source_stamp"],
        "pose_capture_delta_sec": nav_context["pose_capture_delta_sec"],
        "extrinsic_calibration_id": extrinsic.calibration_id,
        "extrinsic_sha256": extrinsic.sha256,
        "evaluation_eligible": True,
    }
    camera_pose = np.asarray(
        map_from_base @ extrinsic.matrix,
        dtype=np.float32,
    )
    map_metadata = {
        "relay_session_state": session_state,
        "map_content_sha256": actual_map_sha,
        "camera_nav_context": nav_context,
        "base_camera_extrinsic": extrinsic.descriptor,
        "base_camera_extrinsic_sha256": extrinsic.sha256,
    }
    observation = RecordedStage1Observation(
        frame=0,
        capture_stamp=stamp_seconds(capture_stamp),
        map_session_id=str(session_state["session_id"]),
        map_revision=int(session_state["map_revision"]),
        map_available=True,
        rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
        sparse_depth_m=np.ascontiguousarray(depth, dtype=np.float32),
        intrinsics=np.ascontiguousarray(intrinsics, dtype=np.float32),
        camera_pose=camera_pose,
        proposals=[],
        source=source,
        map_metadata=map_metadata,
    )
    observation.validate()
    return ValidatedS2Capture(
        observation=observation,
        relay_session_state=session_state,
        camera_audit=audit,
        nav_context=nav_context,
        camera_transport_session_id=transport_session,
        camera_sequence=sequence,
        capture_stamp=capture_stamp,
        map_from_base=map_from_base,
        pose_covariance=tuple(float(value) for value in covariance),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_save_rgb(path: Path, rgb: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(
        temporary,
        format="PNG",
        optimize=False,
        compress_level=3,
    )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_save_map(path: Path, snapshot: OccupancyGridSnapshot) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            occupancy=snapshot.occupancy,
            metadata_json=np.asarray(
                json.dumps(
                    snapshot.metadata(),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            ),
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class ObservationManifestWriter:
    """Atomic single-session writer for replay-compatible Stage-1 records."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        camera_config: S2CameraTcpConfig,
        extrinsic: ValidatedBaseCameraExtrinsic,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.camera_config = camera_config
        self.extrinsic = extrinsic
        self.captures_dir = self.output_dir / "captures"
        self.maps_dir = self.output_dir / "maps"
        self.manifest_path = self.output_dir / "observations.jsonl"
        self.run_contract_path = self.output_dir / "recording_contract.json"
        self._nav_session: str | None = None
        self._camera_session: str | None = None
        self._last_camera_sequence: int | None = None
        self._last_capture_ns: int | None = None
        self._next_frame = 0
        self._map_paths: dict[tuple[str, int, str], Path] = {}

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.maps_dir.mkdir(parents=True, exist_ok=True)
        if self.manifest_path.exists() or self.run_contract_path.exists():
            raise FileExistsError(
                "recording output already contains a run; choose a fresh directory"
            )
        contract = {
            "schema_version": RECORDER_SCHEMA_VERSION,
            "filesystem_only_output": True,
            "ros_publishers": [],
            "control_clients": [],
            "motion_authorized": False,
            "semantic_adapter_status": "not_run",
            "ground_truth_used": False,
            "camera_config": str(camera_config.source_path),
            "camera_calibration_sha256": camera_config.calibration_sha256,
            "base_camera_extrinsic": extrinsic.descriptor,
            "base_camera_extrinsic_sha256": extrinsic.sha256,
            "synchronization": {
                "camera_and_capture_odom": "exact receiver capture stamp",
                "camera_source_pair_max_delta_sec": (
                    camera_config.max_pair_delta_ns / 1.0e9
                ),
                "pose_source_max_delta_sec": (
                    camera_config.max_pose_capture_delta_sec
                ),
                "map_binding": "session+revision+content_sha256",
            },
        }
        temporary = self.run_contract_path.with_name(
            f".{self.run_contract_path.name}.{os.getpid()}.tmp"
        )
        temporary.write_bytes(_canonical_json_bytes(contract) + b"\n")
        os.replace(temporary, self.run_contract_path)

    def _check_continuity(self, validated: ValidatedS2Capture) -> None:
        nav_session = str(validated.relay_session_state["session_id"])
        if self._nav_session is None:
            self._nav_session = nav_session
        elif nav_session != self._nav_session:
            raise ValueError(
                "nav session changed; start a fresh recording directory"
            )
        camera_session = validated.camera_transport_session_id
        if self._camera_session is None:
            self._camera_session = camera_session
        elif camera_session != self._camera_session:
            raise ValueError(
                "camera transport session changed; start a fresh recording directory"
            )
        if (
            self._last_camera_sequence is not None
            and validated.camera_sequence <= self._last_camera_sequence
        ):
            raise ValueError("camera sequence is duplicate or reordered")
        current_capture_ns = stamp_ns(validated.capture_stamp)
        if (
            self._last_capture_ns is not None
            and current_capture_ns <= self._last_capture_ns
        ):
            raise ValueError("camera capture stamp is duplicate or reordered")

    def _ensure_map_snapshot(
        self,
        *,
        snapshot: OccupancyGridSnapshot,
        session_state: Mapping[str, Any],
    ) -> tuple[Path, str]:
        checksum = snapshot.content_sha256
        key = (
            str(session_state["session_id"]),
            int(session_state["map_revision"]),
            checksum,
        )
        existing = self._map_paths.get(key)
        if existing is not None:
            return existing, _sha256_file(existing)
        safe_session = re.sub(r"[^A-Za-z0-9_.-]+", "_", key[0])
        path = self.maps_dir / (
            f"{safe_session}_r{key[1]:06d}_{checksum[:16]}.npz"
        )
        if path.exists():
            raise FileExistsError(f"unexpected pre-existing map snapshot: {path}")
        _atomic_save_map(path, snapshot)
        self._map_paths[key] = path
        return path, _sha256_file(path)

    def record(self, capture: SynchronizedS2Capture) -> dict[str, Any]:
        validated = validate_synchronized_capture(
            capture,
            camera_config=self.camera_config,
            extrinsic=self.extrinsic,
        )
        self._check_continuity(validated)
        frame = self._next_frame
        validated.observation.frame = frame
        validated.observation.validate()

        prefix = f"{frame:06d}"
        rgb_path = self.captures_dir / f"{prefix}_rgb.png"
        depth_path = self.captures_dir / f"{prefix}_depth.npy"
        intrinsics_path = self.captures_dir / f"{prefix}_K.npy"
        camera_pose_path = self.captures_dir / f"{prefix}_T_map_camera.npy"
        audit_path = self.captures_dir / f"{prefix}_camera_audit.json"
        for path in (
            rgb_path,
            depth_path,
            intrinsics_path,
            camera_pose_path,
            audit_path,
        ):
            if path.exists():
                raise FileExistsError(f"unexpected pre-existing capture asset: {path}")

        _atomic_save_rgb(rgb_path, validated.observation.rgb)
        _atomic_save_npy(depth_path, validated.observation.sparse_depth_m)
        _atomic_save_npy(intrinsics_path, validated.observation.intrinsics)
        _atomic_save_npy(camera_pose_path, validated.observation.camera_pose)
        audit_temporary = audit_path.with_name(
            f".{audit_path.name}.{os.getpid()}.tmp"
        )
        audit_temporary.write_bytes(
            _canonical_json_bytes(validated.camera_audit) + b"\n"
        )
        os.replace(audit_temporary, audit_path)

        map_path, map_file_sha = self._ensure_map_snapshot(
            snapshot=capture.map_snapshot,
            session_state=validated.relay_session_state,
        )
        relative = lambda path: path.relative_to(self.output_dir).as_posix()
        assets = {
            "rgb": {
                "path": relative(rgb_path),
                "sha256": _sha256_file(rgb_path),
            },
            "sparse_depth": {
                "path": relative(depth_path),
                "sha256": _sha256_file(depth_path),
            },
            "intrinsics": {
                "path": relative(intrinsics_path),
                "sha256": _sha256_file(intrinsics_path),
            },
            "camera_pose": {
                "path": relative(camera_pose_path),
                "sha256": _sha256_file(camera_pose_path),
            },
            "camera_audit": {
                "path": relative(audit_path),
                "sha256": _sha256_file(audit_path),
            },
            "occupancy_grid": {
                "path": relative(map_path),
                "sha256": map_file_sha,
                "content_sha256": capture.map_snapshot.content_sha256,
            },
        }
        observation = validated.observation
        map_metadata = dict(observation.map_metadata)
        map_metadata.update(
            {
                "occupancy_grid_snapshot_path": relative(map_path),
                "occupancy_grid_snapshot_sha256": map_file_sha,
                "occupancy_grid": capture.map_snapshot.metadata(),
                "capture_odom": {
                    "stamp": validated.capture_stamp,
                    "frame_id": self.camera_config.nav_global_frame,
                    "child_frame_id": self.camera_config.nav_base_frame,
                    "pose_covariance": list(validated.pose_covariance),
                    "T_map_base": validated.map_from_base.astype(float).tolist(),
                },
                "camera_audit_path": relative(audit_path),
            }
        )
        record: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "frame": frame,
            "capture_stamp": float(observation.capture_stamp),
            "capture_stamp_ros": validated.capture_stamp,
            "map_session_id": observation.map_session_id,
            "map_revision": int(observation.map_revision),
            "map_available": True,
            "rgb_path": relative(rgb_path),
            "sparse_depth_path": relative(depth_path),
            "intrinsics_path": relative(intrinsics_path),
            "camera_pose_path": relative(camera_pose_path),
            "proposals": [],
            "source": dict(observation.source),
            "map_metadata": map_metadata,
            "integrity": {
                "assets": assets,
                "validated_before_commit": True,
            },
        }
        record["integrity"]["record_sha256"] = hashlib.sha256(
            _canonical_json_bytes(record)
        ).hexdigest()
        encoded = _canonical_json_bytes(record) + b"\n"
        descriptor = os.open(
            self.manifest_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            os.write(descriptor, encoded)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

        self._last_camera_sequence = validated.camera_sequence
        self._last_capture_ns = stamp_ns(validated.capture_stamp)
        self._next_frame += 1
        return record


__all__ = [
    "EXTRINSIC_SCHEMA_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "RECORDER_SCHEMA_VERSION",
    "ObservationManifestWriter",
    "OccupancyGridSnapshot",
    "RecordedStage1Observation",
    "SynchronizedS2Capture",
    "ValidatedBaseCameraExtrinsic",
    "ValidatedS2Capture",
    "load_validated_base_camera_extrinsic",
    "normalize_audit_capture_stamp",
    "normalize_stamp",
    "pose_matrix",
    "stamp_ns",
    "stamp_seconds",
    "validate_synchronized_capture",
]
