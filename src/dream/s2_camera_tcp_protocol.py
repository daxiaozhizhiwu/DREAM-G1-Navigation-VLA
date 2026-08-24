"""Strict, ROS-free protocol and codecs for the S2 camera TCP relay.

Wire layout::

    uint32_be header_length
    UTF-8 canonical JSON header
    JPEG RGB payload
    PNG uint16-millimetre sparse-depth payload

The protocol is deliberately one-way and carries no control request.  It is
separate from the S2 navigation-state relay so a camera transport fault cannot
alter mapping, localization, or motion authority.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


CAMERA_MAGIC = "S2_CAMERA_RGBD_V1"
CAMERA_SCHEMA_VERSION = "dream_s2_camera_tcp/v1"
CAMERA_AUDIT_SCHEMA_VERSION = "dream_s2_camera_pair/v1"
CAMERA_NAV_CONTEXT_SCHEMA_VERSION = "dream_s2_camera_nav_context/v1"
DEFAULT_MAX_HEADER_BYTES = 128 * 1024
DEFAULT_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024
_SESSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SOF_MARKERS = {
    0xC0,
    0xC1,
    0xC2,
    0xC3,
    0xC5,
    0xC6,
    0xC7,
    0xC9,
    0xCA,
    0xCB,
    0xCD,
    0xCE,
    0xCF,
}


class CameraProtocolError(ValueError):
    """Raised when a camera packet violates the frozen transport contract."""


@dataclass(frozen=True)
class EncodedCameraPacket:
    header: dict[str, Any]
    frame: bytes

    @property
    def sequence(self) -> int:
        return int(self.header["sequence"])


@dataclass(frozen=True)
class DecodedCameraPacket:
    header: dict[str, Any]
    rgb_jpeg: bytes
    depth_png: bytes

    @property
    def session_id(self) -> str:
        return str(self.header["session_id"])

    @property
    def sequence(self) -> int:
        return int(self.header["sequence"])


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            dict(payload),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise CameraProtocolError(
            "camera header contains a non-JSON or non-finite value"
        ) from error


def _reject_json_constant(value: str) -> None:
    raise CameraProtocolError(f"non-finite JSON constant is forbidden: {value}")


def _decode_json(data: bytes) -> dict[str, Any]:
    try:
        value = json.loads(
            data.decode("utf-8"),
            parse_constant=_reject_json_constant,
        )
    except CameraProtocolError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        RecursionError,
    ) as error:
        raise CameraProtocolError("camera header is not valid UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise CameraProtocolError("camera header must be a JSON object")
    return value


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CameraProtocolError(f"{name} must be a JSON object")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise CameraProtocolError(f"{name} must be a JSON array")
    return value


def _require_keys(value: Mapping[str, Any], name: str, keys: Sequence[str]) -> None:
    missing = [key for key in keys if key not in value]
    if missing:
        raise CameraProtocolError(f"{name} is missing fields: {missing}")


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CameraProtocolError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise CameraProtocolError(f"{name} must be non-negative")
    return result


def _positive_int(value: Any, name: str) -> int:
    result = _nonnegative_int(value, name)
    if result < 1:
        raise CameraProtocolError(f"{name} must be positive")
    return result


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise CameraProtocolError(f"{name} must be numeric") from error
    if not math.isfinite(result):
        raise CameraProtocolError(f"{name} must be finite")
    return result


def _finite_vector(
    value: Any,
    *,
    name: str,
    length: int | None = None,
    max_length: int | None = None,
) -> list[float]:
    values = list(_sequence(value, name))
    if length is not None and len(values) != int(length):
        raise CameraProtocolError(f"{name} must contain {length} values")
    if max_length is not None and len(values) > int(max_length):
        raise CameraProtocolError(f"{name} contains too many values")
    return [_finite_float(item, f"{name}[{index}]") for index, item in enumerate(values)]


def validate_session_id(value: Any) -> str:
    session_id = str(value or "").strip()
    if not _SESSION_PATTERN.fullmatch(session_id):
        raise CameraProtocolError(
            "session_id must contain 1-128 safe characters and start alphanumeric"
        )
    return session_id


def validate_frame_id(value: Any) -> str:
    frame_id = str(value or "").strip()
    if not frame_id or len(frame_id) > 256 or any(char.isspace() for char in frame_id):
        raise CameraProtocolError(
            "frame_id must be a non-empty ROS frame without whitespace"
        )
    return frame_id


def normalize_stamp(value: Any, name: str = "stamp") -> dict[str, int]:
    stamp = _mapping(value, name)
    _require_keys(stamp, name, ("sec", "nanosec"))
    sec = _nonnegative_int(stamp["sec"], f"{name}.sec")
    nanosec = _nonnegative_int(stamp["nanosec"], f"{name}.nanosec")
    if nanosec >= 1_000_000_000:
        raise CameraProtocolError(f"{name}.nanosec must be below 1e9")
    return {"sec": sec, "nanosec": nanosec}


def normalize_nav_context(value: Any) -> dict[str, Any]:
    """Validate the optional capture-time Nav binding carried by a camera frame.

    The extension is optional at the wire-codec level so archived V1 camera
    packets remain readable.  Real Stage-1 receivers separately require it
    before publishing synchronized camera data.
    """

    context = _mapping(value, "nav_context")
    _require_keys(
        context,
        "nav_context",
        (
            "schema_version",
            "nav_session_id",
            "map_revision",
            "map_content_sha256",
            "global_frame",
            "base_frame",
            "pose_source",
            "capture_reference_stamp",
            "pose_source_stamp",
            "pose_capture_delta_sec",
            "pose",
        ),
    )
    if set(context) != {
        "schema_version",
        "nav_session_id",
        "map_revision",
        "map_content_sha256",
        "global_frame",
        "base_frame",
        "pose_source",
        "capture_reference_stamp",
        "pose_source_stamp",
        "pose_capture_delta_sec",
        "pose",
    }:
        raise CameraProtocolError("nav_context fields differ from the frozen schema")
    if context["schema_version"] != CAMERA_NAV_CONTEXT_SCHEMA_VERSION:
        raise CameraProtocolError("unsupported camera nav_context schema")
    revision = _positive_int(context["map_revision"], "nav_context.map_revision")
    checksum = str(context["map_content_sha256"] or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise CameraProtocolError(
            "nav_context.map_content_sha256 must be a SHA-256 digest"
        )
    pose_source = str(context["pose_source"] or "").strip()
    if pose_source != "tf_map_to_base_link":
        raise CameraProtocolError("nav_context.pose_source must be tf_map_to_base_link")
    pose = _mapping(context["pose"], "nav_context.pose")
    _require_keys(pose, "nav_context.pose", ("position", "orientation"))
    if set(pose) != {"position", "orientation"}:
        raise CameraProtocolError("nav_context.pose contains unsupported fields")
    position = _mapping(pose["position"], "nav_context.pose.position")
    orientation = _mapping(
        pose["orientation"],
        "nav_context.pose.orientation",
    )
    _require_keys(position, "nav_context.pose.position", ("x", "y", "z"))
    _require_keys(
        orientation,
        "nav_context.pose.orientation",
        ("x", "y", "z", "w"),
    )
    if set(position) != {"x", "y", "z"} or set(orientation) != {
        "x",
        "y",
        "z",
        "w",
    }:
        raise CameraProtocolError("nav_context pose fields differ from the schema")
    normalized_orientation = {
        axis: _finite_float(
            orientation[axis],
            f"nav_context.pose.orientation.{axis}",
        )
        for axis in ("x", "y", "z", "w")
    }
    norm = math.sqrt(sum(component * component for component in normalized_orientation.values()))
    if not 0.5 <= norm <= 1.5:
        raise CameraProtocolError("nav_context pose quaternion is invalid")
    normalized_orientation = {
        axis: component / norm
        for axis, component in normalized_orientation.items()
    }
    delta = _finite_float(
        context["pose_capture_delta_sec"],
        "nav_context.pose_capture_delta_sec",
    )
    if delta < 0.0:
        raise CameraProtocolError("nav_context pose/capture delta must be non-negative")
    normalized = {
        "schema_version": CAMERA_NAV_CONTEXT_SCHEMA_VERSION,
        "nav_session_id": validate_session_id(context["nav_session_id"]),
        "map_revision": revision,
        "map_content_sha256": checksum,
        "global_frame": validate_frame_id(context["global_frame"]),
        "base_frame": validate_frame_id(context["base_frame"]),
        "pose_source": pose_source,
        "capture_reference_stamp": normalize_stamp(
            context["capture_reference_stamp"],
            "nav_context.capture_reference_stamp",
        ),
        "pose_source_stamp": normalize_stamp(
            context["pose_source_stamp"],
            "nav_context.pose_source_stamp",
        ),
        "pose_capture_delta_sec": delta,
        "pose": {
            "position": {
                axis: _finite_float(
                    position[axis],
                    f"nav_context.pose.position.{axis}",
                )
                for axis in ("x", "y", "z")
            },
            "orientation": normalized_orientation,
        },
    }
    actual_delta = stamp_delta_seconds(
        normalized["capture_reference_stamp"],
        normalized["pose_source_stamp"],
    )
    if abs(actual_delta - normalized["pose_capture_delta_sec"]) > 1.0e-8:
        raise CameraProtocolError(
            "nav_context pose/capture delta is inconsistent"
        )
    return normalized


def stamp_delta_seconds(first: Mapping[str, Any], second: Mapping[str, Any]) -> float:
    left = normalize_stamp(first, "first_stamp")
    right = normalize_stamp(second, "second_stamp")
    left_ns = left["sec"] * 1_000_000_000 + left["nanosec"]
    right_ns = right["sec"] * 1_000_000_000 + right["nanosec"]
    return abs(left_ns - right_ns) / 1_000_000_000.0


def validate_nav_context_against_session_state(
    nav_context: Any,
    session_state: Mapping[str, Any],
    *,
    max_pose_capture_delta_sec: float,
) -> dict[str, Any]:
    """Require an exact capture-to-materialized-map binding."""

    context = normalize_nav_context(nav_context)
    state = _mapping(session_state, "session_state")
    required = (
        "session_id",
        "map_revision",
        "map_content_sha256",
        "global_frame",
        "base_frame",
    )
    _require_keys(state, "session_state", required)
    comparisons = {
        "nav session": (
            context["nav_session_id"],
            validate_session_id(state["session_id"]),
        ),
        "map revision": (
            context["map_revision"],
            _positive_int(state["map_revision"], "session_state.map_revision"),
        ),
        "map checksum": (
            context["map_content_sha256"],
            str(state["map_content_sha256"] or "").lower(),
        ),
        "global frame": (
            context["global_frame"],
            validate_frame_id(state["global_frame"]),
        ),
        "base frame": (
            context["base_frame"],
            validate_frame_id(state["base_frame"]),
        ),
    }
    for name, (captured, current) in comparisons.items():
        if captured != current:
            raise CameraProtocolError(
                f"camera {name} does not match materialized nav session state"
            )
    maximum = _finite_float(
        max_pose_capture_delta_sec,
        "max_pose_capture_delta_sec",
    )
    if maximum < 0.0:
        raise CameraProtocolError("max pose/capture delta must be non-negative")
    if context["pose_capture_delta_sec"] > maximum:
        raise CameraProtocolError(
            "capture-time TF is too far from the paired camera source stamp"
        )
    return context


def normalize_camera_info(value: Any, *, width: int, height: int) -> dict[str, Any]:
    info = _mapping(value, "camera_info")
    _require_keys(
        info,
        "camera_info",
        ("width", "height", "distortion_model", "d", "k", "r", "p"),
    )
    info_width = _positive_int(info["width"], "camera_info.width")
    info_height = _positive_int(info["height"], "camera_info.height")
    if (info_width, info_height) != (int(width), int(height)):
        raise CameraProtocolError(
            "camera_info shape does not match packet image shape"
        )
    model = str(info["distortion_model"] or "").strip()
    if not model or len(model) > 64:
        raise CameraProtocolError("invalid camera_info.distortion_model")
    return {
        "width": info_width,
        "height": info_height,
        "distortion_model": model,
        "d": _finite_vector(
            info["d"],
            name="camera_info.d",
            max_length=16,
        ),
        "k": _finite_vector(info["k"], name="camera_info.k", length=9),
        "r": _finite_vector(info["r"], name="camera_info.r", length=9),
        "p": _finite_vector(info["p"], name="camera_info.p", length=12),
    }


def jpeg_dimensions(encoded: bytes) -> tuple[int, int]:
    """Return JPEG ``(width,height)`` without allocating its decoded image."""

    data = bytes(encoded)
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise CameraProtocolError("RGB payload is not a JPEG")
    index = 2
    while index < len(data):
        while index < len(data) and data[index] == 0xFF:
            index += 1
        if index >= len(data):
            break
        marker = data[index]
        index += 1
        if marker in {0x01, 0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > len(data):
            break
        segment_length = struct.unpack(">H", data[index : index + 2])[0]
        if segment_length < 2 or index + segment_length > len(data):
            raise CameraProtocolError("malformed JPEG segment")
        if marker in _JPEG_SOF_MARKERS:
            if segment_length < 7:
                raise CameraProtocolError("malformed JPEG SOF segment")
            height, width = struct.unpack(">HH", data[index + 3 : index + 7])
            if width < 1 or height < 1:
                raise CameraProtocolError("JPEG dimensions must be positive")
            return int(width), int(height)
        if marker == 0xDA:
            break
        index += segment_length
    raise CameraProtocolError("JPEG dimensions were not found")


def png_dimensions(encoded: bytes) -> tuple[int, int, int, int]:
    """Return PNG ``(width,height,bit_depth,color_type)`` from IHDR."""

    data = bytes(encoded)
    if len(data) < 33 or data[:8] != _PNG_SIGNATURE:
        raise CameraProtocolError("depth payload is not a PNG")
    chunk_length = struct.unpack(">I", data[8:12])[0]
    if chunk_length != 13 or data[12:16] != b"IHDR":
        raise CameraProtocolError("PNG does not begin with a valid IHDR")
    width, height, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    if width < 1 or height < 1:
        raise CameraProtocolError("PNG dimensions must be positive")
    return int(width), int(height), int(bit_depth), int(color_type)


def encode_bgr_jpeg(image_bgr: np.ndarray, *, quality: int = 80) -> bytes:
    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise CameraProtocolError("RGB source must be a uint8 HxWx3 BGR array")
    jpeg_quality = min(100, max(1, int(quality)))
    ok, encoded = cv2.imencode(
        ".jpg",
        np.ascontiguousarray(image),
        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
    )
    if not ok:
        raise CameraProtocolError("OpenCV failed to encode RGB JPEG")
    return encoded.tobytes()


def decode_jpeg_rgb(encoded: bytes, *, expected_shape: tuple[int, int]) -> np.ndarray:
    expected_height, expected_width = map(int, expected_shape)
    if jpeg_dimensions(encoded) != (expected_width, expected_height):
        raise CameraProtocolError("JPEG dimensions do not match packet header")
    image_bgr = cv2.imdecode(
        np.frombuffer(encoded, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if (
        image_bgr is None
        or image_bgr.dtype != np.uint8
        or image_bgr.shape != (expected_height, expected_width, 3)
    ):
        raise CameraProtocolError("decoded JPEG has invalid shape or dtype")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def depth_m_to_u16_mm(depth_m: np.ndarray) -> np.ndarray:
    """Convert sparse metres to PNG transport units; NaN/invalid becomes zero."""

    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise CameraProtocolError("depth_m must be a 2D array")
    finite_positive = np.isfinite(depth) & (depth > 0.0)
    if finite_positive.any() and float(np.max(depth[finite_positive])) > 65.535:
        raise CameraProtocolError("depth exceeds uint16 millimetre range")
    output = np.zeros(depth.shape, dtype=np.uint16)
    output[finite_positive] = np.clip(
        np.rint(depth[finite_positive] * 1000.0),
        1,
        np.iinfo(np.uint16).max,
    ).astype(np.uint16)
    return output


def encode_depth_png(depth_m: np.ndarray, *, compression: int = 3) -> bytes:
    depth_mm = depth_m_to_u16_mm(depth_m)
    level = min(9, max(0, int(compression)))
    ok, encoded = cv2.imencode(
        ".png",
        depth_mm,
        [int(cv2.IMWRITE_PNG_COMPRESSION), level],
    )
    if not ok:
        raise CameraProtocolError("OpenCV failed to encode depth PNG")
    return encoded.tobytes()


def decode_depth_png_m(
    encoded: bytes,
    *,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    """Decode uint16 millimetres to float32 metres and restore zero to NaN."""

    expected_height, expected_width = map(int, expected_shape)
    dimensions = png_dimensions(encoded)
    if dimensions != (expected_width, expected_height, 16, 0):
        raise CameraProtocolError(
            "depth PNG must be 16-bit grayscale with the packet dimensions"
        )
    depth_mm = cv2.imdecode(
        np.frombuffer(encoded, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    if (
        depth_mm is None
        or depth_mm.dtype != np.uint16
        or depth_mm.shape != (expected_height, expected_width)
    ):
        raise CameraProtocolError("decoded depth PNG has invalid shape or dtype")
    depth_m = depth_mm.astype(np.float32) * np.float32(0.001)
    depth_m[depth_mm == 0] = np.nan
    return depth_m


def _normalize_audit(
    value: Any,
    *,
    sequence: int,
    capture_stamp: Mapping[str, Any],
    rgb_source_stamp: Mapping[str, Any],
    cloud_source_stamp: Mapping[str, Any],
    frame_id: str,
    calibration_sha256: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    audit = dict(_mapping(value, "audit"))
    # Canonical serialization recursively rejects every NaN/Inf or non-JSON value.
    audit = _decode_json(_canonical_json(audit))
    _require_keys(
        audit,
        "audit",
        (
            "schema_version",
            "sequence",
            "pairing",
            "capture_stamp",
            "standardized_frame_id",
            "calibration_sha256",
            "depth",
        ),
    )
    if audit["schema_version"] != CAMERA_AUDIT_SCHEMA_VERSION:
        raise CameraProtocolError("unsupported camera audit schema")
    if _nonnegative_int(audit["sequence"], "audit.sequence") != sequence:
        raise CameraProtocolError("audit sequence differs from packet sequence")
    if str(audit["standardized_frame_id"]) != frame_id:
        raise CameraProtocolError("audit frame differs from packet frame")
    if str(audit["calibration_sha256"]) != calibration_sha256:
        raise CameraProtocolError("audit calibration hash differs from packet")

    audit_capture = _mapping(audit["capture_stamp"], "audit.capture_stamp")
    if normalize_stamp(audit_capture, "audit.capture_stamp") != dict(capture_stamp):
        raise CameraProtocolError("audit capture stamp differs from packet")
    pairing = _mapping(audit["pairing"], "audit.pairing")
    _require_keys(
        pairing,
        "audit.pairing",
        ("rgb_source_stamp", "cloud_source_stamp", "source_delta_sec"),
    )
    if normalize_stamp(
        pairing["rgb_source_stamp"], "audit.pairing.rgb_source_stamp"
    ) != dict(rgb_source_stamp):
        raise CameraProtocolError("audit RGB source stamp differs from packet")
    if normalize_stamp(
        pairing["cloud_source_stamp"], "audit.pairing.cloud_source_stamp"
    ) != dict(cloud_source_stamp):
        raise CameraProtocolError("audit cloud source stamp differs from packet")
    declared_delta = _finite_float(
        pairing["source_delta_sec"],
        "audit.pairing.source_delta_sec",
    )
    actual_delta = stamp_delta_seconds(rgb_source_stamp, cloud_source_stamp)
    if abs(declared_delta - actual_delta) > 1.0e-8:
        raise CameraProtocolError("audit source delta is inconsistent")

    depth = _mapping(audit["depth"], "audit.depth")
    _require_keys(
        depth,
        "audit.depth",
        (
            "encoding",
            "unit",
            "invalid_value",
            "completion_applied",
            "input_points",
            "finite_points",
            "range_valid_points",
            "projected_in_bounds",
            "observed_pixels",
            "z_buffer_collisions",
            "coverage_ratio",
        ),
    )
    if (
        depth["encoding"] != "32FC1"
        or depth["unit"] != "meter"
        or str(depth["invalid_value"]).lower() != "nan"
        or depth["completion_applied"] is not False
    ):
        raise CameraProtocolError("audit does not describe sparse 32FC1/NaN depth")
    input_points = _nonnegative_int(depth["input_points"], "audit.depth.input_points")
    finite_points = _nonnegative_int(
        depth["finite_points"], "audit.depth.finite_points"
    )
    range_points = _nonnegative_int(
        depth["range_valid_points"], "audit.depth.range_valid_points"
    )
    projected = _nonnegative_int(
        depth["projected_in_bounds"], "audit.depth.projected_in_bounds"
    )
    observed = _nonnegative_int(
        depth["observed_pixels"], "audit.depth.observed_pixels"
    )
    collisions = _nonnegative_int(
        depth["z_buffer_collisions"], "audit.depth.z_buffer_collisions"
    )
    if not 0 <= observed <= projected <= range_points <= finite_points <= input_points:
        raise CameraProtocolError("audit depth point counts are not monotonic")
    if projected - observed != collisions:
        raise CameraProtocolError("audit z-buffer collision count is inconsistent")
    coverage = _finite_float(depth["coverage_ratio"], "audit.depth.coverage_ratio")
    expected_coverage = observed / float(width * height)
    if abs(coverage - expected_coverage) > 1.0e-8:
        raise CameraProtocolError("audit depth coverage ratio is inconsistent")
    return audit


def encode_camera_packet(
    *,
    session_id: str,
    sequence: int,
    capture_stamp: Mapping[str, Any],
    rgb_source_stamp: Mapping[str, Any],
    cloud_source_stamp: Mapping[str, Any],
    frame_id: str,
    width: int,
    height: int,
    calibration_sha256: str,
    camera_info: Mapping[str, Any],
    audit: Mapping[str, Any],
    rgb_jpeg: bytes,
    depth_png: bytes,
    sent_wall_time: float,
    jpeg_quality: int,
    nav_context: Mapping[str, Any] | None = None,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> EncodedCameraPacket:
    session = validate_session_id(session_id)
    seq = _nonnegative_int(sequence, "sequence")
    capture = normalize_stamp(capture_stamp, "capture_stamp")
    rgb_stamp = normalize_stamp(rgb_source_stamp, "rgb_source_stamp")
    cloud_stamp = normalize_stamp(cloud_source_stamp, "cloud_source_stamp")
    frame = validate_frame_id(frame_id)
    image_width = _positive_int(width, "width")
    image_height = _positive_int(height, "height")
    if image_width * image_height > 16_777_216:
        raise CameraProtocolError("camera image shape is implausibly large")
    calibration = str(calibration_sha256 or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", calibration):
        raise CameraProtocolError("calibration_sha256 must be 64 lowercase hex chars")
    info = normalize_camera_info(
        camera_info,
        width=image_width,
        height=image_height,
    )
    rgb = bytes(rgb_jpeg)
    depth = bytes(depth_png)
    if jpeg_dimensions(rgb) != (image_width, image_height):
        raise CameraProtocolError("JPEG dimensions do not match packet shape")
    if png_dimensions(depth) != (image_width, image_height, 16, 0):
        raise CameraProtocolError("depth PNG is not matching 16-bit grayscale")
    payload = rgb + depth
    if len(payload) > int(max_payload_bytes):
        raise CameraProtocolError("camera payload exceeds configured limit")

    normalized_audit = _normalize_audit(
        audit,
        sequence=seq,
        capture_stamp=capture,
        rgb_source_stamp=rgb_stamp,
        cloud_source_stamp=cloud_stamp,
        frame_id=frame,
        calibration_sha256=calibration,
        width=image_width,
        height=image_height,
    )
    header = {
        "magic": CAMERA_MAGIC,
        "schema_version": CAMERA_SCHEMA_VERSION,
        "session_id": session,
        "sequence": seq,
        "capture_stamp": capture,
        "rgb_source_stamp": rgb_stamp,
        "cloud_source_stamp": cloud_stamp,
        "source_pair_delta_sec": stamp_delta_seconds(rgb_stamp, cloud_stamp),
        "sent_wall_time": _finite_float(sent_wall_time, "sent_wall_time"),
        "frame_id": frame,
        "width": image_width,
        "height": image_height,
        "calibration_sha256": calibration,
        "camera_info": info,
        "rgb_encoding": "jpeg_srgb",
        "depth_encoding": "png_16UC1_mm_zero_invalid",
        "jpeg_quality": min(100, max(1, int(jpeg_quality))),
        "rgb_length": len(rgb),
        "depth_length": len(depth),
        "payload_length": len(payload),
        "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
        "depth_sha256": hashlib.sha256(depth).hexdigest(),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "payload_crc32": f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}",
        "audit": normalized_audit,
    }
    if nav_context is not None:
        normalized_context = normalize_nav_context(nav_context)
        if normalized_context["capture_reference_stamp"] != capture:
            raise CameraProtocolError(
                "nav_context capture reference differs from packet capture stamp"
            )
        header["nav_context"] = normalized_context
    wire_digest = hashlib.sha256()
    wire_digest.update(_canonical_json(header))
    wire_digest.update(b"\0")
    wire_digest.update(payload)
    header["wire_sha256"] = wire_digest.hexdigest()
    header_bytes = _canonical_json(header)
    if not 0 < len(header_bytes) <= int(max_header_bytes):
        raise CameraProtocolError("camera header exceeds configured limit")
    frame_bytes = struct.pack(">I", len(header_bytes)) + header_bytes + payload
    return EncodedCameraPacket(header=header, frame=frame_bytes)


def decode_camera_parts(
    header: Mapping[str, Any],
    payload: bytes,
    *,
    expected_calibration_sha256: str | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> DecodedCameraPacket:
    value = dict(_mapping(header, "camera header"))
    _require_keys(
        value,
        "camera header",
        (
            "magic",
            "schema_version",
            "session_id",
            "sequence",
            "capture_stamp",
            "rgb_source_stamp",
            "cloud_source_stamp",
            "source_pair_delta_sec",
            "sent_wall_time",
            "frame_id",
            "width",
            "height",
            "calibration_sha256",
            "camera_info",
            "rgb_encoding",
            "depth_encoding",
            "jpeg_quality",
            "rgb_length",
            "depth_length",
            "payload_length",
            "rgb_sha256",
            "depth_sha256",
            "payload_sha256",
            "payload_crc32",
            "audit",
            "wire_sha256",
        ),
    )
    if value["magic"] != CAMERA_MAGIC:
        raise CameraProtocolError("unexpected camera packet magic")
    if value["schema_version"] != CAMERA_SCHEMA_VERSION:
        raise CameraProtocolError("unsupported camera packet schema")
    validate_session_id(value["session_id"])
    sequence = _nonnegative_int(value["sequence"], "sequence")
    capture = normalize_stamp(value["capture_stamp"], "capture_stamp")
    rgb_stamp = normalize_stamp(value["rgb_source_stamp"], "rgb_source_stamp")
    cloud_stamp = normalize_stamp(value["cloud_source_stamp"], "cloud_source_stamp")
    actual_delta = stamp_delta_seconds(rgb_stamp, cloud_stamp)
    declared_delta = _finite_float(
        value["source_pair_delta_sec"], "source_pair_delta_sec"
    )
    if abs(actual_delta - declared_delta) > 1.0e-8:
        raise CameraProtocolError("packet source pair delta is inconsistent")
    _finite_float(value["sent_wall_time"], "sent_wall_time")
    frame_id = validate_frame_id(value["frame_id"])
    width = _positive_int(value["width"], "width")
    height = _positive_int(value["height"], "height")
    if expected_width is not None and width != int(expected_width):
        raise CameraProtocolError("camera width differs from receiver contract")
    if expected_height is not None and height != int(expected_height):
        raise CameraProtocolError("camera height differs from receiver contract")
    calibration = str(value["calibration_sha256"] or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", calibration):
        raise CameraProtocolError("invalid calibration_sha256")
    if (
        expected_calibration_sha256 is not None
        and calibration != str(expected_calibration_sha256).lower()
    ):
        raise CameraProtocolError("camera calibration hash mismatch")
    normalize_camera_info(value["camera_info"], width=width, height=height)
    if value["rgb_encoding"] != "jpeg_srgb":
        raise CameraProtocolError("unsupported RGB wire encoding")
    if value["depth_encoding"] != "png_16UC1_mm_zero_invalid":
        raise CameraProtocolError("unsupported depth wire encoding")
    quality = _positive_int(value["jpeg_quality"], "jpeg_quality")
    if quality > 100:
        raise CameraProtocolError("jpeg_quality exceeds 100")

    rgb_length = _positive_int(value["rgb_length"], "rgb_length")
    depth_length = _positive_int(value["depth_length"], "depth_length")
    payload_length = _positive_int(value["payload_length"], "payload_length")
    raw = bytes(payload)
    if payload_length != len(raw) or rgb_length + depth_length != len(raw):
        raise CameraProtocolError("camera payload component lengths are inconsistent")
    if len(raw) > int(max_payload_bytes):
        raise CameraProtocolError("camera payload exceeds receiver limit")
    rgb = raw[:rgb_length]
    depth = raw[rgb_length:]
    if hashlib.sha256(rgb).hexdigest() != str(value["rgb_sha256"]).lower():
        raise CameraProtocolError("RGB JPEG SHA-256 mismatch")
    if hashlib.sha256(depth).hexdigest() != str(value["depth_sha256"]).lower():
        raise CameraProtocolError("depth PNG SHA-256 mismatch")
    if hashlib.sha256(raw).hexdigest() != str(value["payload_sha256"]).lower():
        raise CameraProtocolError("camera payload SHA-256 mismatch")
    if f"{zlib.crc32(raw) & 0xFFFFFFFF:08x}" != str(
        value["payload_crc32"]
    ).lower():
        raise CameraProtocolError("camera payload CRC32 mismatch")
    wire_header = dict(value)
    expected_wire = str(wire_header.pop("wire_sha256") or "").lower()
    wire_digest = hashlib.sha256()
    wire_digest.update(_canonical_json(wire_header))
    wire_digest.update(b"\0")
    wire_digest.update(raw)
    if wire_digest.hexdigest() != expected_wire:
        raise CameraProtocolError("camera wire SHA-256 mismatch")
    if jpeg_dimensions(rgb) != (width, height):
        raise CameraProtocolError("JPEG dimensions differ from header")
    if png_dimensions(depth) != (width, height, 16, 0):
        raise CameraProtocolError("depth PNG format differs from header")
    _normalize_audit(
        value["audit"],
        sequence=sequence,
        capture_stamp=capture,
        rgb_source_stamp=rgb_stamp,
        cloud_source_stamp=cloud_stamp,
        frame_id=frame_id,
        calibration_sha256=calibration,
        width=width,
        height=height,
    )
    if "nav_context" in value:
        value["nav_context"] = normalize_nav_context(value["nav_context"])
        if value["nav_context"]["capture_reference_stamp"] != capture:
            raise CameraProtocolError(
                "nav_context capture reference differs from packet capture stamp"
            )
    return DecodedCameraPacket(header=value, rgb_jpeg=rgb, depth_png=depth)


def split_camera_frame(
    frame: bytes,
    *,
    expected_calibration_sha256: str | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> DecodedCameraPacket:
    raw = bytes(frame)
    if len(raw) < 4:
        raise CameraProtocolError("truncated camera frame prefix")
    header_length = struct.unpack(">I", raw[:4])[0]
    if not 0 < header_length <= int(max_header_bytes):
        raise CameraProtocolError("invalid camera header length")
    if len(raw) < 4 + header_length:
        raise CameraProtocolError("truncated camera frame header")
    header = _decode_json(raw[4 : 4 + header_length])
    payload = raw[4 + header_length :]
    return decode_camera_parts(
        header,
        payload,
        expected_calibration_sha256=expected_calibration_sha256,
        expected_width=expected_width,
        expected_height=expected_height,
        max_payload_bytes=max_payload_bytes,
    )


def _recv_exact(sock: socket.socket, size: int, *, label: str) -> bytes:
    chunks: list[bytes] = []
    remaining = int(size)
    while remaining:
        try:
            chunk = sock.recv(remaining)
        except socket.timeout as error:
            raise CameraProtocolError(f"timeout while reading camera {label}") from error
        if not chunk:
            raise ConnectionError(f"socket closed while reading camera {label}")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_camera_packet(
    sock: socket.socket,
    *,
    idle_timeout_sec: float,
    partial_timeout_sec: float,
    expected_calibration_sha256: str | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> DecodedCameraPacket:
    """Read one frame; any timeout is fatal to the current TCP connection."""

    sock.settimeout(max(0.1, float(idle_timeout_sec)))
    prefix = _recv_exact(sock, 4, label="frame prefix")
    header_length = struct.unpack(">I", prefix)[0]
    if not 0 < header_length <= int(max_header_bytes):
        raise CameraProtocolError("invalid camera header length")
    sock.settimeout(max(0.1, float(partial_timeout_sec)))
    header = _decode_json(
        _recv_exact(sock, header_length, label="frame header")
    )
    payload_length = _positive_int(
        header.get("payload_length"),
        "payload_length",
    )
    if payload_length > int(max_payload_bytes):
        raise CameraProtocolError("camera payload exceeds receiver limit")
    payload = _recv_exact(sock, payload_length, label="frame payload")
    return decode_camera_parts(
        header,
        payload,
        expected_calibration_sha256=expected_calibration_sha256,
        expected_width=expected_width,
        expected_height=expected_height,
        max_payload_bytes=max_payload_bytes,
    )


class CameraSequenceGuard:
    """Pin one camera session and reject duplicate/reordered TCP captures."""

    def __init__(self, expected_session_id: str | None = None) -> None:
        self.expected_session_id = (
            validate_session_id(expected_session_id)
            if expected_session_id
            else None
        )
        self.active_session_id: str | None = None
        self.last_sequence: int | None = None

    def accept(self, packet: DecodedCameraPacket) -> None:
        session = validate_session_id(packet.session_id)
        if self.expected_session_id is not None and session != self.expected_session_id:
            raise CameraProtocolError("camera session does not match expected session")
        if self.active_session_id is None:
            self.active_session_id = session
        elif session != self.active_session_id:
            raise CameraProtocolError(
                "camera session changed; restart receiver to authorize a new session"
            )
        sequence = packet.sequence
        if self.last_sequence is not None and sequence <= self.last_sequence:
            raise CameraProtocolError("duplicate or reordered camera sequence")
        self.last_sequence = sequence


def configure_tcp_keepalive(
    sock: socket.socket,
    *,
    idle_sec: int = 10,
    interval_sec: int = 3,
    count: int = 3,
) -> None:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    if hasattr(socket, "TCP_KEEPIDLE"):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, max(1, int(idle_sec)))
    if hasattr(socket, "TCP_KEEPINTVL"):
        sock.setsockopt(
            socket.IPPROTO_TCP,
            socket.TCP_KEEPINTVL,
            max(1, int(interval_sec)),
        )
    if hasattr(socket, "TCP_KEEPCNT"):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, max(1, int(count)))
