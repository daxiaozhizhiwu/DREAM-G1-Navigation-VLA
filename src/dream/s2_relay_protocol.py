"""Small, dependency-free wire protocol for the S2 read-only nav-state relay.

The protocol deliberately carries only two standard ROS concepts:

* a low-rate, reliable OccupancyGrid snapshot over a length-prefixed TCP frame;
* a throttled global Odometry sample over one JSON UDP datagram.
* a bounded session/revision manifest for the isolated ROS receiver.

This module has no ROS imports so packet validation can be tested offline before
any process is connected to the robot network.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import struct
import time
import zlib
from array import array
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = "dream_s2_nav_state/v1"
MAP_MAGIC = "S2_NAV_MAP_V1"
MAP_ACK_MAGIC = "S2_NAV_MAP_ACK_V1"
POSE_MAGIC = "S2_NAV_POSE_V1"
SESSION_STATE_SCHEMA = "dream_s2_relay_session_state/v1"
DEFAULT_MAX_HEADER_BYTES = 64 * 1024
DEFAULT_MAX_MAP_PAYLOAD_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_POSE_DATAGRAM_BYTES = 60 * 1024
DEFAULT_MAX_SESSION_STATE_BYTES = 4096

_SESSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class RelayProtocolError(ValueError):
    """Raised when a relay packet violates the frozen wire contract."""


@dataclass(frozen=True)
class EncodedMapPacket:
    """One validated map packet ready to be written to a TCP socket."""

    header: dict[str, Any]
    frame: bytes

    @property
    def content_sha256(self) -> str:
        return str(self.header["content_sha256"])


@dataclass(frozen=True)
class DecodedMapPacket:
    """Decoded map metadata and signed OccupancyGrid cell values."""

    header: dict[str, Any]
    occupancy: tuple[int, ...]

    @property
    def session_id(self) -> str:
        return str(self.header["session_id"])

    @property
    def revision(self) -> int:
        return int(self.header["revision"])

    @property
    def content_sha256(self) -> str:
        return str(self.header["content_sha256"])


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            dict(payload),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise RelayProtocolError("packet contains a non-JSON or non-finite value") from exc


def _reject_json_constant(value: str) -> None:
    raise RelayProtocolError(f"non-finite JSON constant is forbidden: {value}")


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RelayProtocolError(f"{name} must be a JSON object")
    return value


def _require_keys(mapping: Mapping[str, Any], name: str, keys: Sequence[str]) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise RelayProtocolError(f"{name} is missing required fields: {missing}")


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RelayProtocolError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise RelayProtocolError(f"{name} must be finite")
    return result


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RelayProtocolError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise RelayProtocolError(f"{name} must be non-negative")
    return result


def validate_session_id(value: Any) -> str:
    session_id = str(value or "").strip()
    if not _SESSION_PATTERN.fullmatch(session_id):
        raise RelayProtocolError(
            "session_id must contain 1-128 safe characters "
            "([A-Za-z0-9_.:-]) and start with an alphanumeric character"
        )
    return session_id


def _validate_frame_id(value: Any, name: str) -> str:
    frame_id = str(value or "").strip()
    if not frame_id or len(frame_id) > 256 or any(char.isspace() for char in frame_id):
        raise RelayProtocolError(f"{name} must be a non-empty ROS frame without whitespace")
    return frame_id


def normalize_stamp(value: Mapping[str, Any] | None) -> dict[str, int]:
    stamp = _require_mapping(value, "stamp")
    _require_keys(stamp, "stamp", ("sec", "nanosec"))
    sec = _nonnegative_int(stamp["sec"], "stamp.sec")
    nanosec = _nonnegative_int(stamp["nanosec"], "stamp.nanosec")
    if nanosec >= 1_000_000_000:
        raise RelayProtocolError("stamp must have sec >= 0 and 0 <= nanosec < 1e9")
    return {"sec": sec, "nanosec": nanosec}


def stamp_from_seconds(value: float) -> dict[str, int]:
    seconds = _finite_float(value, "timestamp")
    if seconds < 0:
        raise RelayProtocolError("timestamp must be non-negative")
    sec = int(math.floor(seconds))
    nanosec = int(round((seconds - sec) * 1_000_000_000))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return {"sec": sec, "nanosec": nanosec}


def _normalize_xyz(mapping: Mapping[str, Any], name: str) -> dict[str, float]:
    mapping = _require_mapping(mapping, name)
    _require_keys(mapping, name, ("x", "y", "z"))
    return {
        axis: _finite_float(mapping[axis], f"{name}.{axis}")
        for axis in ("x", "y", "z")
    }


def _normalize_quaternion(mapping: Mapping[str, Any], name: str) -> dict[str, float]:
    mapping = _require_mapping(mapping, name)
    _require_keys(mapping, name, ("x", "y", "z", "w"))
    result = {
        axis: _finite_float(mapping[axis], f"{name}.{axis}")
        for axis in ("x", "y", "z", "w")
    }
    norm = math.sqrt(sum(value * value for value in result.values()))
    if norm < 1.0e-6:
        raise RelayProtocolError(f"{name} quaternion norm is zero")
    if not 0.5 <= norm <= 1.5:
        raise RelayProtocolError(f"{name} quaternion norm {norm:.6f} is implausible")
    return {axis: value / norm for axis, value in result.items()}


def normalize_origin(origin: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    origin = _require_mapping(origin, "origin")
    _require_keys(origin, "origin", ("position", "orientation"))
    return {
        "position": _normalize_xyz(origin["position"], "origin.position"),
        "orientation": _normalize_quaternion(
            origin["orientation"],
            "origin.orientation",
        ),
    }


def _normalize_covariance(values: Sequence[Any] | None, name: str) -> list[float]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise RelayProtocolError(f"{name} covariance must contain 36 values")
    covariance = list(values)
    if len(covariance) != 36:
        raise RelayProtocolError(f"{name} covariance must contain 36 values")
    return [_finite_float(value, f"{name}.covariance") for value in covariance]


def _occupancy_bytes(
    occupancy: Iterable[Any],
    *,
    expected_cells: int,
) -> bytes:
    values = array("b")
    for index, value in enumerate(occupancy):
        if isinstance(value, bool) or not isinstance(value, int):
            raise RelayProtocolError(f"occupancy[{index}] must be an integer")
        cell = int(value)
        if not -1 <= cell <= 100:
            raise RelayProtocolError(
                f"occupancy[{index}]={cell} is outside the ROS OccupancyGrid range [-1, 100]"
            )
        values.append(cell)
    if len(values) != expected_cells:
        raise RelayProtocolError(
            f"occupancy contains {len(values)} cells, expected width*height={expected_cells}"
        )
    return values.tobytes()


def _map_content_descriptor(
    *,
    frame_id: str,
    width: int,
    height: int,
    resolution: float,
    origin: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "frame_id": frame_id,
        "width": width,
        "height": height,
        "resolution": resolution,
        "origin": dict(origin),
        "occupancy_encoding": "ros_int8",
    }


def _map_content_sha256(descriptor: Mapping[str, Any], raw: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(_canonical_json(descriptor))
    digest.update(b"\0")
    digest.update(raw)
    return digest.hexdigest()


def encode_framed_packet(
    header: Mapping[str, Any],
    payload: bytes = b"",
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_payload_bytes: int = DEFAULT_MAX_MAP_PAYLOAD_BYTES,
) -> bytes:
    header_bytes = _canonical_json(header)
    if not 0 < len(header_bytes) <= int(max_header_bytes):
        raise RelayProtocolError(f"invalid header length: {len(header_bytes)}")
    if len(payload) > int(max_payload_bytes):
        raise RelayProtocolError(f"payload too large: {len(payload)}")
    return struct.pack(">I", len(header_bytes)) + header_bytes + bytes(payload)


def encode_map_packet(
    *,
    session_id: str,
    revision: int,
    sequence: int,
    source_topic: str,
    source_stamp: Mapping[str, Any],
    frame_id: str,
    width: int,
    height: int,
    resolution: float,
    origin: Mapping[str, Any],
    occupancy: Iterable[Any],
    map_load_time: Mapping[str, Any] | None = None,
    sent_wall_time: float | None = None,
    compression_level: int = 3,
) -> EncodedMapPacket:
    """Validate and encode one OccupancyGrid snapshot."""

    session = validate_session_id(session_id)
    revision_value = _nonnegative_int(revision, "revision")
    if revision_value < 1:
        raise RelayProtocolError("revision must be at least 1")
    sequence_value = _nonnegative_int(sequence, "sequence")
    topic = str(source_topic or "").strip()
    if not topic.startswith("/") or len(topic) > 512:
        raise RelayProtocolError("source_topic must be an absolute ROS topic")
    frame = _validate_frame_id(frame_id, "frame_id")
    width_value = _nonnegative_int(width, "width")
    height_value = _nonnegative_int(height, "height")
    if width_value < 1 or height_value < 1:
        raise RelayProtocolError("width and height must be positive")
    cells = width_value * height_value
    if cells > DEFAULT_MAX_MAP_PAYLOAD_BYTES:
        raise RelayProtocolError(f"map cell count is too large: {cells}")
    resolution_value = _finite_float(resolution, "resolution")
    if resolution_value <= 0:
        raise RelayProtocolError("resolution must be positive")
    normalized_origin = normalize_origin(origin)
    raw = _occupancy_bytes(occupancy, expected_cells=cells)
    descriptor = _map_content_descriptor(
        frame_id=frame,
        width=width_value,
        height=height_value,
        resolution=resolution_value,
        origin=normalized_origin,
    )
    level = min(9, max(0, int(compression_level)))
    compressed = zlib.compress(raw, level)
    data_sha256 = hashlib.sha256(raw).hexdigest()
    content_sha256 = _map_content_sha256(descriptor, raw)
    header = {
        "magic": MAP_MAGIC,
        "schema_version": SCHEMA_VERSION,
        "session_id": session,
        "revision": revision_value,
        "sequence": sequence_value,
        "source_topic": topic,
        "source_stamp": normalize_stamp(source_stamp),
        "map_load_time": normalize_stamp(
            map_load_time
            if map_load_time is not None
            else {"sec": 0, "nanosec": 0}
        ),
        "sent_wall_time": _finite_float(
            time.time() if sent_wall_time is None else sent_wall_time,
            "sent_wall_time",
        ),
        **descriptor,
        "compression": "zlib",
        "uncompressed_length": len(raw),
        "compressed_length": len(compressed),
        "data_sha256": data_sha256,
        "content_sha256": content_sha256,
        "compressed_crc32": f"{zlib.crc32(compressed) & 0xFFFFFFFF:08x}",
    }
    wire_digest = hashlib.sha256()
    wire_digest.update(_canonical_json(header))
    wire_digest.update(b"\0")
    wire_digest.update(compressed)
    header["wire_sha256"] = wire_digest.hexdigest()
    return EncodedMapPacket(
        header=header,
        frame=encode_framed_packet(header, compressed),
    )


def _decode_header_bytes(header_bytes: bytes) -> dict[str, Any]:
    try:
        header = json.loads(
            header_bytes.decode("utf-8"),
            parse_constant=_reject_json_constant,
        )
    except RelayProtocolError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        RecursionError,
    ) as exc:
        raise RelayProtocolError("header is not valid UTF-8 JSON") from exc
    if not isinstance(header, dict):
        raise RelayProtocolError("header must be a JSON object")
    return header


def split_framed_packet(
    frame: bytes,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_payload_bytes: int = DEFAULT_MAX_MAP_PAYLOAD_BYTES,
) -> tuple[dict[str, Any], bytes]:
    if not isinstance(frame, (bytes, bytearray, memoryview)):
        raise RelayProtocolError("framed packet must be bytes")
    frame = bytes(frame)
    if len(frame) < 4:
        raise RelayProtocolError("truncated frame prefix")
    header_length = struct.unpack(">I", frame[:4])[0]
    if not 0 < header_length <= int(max_header_bytes):
        raise RelayProtocolError(f"invalid header length: {header_length}")
    if len(frame) < 4 + header_length:
        raise RelayProtocolError("truncated frame header")
    header = _decode_header_bytes(frame[4 : 4 + header_length])
    payload = frame[4 + header_length :]
    if len(payload) > int(max_payload_bytes):
        raise RelayProtocolError(f"payload too large: {len(payload)}")
    declared = _nonnegative_int(
        header.get("compressed_length", header.get("payload_length", 0)),
        "payload_length",
    )
    if declared != len(payload):
        raise RelayProtocolError(
            f"payload length mismatch: declared={declared}, actual={len(payload)}"
        )
    return header, payload


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = int(size)
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed while receiving a framed packet")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_framed_packet(
    sock: socket.socket,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    max_payload_bytes: int = DEFAULT_MAX_MAP_PAYLOAD_BYTES,
) -> tuple[dict[str, Any], bytes]:
    header_length = struct.unpack(">I", _recv_exact(sock, 4))[0]
    if not 0 < header_length <= int(max_header_bytes):
        raise RelayProtocolError(f"invalid header length: {header_length}")
    header = _decode_header_bytes(_recv_exact(sock, header_length))
    payload_length = _nonnegative_int(
        header.get("compressed_length", header.get("payload_length", 0)),
        "payload_length",
    )
    if not 0 <= payload_length <= int(max_payload_bytes):
        raise RelayProtocolError(f"invalid payload length: {payload_length}")
    return header, _recv_exact(sock, payload_length)


def _decode_map_parts_impl(
    header: Mapping[str, Any],
    compressed: bytes,
) -> DecodedMapPacket:
    """Validate checksums and decode a map received from the TCP stream."""

    normalized_header = dict(header)
    _require_keys(
        normalized_header,
        "map header",
        (
            "magic",
            "schema_version",
            "session_id",
            "revision",
            "sequence",
            "source_topic",
            "source_stamp",
            "map_load_time",
            "sent_wall_time",
            "frame_id",
            "width",
            "height",
            "resolution",
            "origin",
            "occupancy_encoding",
            "compression",
            "uncompressed_length",
            "compressed_length",
            "data_sha256",
            "content_sha256",
            "compressed_crc32",
            "wire_sha256",
        ),
    )
    if normalized_header.get("magic") != MAP_MAGIC:
        raise RelayProtocolError(f"unexpected map magic: {normalized_header.get('magic')!r}")
    if normalized_header.get("schema_version") != SCHEMA_VERSION:
        raise RelayProtocolError(
            f"unsupported schema_version: {normalized_header.get('schema_version')!r}"
        )
    validate_session_id(normalized_header.get("session_id"))
    revision = _nonnegative_int(normalized_header.get("revision"), "revision")
    if revision < 1:
        raise RelayProtocolError("revision must be at least 1")
    _nonnegative_int(normalized_header.get("sequence"), "sequence")
    frame_id = _validate_frame_id(normalized_header.get("frame_id"), "frame_id")
    width = _nonnegative_int(normalized_header.get("width"), "width")
    height = _nonnegative_int(normalized_header.get("height"), "height")
    if width < 1 or height < 1:
        raise RelayProtocolError("width and height must be positive")
    expected_cells = width * height
    if expected_cells > DEFAULT_MAX_MAP_PAYLOAD_BYTES:
        raise RelayProtocolError(f"map cell count is too large: {expected_cells}")
    resolution = _finite_float(normalized_header.get("resolution"), "resolution")
    if resolution <= 0:
        raise RelayProtocolError("resolution must be positive")
    origin = normalize_origin(normalized_header.get("origin"))
    normalize_stamp(normalized_header.get("source_stamp"))
    normalize_stamp(normalized_header.get("map_load_time"))
    _finite_float(normalized_header.get("sent_wall_time"), "sent_wall_time")
    source_topic = str(normalized_header.get("source_topic") or "")
    if not source_topic.startswith("/") or len(source_topic) > 512:
        raise RelayProtocolError("source_topic must be an absolute ROS topic")
    if normalized_header.get("occupancy_encoding") != "ros_int8":
        raise RelayProtocolError("only ros_int8 occupancy encoding is supported")
    if normalized_header.get("compression") != "zlib":
        raise RelayProtocolError("only zlib map compression is supported")
    declared_compressed = _nonnegative_int(
        normalized_header.get("compressed_length"),
        "compressed_length",
    )
    if declared_compressed != len(compressed):
        raise RelayProtocolError(
            f"compressed length mismatch: declared={declared_compressed}, actual={len(compressed)}"
        )
    expected_crc = str(normalized_header.get("compressed_crc32") or "").lower()
    actual_crc = f"{zlib.crc32(compressed) & 0xFFFFFFFF:08x}"
    if expected_crc != actual_crc:
        raise RelayProtocolError("compressed map CRC32 mismatch")
    wire_header = dict(normalized_header)
    expected_wire_sha256 = str(wire_header.pop("wire_sha256", "")).lower()
    wire_digest = hashlib.sha256()
    wire_digest.update(_canonical_json(wire_header))
    wire_digest.update(b"\0")
    wire_digest.update(compressed)
    if expected_wire_sha256 != wire_digest.hexdigest():
        raise RelayProtocolError("map wire SHA-256 mismatch")
    try:
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(compressed, expected_cells + 1)
    except zlib.error as exc:
        raise RelayProtocolError("invalid zlib map payload") from exc
    if (
        len(raw) > expected_cells
        or not decompressor.eof
        or decompressor.unused_data
        or decompressor.unconsumed_tail
    ):
        raise RelayProtocolError("zlib map payload exceeds or violates declared bounds")
    declared_raw = _nonnegative_int(
        normalized_header.get("uncompressed_length"),
        "uncompressed_length",
    )
    if declared_raw != expected_cells or len(raw) != expected_cells:
        raise RelayProtocolError(
            "uncompressed map length does not equal width*height: "
            f"declared={declared_raw}, actual={len(raw)}, cells={expected_cells}"
        )
    data_sha256 = hashlib.sha256(raw).hexdigest()
    if str(normalized_header.get("data_sha256") or "") != data_sha256:
        raise RelayProtocolError("map data SHA-256 mismatch")
    descriptor = _map_content_descriptor(
        frame_id=frame_id,
        width=width,
        height=height,
        resolution=resolution,
        origin=origin,
    )
    content_sha256 = _map_content_sha256(descriptor, raw)
    if str(normalized_header.get("content_sha256") or "") != content_sha256:
        raise RelayProtocolError("map content SHA-256 mismatch")
    values = array("b")
    values.frombytes(raw)
    if any(value < -1 or value > 100 for value in values):
        raise RelayProtocolError("decoded map contains cells outside [-1, 100]")
    normalized_header.update(
        frame_id=frame_id,
        width=width,
        height=height,
        resolution=resolution,
        origin=origin,
    )
    return DecodedMapPacket(
        header=normalized_header,
        occupancy=tuple(int(value) for value in values),
    )


def decode_map_parts(
    header: Mapping[str, Any],
    compressed: bytes,
) -> DecodedMapPacket:
    """Decode a map while normalizing all data-validation failures."""

    try:
        return _decode_map_parts_impl(header, compressed)
    except RelayProtocolError:
        raise
    except (TypeError, ValueError, OverflowError, KeyError, RecursionError) as exc:
        raise RelayProtocolError("invalid map packet field type") from exc


def decode_map_packet(frame: bytes) -> DecodedMapPacket:
    header, payload = split_framed_packet(frame)
    return decode_map_parts(header, payload)


def encode_map_ack(
    *,
    session_id: str,
    revision: int,
    content_sha256: str,
    status: str,
    message: str = "",
) -> bytes:
    normalized_status = str(status).lower()
    if normalized_status not in {"accepted", "duplicate", "rejected"}:
        raise RelayProtocolError(f"invalid map ack status: {status!r}")
    checksum = str(content_sha256 or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise RelayProtocolError("content_sha256 must be a lowercase SHA-256 hex digest")
    header = {
        "magic": MAP_ACK_MAGIC,
        "schema_version": SCHEMA_VERSION,
        "session_id": validate_session_id(session_id),
        "revision": _nonnegative_int(revision, "revision"),
        "content_sha256": checksum,
        "status": normalized_status,
        "message": str(message)[:1024],
        "payload_length": 0,
    }
    return encode_framed_packet(header)


def validate_map_ack(
    header: Mapping[str, Any],
    payload: bytes,
    *,
    session_id: str,
    revision: int,
    content_sha256: str,
) -> str:
    if payload:
        raise RelayProtocolError("map ack must not contain a payload")
    if header.get("magic") != MAP_ACK_MAGIC or header.get("schema_version") != SCHEMA_VERSION:
        raise RelayProtocolError("invalid map ack magic or schema")
    if validate_session_id(header.get("session_id")) != validate_session_id(session_id):
        raise RelayProtocolError("map ack session mismatch")
    if _nonnegative_int(header.get("revision"), "revision") != _nonnegative_int(
        revision,
        "revision",
    ):
        raise RelayProtocolError("map ack revision mismatch")
    if str(header.get("content_sha256") or "") != str(content_sha256):
        raise RelayProtocolError("map ack checksum mismatch")
    status = str(header.get("status") or "").lower()
    if status not in {"accepted", "duplicate"}:
        raise RelayProtocolError(f"map receiver rejected packet: {header.get('message', '')}")
    return status


class MapRevisionGuard:
    """Reject session changes, rollbacks and same-revision content conflicts."""

    def __init__(self, expected_session_id: str | None = None):
        self.expected_session_id = (
            validate_session_id(expected_session_id) if expected_session_id else None
        )
        self.current_revision = 0
        self.current_checksum = ""

    def accept(self, packet: DecodedMapPacket) -> str:
        session_id = packet.session_id
        if self.expected_session_id is None:
            self.expected_session_id = session_id
        elif session_id != self.expected_session_id:
            raise RelayProtocolError(
                f"map session changed from {self.expected_session_id!r} to {session_id!r}"
            )
        revision = packet.revision
        checksum = packet.content_sha256
        if revision < self.current_revision:
            raise RelayProtocolError(
                f"map revision rollback: current={self.current_revision}, received={revision}"
            )
        if revision == self.current_revision:
            if checksum != self.current_checksum:
                raise RelayProtocolError(
                    "map content conflict: same revision has a different checksum"
                )
            return "duplicate"
        self.current_revision = revision
        self.current_checksum = checksum
        return "accepted"


def _normalize_pose_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    payload = _require_mapping(payload, "pose packet")
    _require_keys(payload, "pose packet", ("pose", "twist"))
    pose = _require_mapping(payload["pose"], "pose")
    twist = _require_mapping(payload["twist"], "twist")
    _require_keys(pose, "pose", ("position", "orientation", "covariance"))
    _require_keys(twist, "twist", ("linear", "angular", "covariance"))
    return {
        "position": _normalize_xyz(pose["position"], "pose.position"),
        "orientation": _normalize_quaternion(
            pose["orientation"],
            "pose.orientation",
        ),
        "pose_covariance": _normalize_covariance(
            pose["covariance"],
            "pose",
        ),
        "linear": _normalize_xyz(twist["linear"], "twist.linear"),
        "angular": _normalize_xyz(twist["angular"], "twist.angular"),
        "twist_covariance": _normalize_covariance(
            twist["covariance"],
            "twist",
        ),
    }


def encode_pose_datagram(
    *,
    session_id: str,
    sequence: int,
    source_topic: str,
    source_stamp: Mapping[str, Any],
    frame_id: str,
    child_frame_id: str,
    pose: Mapping[str, Any],
    twist: Mapping[str, Any],
    sent_wall_time: float | None = None,
) -> bytes:
    normalized = _normalize_pose_payload({"pose": pose, "twist": twist})
    packet: dict[str, Any] = {
        "magic": POSE_MAGIC,
        "schema_version": SCHEMA_VERSION,
        "session_id": validate_session_id(session_id),
        "sequence": _nonnegative_int(sequence, "sequence"),
        "source_topic": str(source_topic or "").strip(),
        "source_stamp": normalize_stamp(source_stamp),
        "sent_wall_time": _finite_float(
            time.time() if sent_wall_time is None else sent_wall_time,
            "sent_wall_time",
        ),
        "frame_id": _validate_frame_id(frame_id, "frame_id"),
        "child_frame_id": _validate_frame_id(child_frame_id, "child_frame_id"),
        "pose": {
            "position": normalized["position"],
            "orientation": normalized["orientation"],
            "covariance": normalized["pose_covariance"],
        },
        "twist": {
            "linear": normalized["linear"],
            "angular": normalized["angular"],
            "covariance": normalized["twist_covariance"],
        },
    }
    if not packet["source_topic"].startswith("/") or len(packet["source_topic"]) > 512:
        raise RelayProtocolError("source_topic must be an absolute ROS topic")
    checksum_input = _canonical_json(packet)
    packet["datagram_crc32"] = f"{zlib.crc32(checksum_input) & 0xFFFFFFFF:08x}"
    data = _canonical_json(packet)
    if len(data) > DEFAULT_MAX_POSE_DATAGRAM_BYTES:
        raise RelayProtocolError(f"pose datagram is too large: {len(data)}")
    return data


def _decode_pose_datagram_impl(
    data: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_POSE_DATAGRAM_BYTES,
) -> dict[str, Any]:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise RelayProtocolError("pose datagram must be bytes")
    data = bytes(data)
    if not data or len(data) > int(max_bytes):
        raise RelayProtocolError(f"invalid pose datagram length: {len(data)}")
    try:
        packet = json.loads(
            data.decode("utf-8"),
            parse_constant=_reject_json_constant,
        )
    except RelayProtocolError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        RecursionError,
    ) as exc:
        raise RelayProtocolError("pose datagram is not valid UTF-8 JSON") from exc
    if not isinstance(packet, dict):
        raise RelayProtocolError("pose datagram must be a JSON object")
    _require_keys(
        packet,
        "pose datagram",
        (
            "magic",
            "schema_version",
            "session_id",
            "sequence",
            "source_topic",
            "source_stamp",
            "sent_wall_time",
            "frame_id",
            "child_frame_id",
            "pose",
            "twist",
            "datagram_crc32",
        ),
    )
    if packet.get("magic") != POSE_MAGIC or packet.get("schema_version") != SCHEMA_VERSION:
        raise RelayProtocolError("invalid pose magic or schema")
    checksum = str(packet.pop("datagram_crc32", "")).lower()
    actual_checksum = f"{zlib.crc32(_canonical_json(packet)) & 0xFFFFFFFF:08x}"
    if checksum != actual_checksum:
        raise RelayProtocolError("pose datagram CRC32 mismatch")
    packet["datagram_crc32"] = checksum
    packet["session_id"] = validate_session_id(packet.get("session_id"))
    packet["sequence"] = _nonnegative_int(packet.get("sequence"), "sequence")
    topic = str(packet.get("source_topic") or "")
    if not topic.startswith("/") or len(topic) > 512:
        raise RelayProtocolError("source_topic must be an absolute ROS topic")
    packet["source_stamp"] = normalize_stamp(packet.get("source_stamp"))
    packet["sent_wall_time"] = _finite_float(
        packet.get("sent_wall_time"),
        "sent_wall_time",
    )
    packet["frame_id"] = _validate_frame_id(packet.get("frame_id"), "frame_id")
    packet["child_frame_id"] = _validate_frame_id(
        packet.get("child_frame_id"),
        "child_frame_id",
    )
    normalized = _normalize_pose_payload(packet)
    packet["pose"] = {
        "position": normalized["position"],
        "orientation": normalized["orientation"],
        "covariance": normalized["pose_covariance"],
    }
    packet["twist"] = {
        "linear": normalized["linear"],
        "angular": normalized["angular"],
        "covariance": normalized["twist_covariance"],
    }
    return packet


def decode_pose_datagram(
    data: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_POSE_DATAGRAM_BYTES,
) -> dict[str, Any]:
    """Decode one UDP pose while normalizing all data-validation failures."""

    try:
        return _decode_pose_datagram_impl(data, max_bytes=max_bytes)
    except RelayProtocolError:
        raise
    except (TypeError, ValueError, OverflowError, KeyError, RecursionError) as exc:
        raise RelayProtocolError("invalid pose packet field type") from exc


class PoseSequenceGuard:
    """Drop duplicate/out-of-order UDP samples and lock to one session."""

    def __init__(self, expected_session_id: str | None = None):
        self.expected_session_id = (
            validate_session_id(expected_session_id) if expected_session_id else None
        )
        self.last_sequence = -1

    def accept(self, packet: Mapping[str, Any]) -> str:
        session_id = validate_session_id(packet.get("session_id"))
        if self.expected_session_id is None:
            self.expected_session_id = session_id
        elif session_id != self.expected_session_id:
            raise RelayProtocolError(
                f"pose session changed from {self.expected_session_id!r} to {session_id!r}"
            )
        sequence = _nonnegative_int(packet.get("sequence"), "sequence")
        if sequence <= self.last_sequence:
            return "stale"
        self.last_sequence = sequence
        return "accepted"


def encode_session_state(
    *,
    session_id: str,
    status_sequence: int,
    map_revision: int,
    map_content_sha256: str,
    last_pose_sequence: int | None,
    map_source_topic: str,
    global_odom_source_topic: str,
    global_frame: str,
    base_frame: str,
    published_wall_time: float | None = None,
) -> str:
    """Encode the receiver's bounded, read-only session/revision manifest."""

    checksum = str(map_content_sha256 or "").lower()
    if checksum and not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise RelayProtocolError("map_content_sha256 must be empty or a SHA-256 digest")
    map_revision_value = _nonnegative_int(map_revision, "map_revision")
    if map_revision_value == 0 and checksum:
        raise RelayProtocolError("map checksum cannot be set before revision 1")
    if map_revision_value > 0 and not checksum:
        raise RelayProtocolError("map revision requires a content checksum")
    pose_sequence_value = (
        None
        if last_pose_sequence is None
        else _nonnegative_int(last_pose_sequence, "last_pose_sequence")
    )
    topics = {
        "map_source_topic": str(map_source_topic or ""),
        "global_odom_source_topic": str(global_odom_source_topic or ""),
    }
    for name, topic in topics.items():
        if not topic.startswith("/") or len(topic) > 512:
            raise RelayProtocolError(f"{name} must be an absolute ROS topic")
    packet = {
        "schema_version": SESSION_STATE_SCHEMA,
        "session_id": validate_session_id(session_id),
        "status_sequence": _nonnegative_int(status_sequence, "status_sequence"),
        "map_revision": map_revision_value,
        "map_content_sha256": checksum,
        "last_pose_sequence": pose_sequence_value,
        **topics,
        "global_frame": _validate_frame_id(global_frame, "global_frame"),
        "base_frame": _validate_frame_id(base_frame, "base_frame"),
        "published_wall_time": _finite_float(
            time.time() if published_wall_time is None else published_wall_time,
            "published_wall_time",
        ),
    }
    encoded = _canonical_json(packet)
    if len(encoded) > DEFAULT_MAX_SESSION_STATE_BYTES:
        raise RelayProtocolError("session state exceeds its maximum encoded size")
    return encoded.decode("utf-8")


def decode_session_state(
    text: str | bytes,
    *,
    max_bytes: int = DEFAULT_MAX_SESSION_STATE_BYTES,
) -> dict[str, Any]:
    """Strict parser for `/s2_relay/session_state` consumers."""

    if isinstance(text, str):
        raw = text.encode("utf-8")
    elif isinstance(text, (bytes, bytearray, memoryview)):
        raw = bytes(text)
    else:
        raise RelayProtocolError("session state must be str or bytes")
    if not raw or len(raw) > int(max_bytes):
        raise RelayProtocolError(f"invalid session state length: {len(raw)}")
    try:
        packet = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_json_constant,
        )
    except RelayProtocolError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        RecursionError,
    ) as exc:
        raise RelayProtocolError("session state is not valid UTF-8 JSON") from exc
    packet = dict(_require_mapping(packet, "session state"))
    expected_keys = {
        "schema_version",
        "session_id",
        "status_sequence",
        "map_revision",
        "map_content_sha256",
        "last_pose_sequence",
        "map_source_topic",
        "global_odom_source_topic",
        "global_frame",
        "base_frame",
        "published_wall_time",
    }
    if set(packet) != expected_keys:
        raise RelayProtocolError(
            "session state fields differ from the frozen schema: "
            f"missing={sorted(expected_keys - set(packet))}, "
            f"extra={sorted(set(packet) - expected_keys)}"
        )
    if packet.get("schema_version") != SESSION_STATE_SCHEMA:
        raise RelayProtocolError("unsupported session state schema")
    # Re-encode through the strict validator and return the canonical form.
    canonical = encode_session_state(
        session_id=packet["session_id"],
        status_sequence=packet["status_sequence"],
        map_revision=packet["map_revision"],
        map_content_sha256=packet["map_content_sha256"],
        last_pose_sequence=packet["last_pose_sequence"],
        map_source_topic=packet["map_source_topic"],
        global_odom_source_topic=packet["global_odom_source_topic"],
        global_frame=packet["global_frame"],
        base_frame=packet["base_frame"],
        published_wall_time=packet["published_wall_time"],
    )
    return json.loads(canonical)


__all__ = [
    "DEFAULT_MAX_HEADER_BYTES",
    "DEFAULT_MAX_MAP_PAYLOAD_BYTES",
    "DEFAULT_MAX_POSE_DATAGRAM_BYTES",
    "DEFAULT_MAX_SESSION_STATE_BYTES",
    "DecodedMapPacket",
    "EncodedMapPacket",
    "MAP_ACK_MAGIC",
    "MAP_MAGIC",
    "MapRevisionGuard",
    "POSE_MAGIC",
    "PoseSequenceGuard",
    "RelayProtocolError",
    "SCHEMA_VERSION",
    "SESSION_STATE_SCHEMA",
    "decode_map_packet",
    "decode_map_parts",
    "decode_pose_datagram",
    "decode_session_state",
    "encode_framed_packet",
    "encode_map_ack",
    "encode_map_packet",
    "encode_pose_datagram",
    "encode_session_state",
    "normalize_stamp",
    "read_framed_packet",
    "split_framed_packet",
    "stamp_from_seconds",
    "validate_map_ack",
    "validate_session_id",
]
