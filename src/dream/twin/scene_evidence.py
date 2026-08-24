"""Static and incremental point-cloud evidence for the simulator twin.

The point cloud is deliberately treated as *evidence*, not as a physics mesh.
Only explicit semantic assets (for example the table and Coke cans) own
collision geometry.  This keeps a pre-built LiDAR map useful for localization
and visual context without freezing every scanned movable object into PhysX.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCENE_EVIDENCE_STREAM_SCHEMA_VERSION = "dream/scene-evidence-stream/v1"
_STREAM_PREFIX = struct.Struct("<Q")


@dataclass(frozen=True)
class PointCloudEvidence:
    points_m: np.ndarray
    colors_rgb: np.ndarray
    source_path: str
    source_sha256: str
    source_point_count: int
    filtered_point_count: int
    voxel_size_m: float

    def __post_init__(self) -> None:
        points = np.asarray(self.points_m, dtype=np.float32)
        colors = np.asarray(self.colors_rgb, dtype=np.uint8)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points_m must be an Nx3 array")
        if colors.shape != points.shape:
            raise ValueError("colors_rgb must match points_m")
        if not np.all(np.isfinite(points)):
            raise ValueError("points_m must be finite")
        if self.source_point_count < len(points) or self.filtered_point_count < len(points):
            raise ValueError("point counts cannot be smaller than the retained cloud")
        object.__setattr__(self, "points_m", np.ascontiguousarray(points))
        object.__setattr__(self, "colors_rgb", np.ascontiguousarray(colors))

    def summary(self) -> dict[str, Any]:
        bounds = (
            None
            if len(self.points_m) == 0
            else {
                "minimum_m": self.points_m.min(axis=0).astype(float).tolist(),
                "maximum_m": self.points_m.max(axis=0).astype(float).tolist(),
            }
        )
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "source_point_count": int(self.source_point_count),
            "filtered_point_count": int(self.filtered_point_count),
            "render_point_count": int(len(self.points_m)),
            "voxel_size_m": float(self.voxel_size_m),
            "bounds": bounds,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pcd_scalar_dtype(type_name: str, size: int) -> np.dtype:
    mapping = {
        ("F", 4): np.dtype("<f4"),
        ("F", 8): np.dtype("<f8"),
        ("I", 1): np.dtype("i1"),
        ("I", 2): np.dtype("<i2"),
        ("I", 4): np.dtype("<i4"),
        ("I", 8): np.dtype("<i8"),
        ("U", 1): np.dtype("u1"),
        ("U", 2): np.dtype("<u2"),
        ("U", 4): np.dtype("<u4"),
        ("U", 8): np.dtype("<u8"),
    }
    try:
        return mapping[(type_name.upper(), int(size))]
    except KeyError as exc:
        raise ValueError(f"unsupported PCD scalar TYPE/SIZE: {type_name}/{size}") from exc


def _read_pcd(path: Path) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Read XYZ and optional RGB/intensity from an ASCII or binary PCD."""

    header: dict[str, list[str]] = {}
    with path.open("rb") as stream:
        while True:
            raw_line = stream.readline()
            if not raw_line:
                raise ValueError(f"PCD has no DATA line: {path}")
            line = raw_line.decode("ascii", errors="strict").strip()
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                payload_offset = stream.tell()
                break

    fields = header.get("FIELDS") or header.get("FIELD")
    if not fields or not {"x", "y", "z"}.issubset(fields):
        raise ValueError("PCD must contain x, y, and z fields")
    sizes = [int(value) for value in header.get("SIZE", [])]
    types = header.get("TYPE", [])
    counts = [int(value) for value in header.get("COUNT", ["1"] * len(fields))]
    if not (len(fields) == len(sizes) == len(types) == len(counts)):
        raise ValueError("PCD FIELDS/SIZE/TYPE/COUNT lengths differ")
    points_declared = int((header.get("POINTS") or ["0"])[0])
    if points_declared <= 0:
        width = int((header.get("WIDTH") or ["0"])[0])
        height = int((header.get("HEIGHT") or ["1"])[0])
        points_declared = width * height
    dtype_fields: list[tuple[Any, ...]] = []
    for name, size, type_name, count in zip(fields, sizes, types, counts, strict=True):
        scalar = _pcd_scalar_dtype(type_name, size)
        dtype_fields.append((name, scalar) if count == 1 else (name, scalar, (count,)))
    dtype = np.dtype(dtype_fields)
    data_kind = (header.get("DATA") or [""])[0].lower()
    if data_kind == "binary":
        with path.open("rb") as stream:
            stream.seek(payload_offset)
            records = np.fromfile(stream, dtype=dtype, count=points_declared)
    elif data_kind == "ascii":
        flat_count = int(sum(counts))
        with path.open("rb") as stream:
            stream.seek(payload_offset)
            matrix = np.loadtxt(stream, dtype=np.float64)
        matrix = np.atleast_2d(matrix)
        if matrix.shape[1] != flat_count:
            raise ValueError("ASCII PCD payload width does not match header")
        records = np.empty(matrix.shape[0], dtype=dtype)
        offset = 0
        for name, count in zip(fields, counts, strict=True):
            records[name] = matrix[:, offset] if count == 1 else matrix[:, offset : offset + count]
            offset += count
    elif data_kind == "binary_compressed":
        raise ValueError("binary_compressed PCD is not supported; export binary or ASCII PCD")
    else:
        raise ValueError(f"unsupported PCD DATA encoding: {data_kind!r}")
    if len(records) != points_declared:
        raise ValueError(f"PCD declared {points_declared} points but contains {len(records)}")

    xyz = np.column_stack([records[axis].astype(np.float32) for axis in ("x", "y", "z")])
    colors: np.ndarray | None = None
    if all(channel in records.dtype.names for channel in ("r", "g", "b")):
        colors = np.column_stack([records[channel] for channel in ("r", "g", "b")]).astype(np.uint8)
    elif "rgb" in records.dtype.names or "rgba" in records.dtype.names:
        name = "rgb" if "rgb" in records.dtype.names else "rgba"
        packed = np.ascontiguousarray(records[name]).view(np.uint32).reshape(-1)
        colors = np.column_stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255]).astype(np.uint8)
    elif "intensity" in records.dtype.names:
        intensity = np.asarray(records["intensity"], dtype=np.float32).reshape(-1)
        finite = np.isfinite(intensity)
        if finite.any():
            low, high = np.percentile(intensity[finite], [2.0, 98.0])
            normalized = np.clip((intensity - low) / max(float(high - low), 1.0e-6), 0.0, 1.0)
            colors = _turbo_like_colors(normalized)
    return xyz, colors, points_declared


def _turbo_like_colors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    red = np.clip(1.7 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.7 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.7 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.rint(np.column_stack((red, green, blue)) * 255.0).astype(np.uint8)


def height_colors(points_m: np.ndarray) -> np.ndarray:
    points = np.asarray(points_m, dtype=np.float32)
    if len(points) == 0:
        return np.empty((0, 3), dtype=np.uint8)
    low, high = np.percentile(points[:, 2], [2.0, 98.0])
    normalized = np.clip((points[:, 2] - low) / max(float(high - low), 1.0e-6), 0.0, 1.0)
    return _turbo_like_colors(normalized)


def transform_cloud(points_m: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points_m, dtype=np.float64)
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("transform must be a finite 4x4 matrix")
    return ((matrix[:3, :3] @ points.T).T + matrix[:3, 3]).astype(np.float32)


def voxel_downsample_indices(points_m: np.ndarray, voxel_size_m: float) -> np.ndarray:
    points = np.asarray(points_m, dtype=np.float64)
    if voxel_size_m <= 0.0 or not np.isfinite(voxel_size_m):
        return np.arange(len(points), dtype=np.int64)
    keys = np.floor(points / float(voxel_size_m)).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(first.astype(np.int64))


def load_point_cloud_evidence(
    path: str | Path,
    *,
    voxel_size_m: float = 0.08,
    maximum_points: int = 250_000,
    minimum_xyz_m: Sequence[float] | None = None,
    maximum_xyz_m: Sequence[float] | None = None,
    transform: np.ndarray | None = None,
    z_offset_m: float = 0.0,
) -> PointCloudEvidence:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if maximum_points < 1:
        raise ValueError("maximum_points must be positive")
    if source.suffix.lower() == ".pcd":
        points, colors, source_count = _read_pcd(source)
    elif source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as payload:
            points = np.asarray(payload["points_m"], dtype=np.float32)
            colors = np.asarray(payload["colors_rgb"], dtype=np.uint8) if "colors_rgb" in payload else None
            source_count = int(payload["source_point_count"]) if "source_point_count" in payload else len(points)
    else:
        raise ValueError("scene evidence must be .pcd or .npz")
    mask = np.all(np.isfinite(points), axis=1)
    if minimum_xyz_m is not None:
        minimum = np.asarray(minimum_xyz_m, dtype=np.float32)
        if minimum.shape != (3,):
            raise ValueError("minimum_xyz_m must contain x, y, z")
        mask &= np.all(points >= minimum, axis=1)
    if maximum_xyz_m is not None:
        maximum = np.asarray(maximum_xyz_m, dtype=np.float32)
        if maximum.shape != (3,):
            raise ValueError("maximum_xyz_m must contain x, y, z")
        mask &= np.all(points <= maximum, axis=1)
    points = points[mask]
    if colors is not None:
        colors = colors[mask]
    filtered_count = len(points)
    indices = voxel_downsample_indices(points, voxel_size_m)
    points = points[indices]
    if colors is not None:
        colors = colors[indices]
    if len(points) > maximum_points:
        # Deterministic spatially distributed cap after voxelization.
        selected = np.linspace(0, len(points) - 1, maximum_points, dtype=np.int64)
        points = points[selected]
        if colors is not None:
            colors = colors[selected]
    if transform is not None:
        points = transform_cloud(points, transform)
    if z_offset_m:
        points = points.copy()
        points[:, 2] += float(z_offset_m)
    if colors is None:
        colors = height_colors(points)
    return PointCloudEvidence(
        points_m=points,
        colors_rgb=colors,
        source_path=str(source),
        source_sha256=_sha256(source),
        source_point_count=source_count,
        filtered_point_count=filtered_count,
        voxel_size_m=float(voxel_size_m),
    )


def encode_scene_evidence(
    points_m: np.ndarray,
    colors_rgb: np.ndarray | None,
    metadata: Mapping[str, Any],
) -> bytes:
    """Encode one conflatable ZMQ frame (JSON metadata + uncompressed NPZ arrays)."""

    points = np.asarray(points_m, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("points_m must be a finite Nx3 array")
    colors = height_colors(points) if colors_rgb is None else np.asarray(colors_rgb, dtype=np.uint8)
    if colors.shape != points.shape:
        raise ValueError("colors_rgb must match points_m")
    header = dict(metadata)
    header.update(
        {
            "schema_version": SCENE_EVIDENCE_STREAM_SCHEMA_VERSION,
            "point_count": int(len(points)),
        }
    )
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    arrays = io.BytesIO()
    np.savez(arrays, points_m=points, colors_rgb=colors)
    return _STREAM_PREFIX.pack(len(header_bytes)) + header_bytes + arrays.getvalue()


def decode_scene_evidence(payload: bytes) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    if len(payload) < _STREAM_PREFIX.size:
        raise ValueError("scene evidence frame is truncated")
    (header_size,) = _STREAM_PREFIX.unpack_from(payload)
    header_end = _STREAM_PREFIX.size + header_size
    if header_end > len(payload):
        raise ValueError("scene evidence header is truncated")
    header = json.loads(payload[_STREAM_PREFIX.size : header_end].decode("utf-8"))
    if header.get("schema_version") != SCENE_EVIDENCE_STREAM_SCHEMA_VERSION:
        raise ValueError(f"unsupported scene evidence schema: {header.get('schema_version')}")
    with np.load(io.BytesIO(payload[header_end:]), allow_pickle=False) as arrays:
        points = np.asarray(arrays["points_m"], dtype=np.float32)
        colors = np.asarray(arrays["colors_rgb"], dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError("scene evidence arrays must be matching Nx3 data")
    if int(header.get("point_count", -1)) != len(points):
        raise ValueError("scene evidence point_count does not match payload")
    return header, np.ascontiguousarray(points), np.ascontiguousarray(colors)


__all__ = [
    "PointCloudEvidence",
    "SCENE_EVIDENCE_STREAM_SCHEMA_VERSION",
    "decode_scene_evidence",
    "encode_scene_evidence",
    "height_colors",
    "load_point_cloud_evidence",
    "transform_cloud",
    "voxel_downsample_indices",
]
