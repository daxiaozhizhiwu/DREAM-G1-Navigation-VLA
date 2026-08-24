"""Validated incremental nvblox mesh transport and USD chunk helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import time
from typing import Any, Iterable

import numpy as np

from .frame_conventions import validate_rigid_transform


NVBLOX_MESH_SCHEMA_VERSION = "dream/nvblox-mesh-stream/v1"
BlockIndex = tuple[int, int, int]


def points_inside_oriented_volumes(
    points_m: np.ndarray, volumes: Iterable[dict[str, Any]]
) -> np.ndarray:
    """Return a mask for points inside reviewed visual-replacement volumes."""

    points = _array(points_m, (3,), "points")
    inside = np.zeros(len(points), dtype=bool)
    for raw in volumes:
        center = np.asarray(raw.get("center_xy_m"), dtype=np.float64)
        size = np.asarray(raw.get("size_xy_m"), dtype=np.float64)
        yaw = float(raw.get("yaw_rad", 0.0))
        z_min = float(raw.get("z_min_m"))
        z_max = float(raw.get("z_max_m"))
        if (
            center.shape != (2,)
            or size.shape != (2,)
            or not np.isfinite(center).all()
            or not np.isfinite(size).all()
            or np.any(size <= 0.0)
            or not np.isfinite([yaw, z_min, z_max]).all()
            or z_max <= z_min
        ):
            raise ValueError("invalid oriented mesh exclusion volume")
        delta = points[:, :2].astype(np.float64) - center.reshape((1, 2))
        cosine, sine = np.cos(yaw), np.sin(yaw)
        local_x = cosine * delta[:, 0] + sine * delta[:, 1]
        local_y = -sine * delta[:, 0] + cosine * delta[:, 1]
        inside |= (
            (np.abs(local_x) <= size[0] * 0.5)
            & (np.abs(local_y) <= size[1] * 0.5)
            & (points[:, 2] >= z_min)
            & (points[:, 2] <= z_max)
        )
    return inside


def filter_mesh_update_oriented_volumes(
    update: "NvbloxMeshUpdate", volumes: Iterable[dict[str, Any]]
) -> tuple["NvbloxMeshUpdate", int]:
    """Remove visual mesh triangles covered by replacement table assets."""

    frozen_volumes = tuple(dict(item) for item in volumes)
    if not frozen_volumes:
        return update, 0
    removed = 0
    filtered_blocks: list[MeshBlock] = []
    for block in update.blocks:
        if block.deleted or not len(block.triangles):
            filtered_blocks.append(block)
            continue
        centroids = block.vertices_m[block.triangles].mean(axis=1)
        drop = points_inside_oriented_volumes(centroids, frozen_volumes)
        removed += int(np.count_nonzero(drop))
        filtered_blocks.append(
            MeshBlock(
                index=block.index,
                vertices_m=block.vertices_m,
                triangles=block.triangles[~drop],
                normals=block.normals,
                colors_rgba=block.colors_rgba,
            )
        )
    return (
        NvbloxMeshUpdate(
            seq=update.seq,
            stamp_ns=update.stamp_ns,
            frame_id=update.frame_id,
            block_size_m=update.block_size_m,
            clear=update.clear,
            blocks=tuple(filtered_blocks),
            source=update.source,
            bridge_published_ns=update.bridge_published_ns,
            schema_version=update.schema_version,
        ),
        removed,
    )


def _array(value: Any, shape_tail: tuple[int, ...], label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.size == 0:
        return np.empty((0, *shape_tail), dtype=np.float32)
    result = result.reshape((-1, *shape_tail))
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} contains non-finite values")
    return np.ascontiguousarray(result)


def _triangles(value: Any, vertex_count: int) -> np.ndarray:
    result = np.asarray(value, dtype=np.int32)
    if result.size == 0:
        return np.empty((0, 3), dtype=np.int32)
    if result.size % 3:
        raise ValueError("triangle index count must be divisible by three")
    result = np.ascontiguousarray(result.reshape((-1, 3)))
    if np.min(result) < 0 or np.max(result) >= vertex_count:
        raise ValueError("triangle index is outside the vertex array")
    return result


@dataclass(frozen=True)
class MeshBlock:
    index: BlockIndex
    vertices_m: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    colors_rgba: np.ndarray

    def __post_init__(self) -> None:
        index = tuple(int(v) for v in self.index)
        if len(index) != 3:
            raise ValueError("mesh block index must contain x/y/z")
        vertices = _array(self.vertices_m, (3,), "vertices")
        triangles = _triangles(self.triangles, len(vertices))
        normals = _array(self.normals, (3,), "normals")
        colors = _array(self.colors_rgba, (4,), "colors")
        if len(normals) not in {0, len(vertices)}:
            raise ValueError("normals must be empty or match the vertex count")
        if len(colors) not in {0, len(vertices)}:
            raise ValueError("colors must be empty or match the vertex count")
        if len(colors) and (np.min(colors) < 0.0 or np.max(colors) > 1.0):
            raise ValueError("colors must be normalized RGBA values")
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "vertices_m", vertices)
        object.__setattr__(self, "triangles", triangles)
        object.__setattr__(self, "normals", normals)
        object.__setattr__(self, "colors_rgba", colors)

    @property
    def deleted(self) -> bool:
        return len(self.vertices_m) == 0


@dataclass(frozen=True)
class NvbloxMeshUpdate:
    seq: int
    stamp_ns: int
    frame_id: str
    block_size_m: float
    clear: bool
    blocks: tuple[MeshBlock, ...]
    source: str
    bridge_published_ns: int | None = None
    schema_version: str = NVBLOX_MESH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.seq < 0 or self.stamp_ns < 0:
            raise ValueError("mesh seq and stamp_ns must be non-negative")
        if self.bridge_published_ns is not None and self.bridge_published_ns < 0:
            raise ValueError("bridge_published_ns must be null or non-negative")
        if not self.frame_id:
            raise ValueError("mesh frame_id is required")
        if not np.isfinite(self.block_size_m) or self.block_size_m <= 0.0:
            raise ValueError("mesh block_size_m must be positive")
        indices = [block.index for block in self.blocks]
        if len(indices) != len(set(indices)):
            raise ValueError("mesh update contains duplicate block indices")


class MeshChunkStore:
    """Apply nvblox's clear/update/empty-block deletion semantics."""

    def __init__(self) -> None:
        self.blocks: dict[BlockIndex, MeshBlock] = {}
        self.last_seq: int | None = None
        self.sequence_gaps = 0

    def apply(self, update: NvbloxMeshUpdate) -> dict[str, int]:
        if self.last_seq is not None and update.seq != self.last_seq + 1:
            self.sequence_gaps += 1
        self.last_seq = update.seq
        removed = 0
        if update.clear:
            removed += len(self.blocks)
            self.blocks.clear()
        changed = 0
        for block in update.blocks:
            if block.deleted:
                removed += int(self.blocks.pop(block.index, None) is not None)
            else:
                self.blocks[block.index] = block
                changed += 1
        return {"changed": changed, "removed": removed, "current": len(self.blocks)}

    def snapshot(self, update: NvbloxMeshUpdate, *, seq: int | None = None) -> NvbloxMeshUpdate:
        return NvbloxMeshUpdate(
            seq=update.seq if seq is None else int(seq),
            stamp_ns=update.stamp_ns,
            frame_id=update.frame_id,
            block_size_m=update.block_size_m,
            clear=True,
            blocks=tuple(self.blocks[index] for index in sorted(self.blocks)),
            source=update.source,
        )

    def summary(self) -> dict[str, int]:
        return {
            "blocks": len(self.blocks),
            "vertices": sum(len(block.vertices_m) for block in self.blocks.values()),
            "triangles": sum(len(block.triangles) for block in self.blocks.values()),
            "sequence_gaps": self.sequence_gaps,
        }


def mesh_block_fingerprint(block: MeshBlock) -> bytes:
    """Return a stable content digest used to avoid redundant USD authoring."""

    digest = hashlib.blake2b(digest_size=16)
    for value in (
        block.vertices_m,
        block.triangles,
        block.normals,
        block.colors_rgba,
    ):
        array = np.ascontiguousarray(value)
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.digest()


@dataclass(frozen=True)
class MeshBlockDiff:
    """A transactional change plan for one mesh update."""

    changed: tuple[MeshBlock, ...]
    deleted: tuple[BlockIndex, ...]
    skipped_identical: int
    fingerprints_after: dict[BlockIndex, bytes]


class MeshBlockChangeTracker:
    """Track block content so full snapshots do not rebuild an unchanged stage."""

    def __init__(self) -> None:
        self._fingerprints: dict[BlockIndex, bytes] = {}

    def plan(self, update: NvbloxMeshUpdate) -> MeshBlockDiff:
        after = {} if update.clear else dict(self._fingerprints)
        deleted: set[BlockIndex] = set(self._fingerprints) if update.clear else set()
        changed: list[MeshBlock] = []
        skipped_identical = 0
        for block in update.blocks:
            if block.deleted:
                if block.index in after:
                    deleted.add(block.index)
                    after.pop(block.index, None)
                continue
            fingerprint = mesh_block_fingerprint(block)
            if self._fingerprints.get(block.index) == fingerprint:
                skipped_identical += 1
            else:
                changed.append(block)
            after[block.index] = fingerprint
            deleted.discard(block.index)
        return MeshBlockDiff(
            changed=tuple(changed),
            deleted=tuple(sorted(deleted)),
            skipped_identical=skipped_identical,
            fingerprints_after=after,
        )

    def commit(self, diff: MeshBlockDiff) -> None:
        self._fingerprints = dict(diff.fingerprints_after)

    def clear(self) -> None:
        self._fingerprints.clear()


def chunk_incremental_mesh_update(
    update: NvbloxMeshUpdate, maximum_blocks: int
) -> tuple[NvbloxMeshUpdate, ...]:
    """Bound incremental message size while preserving ordered transport sequences.

    Clear/full snapshots stay atomic because splitting their replacement semantics
    would expose subscribers to an incomplete map. Empty updates are also retained
    so the transport sequence remains observable.
    """

    if maximum_blocks < 1:
        raise ValueError("maximum_blocks must be positive")
    if update.clear or len(update.blocks) <= maximum_blocks:
        return (update,)
    chunks = []
    for offset, start in enumerate(range(0, len(update.blocks), maximum_blocks)):
        chunks.append(
            NvbloxMeshUpdate(
                seq=update.seq + offset,
                stamp_ns=update.stamp_ns,
                frame_id=update.frame_id,
                block_size_m=update.block_size_m,
                clear=False,
                blocks=update.blocks[start : start + maximum_blocks],
                source=update.source,
                schema_version=update.schema_version,
            )
        )
    return tuple(chunks)


def encode_mesh_update(update: NvbloxMeshUpdate) -> tuple[bytes, bytes]:
    arrays: dict[str, np.ndarray] = {}
    descriptors = []
    for number, block in enumerate(update.blocks):
        prefix = f"b{number}"
        arrays[f"{prefix}_v"] = block.vertices_m
        arrays[f"{prefix}_t"] = block.triangles
        arrays[f"{prefix}_n"] = block.normals
        arrays[f"{prefix}_c"] = block.colors_rgba
        descriptors.append({"index": list(block.index), "prefix": prefix})
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    header = {
        "schema_version": update.schema_version,
        "seq": update.seq,
        "stamp_ns": update.stamp_ns,
        "frame_id": update.frame_id,
        "block_size_m": update.block_size_m,
        "clear": update.clear,
        "source": update.source,
        # The bridge and OmniGibson run on the same host (the bridge may be in
        # a container that shares the host clock), so this measures queue and
        # decode/apply delay without depending on G1 clock synchronization.
        "bridge_published_ns": time.time_ns(),
        "blocks": descriptors,
    }
    return (
        json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"),
        buffer.getvalue(),
    )


def decode_mesh_update(
    frames: Iterable[bytes],
    *,
    maximum_blocks: int = 100_000,
    maximum_vertices: int = 10_000_000,
) -> NvbloxMeshUpdate:
    parts = tuple(frames)
    if len(parts) != 2:
        raise ValueError("nvblox mesh transport requires header and NPZ frames")
    header = json.loads(parts[0].decode("utf-8"))
    if header.get("schema_version") != NVBLOX_MESH_SCHEMA_VERSION:
        raise ValueError("unsupported nvblox mesh stream schema")
    descriptors = header.get("blocks")
    if not isinstance(descriptors, list) or len(descriptors) > maximum_blocks:
        raise ValueError("invalid or excessive nvblox mesh block count")
    blocks: list[MeshBlock] = []
    total_vertices = 0
    with np.load(BytesIO(parts[1]), allow_pickle=False) as arrays:
        for descriptor in descriptors:
            prefix = str(descriptor["prefix"])
            block = MeshBlock(
                index=tuple(descriptor["index"]),
                vertices_m=arrays[f"{prefix}_v"],
                triangles=arrays[f"{prefix}_t"],
                normals=arrays[f"{prefix}_n"],
                colors_rgba=arrays[f"{prefix}_c"],
            )
            total_vertices += len(block.vertices_m)
            if total_vertices > maximum_vertices:
                raise ValueError("nvblox mesh update exceeds the vertex limit")
            blocks.append(block)
    return NvbloxMeshUpdate(
        seq=int(header["seq"]),
        stamp_ns=int(header["stamp_ns"]),
        frame_id=str(header["frame_id"]),
        block_size_m=float(header["block_size_m"]),
        clear=bool(header["clear"]),
        blocks=tuple(blocks),
        source=str(header.get("source") or "unspecified"),
        bridge_published_ns=(
            None
            if header.get("bridge_published_ns") is None
            else int(header["bridge_published_ns"])
        ),
    )


def block_prim_name(index: BlockIndex) -> str:
    def component(value: int) -> str:
        return f"m{abs(value)}" if value < 0 else f"p{value}"

    return "block_" + "_".join(component(value) for value in index)


def transform_vertices(points_m: np.ndarray, sim_T_map: np.ndarray) -> np.ndarray:
    transform = validate_rigid_transform(sim_T_map, "sim_T_map")
    points = _array(points_m, (3,), "vertices")
    return np.ascontiguousarray(
        points @ transform[:3, :3].T + transform[:3, 3], dtype=np.float32
    )


def transform_normals(normals: np.ndarray, sim_T_map: np.ndarray) -> np.ndarray:
    transform = validate_rigid_transform(sim_T_map, "sim_T_map")
    values = _array(normals, (3,), "normals")
    if not len(values):
        return values
    result = values @ transform[:3, :3].T
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    result = result / np.maximum(norms, 1.0e-12)
    return np.ascontiguousarray(result, dtype=np.float32)


class UsdMeshChunkRenderer:
    """Update only changed nvblox blocks as visual-only UsdGeom.Mesh prims."""

    def __init__(self, root_path: str = "/World/NvbloxReconstruction") -> None:
        self.root_path = root_path.rstrip("/")
        self.store = MeshChunkStore()
        self.change_tracker = MeshBlockChangeTracker()
        self._sim_transform: np.ndarray | None = None
        self._attribute_cache: dict[str, dict[str, Any]] = {}

    def apply(self, stage: Any, update: NvbloxMeshUpdate, sim_T_map: np.ndarray) -> dict[str, int]:
        from pxr import Sdf, UsdGeom, Vt

        if update.frame_id != "map":
            raise ValueError(f"nvblox USD bridge requires frame_id='map', got {update.frame_id!r}")
        transform = validate_rigid_transform(sim_T_map, "sim_T_map")
        if self._sim_transform is None or not np.array_equal(transform, self._sim_transform):
            # A calibration change affects every transformed vertex even when the
            # nvblox block payload itself is unchanged.
            self.change_tracker.clear()
            self._sim_transform = transform.copy()
        diff = self.change_tracker.plan(update)
        UsdGeom.Xform.Define(stage, self.root_path)
        applied = 0
        deleted = 0
        for index in diff.deleted:
            path = f"{self.root_path}/{block_prim_name(index)}"
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)
                deleted += 1
            self._attribute_cache.pop(path, None)
        for block in diff.changed:
            path = f"{self.root_path}/{block_prim_name(block.index)}"
            vertices = transform_vertices(block.vertices_m, sim_T_map)
            normals = transform_normals(block.normals, sim_T_map)
            cached = self._attribute_cache.get(path)
            if cached is None or not stage.GetPrimAtPath(path).IsValid():
                mesh = UsdGeom.Mesh.Define(stage, path)
                color_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                    "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
                )
                opacity_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                    "displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
                )
                mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                mesh.GetOrientationAttr().Set(UsdGeom.Tokens.rightHanded)
                prim = mesh.GetPrim()
                prim.SetDocumentation(
                    "DREAM nvblox reconstruction: visual only; collision disabled"
                )
                prim.CreateAttribute(
                    "dream:collisionEnabled", Sdf.ValueTypeNames.Bool
                ).Set(False)
                cached = {
                    "points": mesh.GetPointsAttr(),
                    "face_counts": mesh.GetFaceVertexCountsAttr(),
                    "face_indices": mesh.GetFaceVertexIndicesAttr(),
                    "normals": mesh.GetNormalsAttr(),
                    "colors": color_primvar.GetAttr(),
                    "opacity": opacity_primvar.GetAttr(),
                    "extent": mesh.GetExtentAttr(),
                }
                self._attribute_cache[path] = cached
            cached["points"].Set(Vt.Vec3fArray.FromNumpy(vertices))
            cached["face_counts"].Set(Vt.IntArray([3] * len(block.triangles)))
            cached["face_indices"].Set(
                Vt.IntArray.FromNumpy(np.ascontiguousarray(block.triangles.reshape(-1), dtype=np.int32))
            )
            if len(normals):
                cached["normals"].Set(Vt.Vec3fArray.FromNumpy(normals))
            else:
                cached["normals"].Clear()
            colors = block.colors_rgba
            if len(colors):
                cached["colors"].Set(
                    Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors[:, :3]))
                )
                cached["opacity"].Set(
                    Vt.FloatArray.FromNumpy(np.ascontiguousarray(colors[:, 3]))
                )
            else:
                cached["colors"].Clear()
                cached["opacity"].Clear()
            if len(vertices):
                extent = np.stack((vertices.min(axis=0), vertices.max(axis=0))).astype(np.float32)
                cached["extent"].Set(Vt.Vec3fArray.FromNumpy(extent))
            applied += 1
        store_result = self.store.apply(update)
        self.change_tracker.commit(diff)
        summary = self.store.summary()
        return {
            "applied": applied,
            "deleted": deleted,
            "skipped_identical": diff.skipped_identical,
            "received_blocks": len(update.blocks),
            "current": store_result["current"],
            "vertices": summary["vertices"],
            "triangles": summary["triangles"],
        }


__all__ = [
    "BlockIndex",
    "MeshBlock",
    "MeshBlockChangeTracker",
    "MeshBlockDiff",
    "MeshChunkStore",
    "NVBLOX_MESH_SCHEMA_VERSION",
    "NvbloxMeshUpdate",
    "UsdMeshChunkRenderer",
    "block_prim_name",
    "chunk_incremental_mesh_update",
    "decode_mesh_update",
    "encode_mesh_update",
    "filter_mesh_update_oriented_volumes",
    "mesh_block_fingerprint",
    "points_inside_oriented_volumes",
    "transform_normals",
    "transform_vertices",
]
