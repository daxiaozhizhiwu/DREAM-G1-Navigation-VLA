"""Strict scene-snapshot contract and PBD scene-graph proxy exporter.

The snapshot deliberately distinguishes observed proxy geometry from a real USD
asset.  It is suitable for initializing a simulator shadow, but is not evidence
that a metrically registered Mesh/USD asset exists.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .schemas import TrackingState, normalized_quaternion_xyzw


SCENE_TWIN_SNAPSHOT_SCHEMA_VERSION = "dream/scene-twin-snapshot/v1"
PROXY_GEOMETRY_SCHEMA_VERSION = "dream/proxy-geometry/v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SLUG = re.compile(r"[^a-z0-9_.-]+")


def _safe_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{name} must be a safe non-empty identifier")
    return value


def _slug(value: Any, fallback: str = "unknown") -> str:
    text = str(value or "").strip().lower()
    text = _SLUG.sub("_", text).strip("_.-")
    return (text or fallback)[:128]


def _finite_tuple(value: Sequence[float], length: int, name: str) -> tuple[float, ...]:
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain {length} finite values") from exc
    if len(result) != length or not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must contain {length} finite values")
    return result


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


@dataclass(frozen=True)
class ProxyGeometry:
    """Metric primitive inferred from a point-cloud bounding box."""

    kind: str
    size_m: tuple[float, float, float]
    source: str
    metric_status: str = "observed_proxy_not_asset"
    schema_version: str = PROXY_GEOMETRY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PROXY_GEOMETRY_SCHEMA_VERSION:
            raise ValueError(f"unsupported proxy schema: {self.schema_version}")
        if self.kind not in {"box", "cylinder"}:
            raise ValueError("proxy kind must be box or cylinder")
        size = _finite_tuple(self.size_m, 3, "size_m")
        if any(component <= 0.0 for component in size):
            raise ValueError("size_m entries must be positive")
        object.__setattr__(self, "size_m", size)
        object.__setattr__(self, "source", _safe_id(self.source, "proxy source"))
        if self.metric_status != "observed_proxy_not_asset":
            raise ValueError("proxy metric_status must remain observed_proxy_not_asset")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "size_m": list(self.size_m),
            "source": self.source,
            "metric_status": self.metric_status,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProxyGeometry":
        return cls(
            schema_version=str(value.get("schema_version", PROXY_GEOMETRY_SCHEMA_VERSION)),
            kind=str(value["kind"]),
            size_m=value["size_m"],
            source=str(value["source"]),
            metric_status=str(value.get("metric_status", "observed_proxy_not_asset")),
        )


@dataclass(frozen=True)
class SceneTwinObject:
    object_id: str
    semantic_class: str
    asset_id: str
    parent_id: str | None
    parent_relation: str | None
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    proxy: ProxyGeometry
    mobility: str
    tracking_state: TrackingState
    quality: float
    source: str
    identity_source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "object_id", _safe_id(self.object_id, "object_id"))
        object.__setattr__(
            self, "semantic_class", _safe_id(self.semantic_class, "semantic_class")
        )
        object.__setattr__(self, "asset_id", _safe_id(self.asset_id, "asset_id"))
        if self.parent_id is not None:
            object.__setattr__(self, "parent_id", _safe_id(self.parent_id, "parent_id"))
        if self.parent_relation is not None:
            object.__setattr__(
                self,
                "parent_relation",
                _safe_id(self.parent_relation, "parent_relation"),
            )
        object.__setattr__(
            self, "position_m", _finite_tuple(self.position_m, 3, "position_m")
        )
        object.__setattr__(
            self,
            "quaternion_xyzw",
            normalized_quaternion_xyzw(self.quaternion_xyzw),
        )
        if not isinstance(self.proxy, ProxyGeometry):
            raise ValueError("proxy must be ProxyGeometry")
        if self.mobility not in {
            "static_structure",
            "movable_obstacle",
            "active_object",
            "unknown",
        }:
            raise ValueError(f"unsupported mobility: {self.mobility}")
        object.__setattr__(self, "tracking_state", TrackingState(self.tracking_state))
        quality = float(self.quality)
        if not math.isfinite(quality) or not 0.0 <= quality <= 1.0:
            raise ValueError("quality must be finite and within [0, 1]")
        object.__setattr__(self, "quality", quality)
        object.__setattr__(self, "source", _safe_id(self.source, "source"))
        object.__setattr__(
            self,
            "identity_source",
            _safe_id(self.identity_source, "identity_source"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "semantic_class": self.semantic_class,
            "asset_id": self.asset_id,
            "parent_id": self.parent_id,
            "parent_relation": self.parent_relation,
            "position_m": list(self.position_m),
            "quaternion_xyzw": list(self.quaternion_xyzw),
            "proxy": self.proxy.to_dict(),
            "mobility": self.mobility,
            "tracking_state": self.tracking_state.value,
            "quality": self.quality,
            "source": self.source,
            "identity_source": self.identity_source,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SceneTwinObject":
        return cls(
            object_id=str(value["object_id"]),
            semantic_class=str(value["semantic_class"]),
            asset_id=str(value["asset_id"]),
            parent_id=value.get("parent_id"),
            parent_relation=value.get("parent_relation"),
            position_m=value["position_m"],
            quaternion_xyzw=value["quaternion_xyzw"],
            proxy=ProxyGeometry.from_dict(value["proxy"]),
            mobility=str(value["mobility"]),
            tracking_state=TrackingState(value["tracking_state"]),
            quality=value["quality"],
            source=str(value["source"]),
            identity_source=str(value["identity_source"]),
        )


@dataclass(frozen=True)
class SceneTwinSnapshot:
    snapshot_id: str
    seq: int
    stamp_ns: int
    frame_id: str
    graph_id: str
    root_id: str
    source_graph: str
    source_graph_sha256: str
    objects: tuple[SceneTwinObject, ...]
    exclusions: tuple[Mapping[str, str], ...] = field(default_factory=tuple)
    scripted_demo: bool = False
    schema_version: str = SCENE_TWIN_SNAPSHOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCENE_TWIN_SNAPSHOT_SCHEMA_VERSION:
            raise ValueError(f"unsupported scene snapshot schema: {self.schema_version}")
        object.__setattr__(self, "snapshot_id", _safe_id(self.snapshot_id, "snapshot_id"))
        object.__setattr__(self, "seq", _non_negative_int(self.seq, "seq"))
        object.__setattr__(self, "stamp_ns", _non_negative_int(self.stamp_ns, "stamp_ns"))
        object.__setattr__(self, "frame_id", _safe_id(self.frame_id, "frame_id"))
        object.__setattr__(self, "graph_id", _safe_id(self.graph_id, "graph_id"))
        object.__setattr__(self, "root_id", _safe_id(self.root_id, "root_id"))
        if not isinstance(self.source_graph, str) or not self.source_graph:
            raise ValueError("source_graph must be a non-empty string")
        if not re.fullmatch(r"[0-9a-f]{64}", self.source_graph_sha256):
            raise ValueError("source_graph_sha256 must be a lowercase SHA-256 digest")
        if self.scripted_demo:
            raise ValueError("scripted demo graphs are forbidden in scene twin snapshots")
        if not all(isinstance(item, SceneTwinObject) for item in self.objects):
            raise ValueError("objects must contain SceneTwinObject entries")
        ordered = tuple(sorted(self.objects, key=lambda item: item.object_id))
        ids = [item.object_id for item in ordered]
        if len(ids) != len(set(ids)):
            raise ValueError("object_id values must be unique within a snapshot")
        valid_parents = set(ids) | {self.root_id}
        for item in ordered:
            if item.parent_id is not None and item.parent_id not in valid_parents:
                raise ValueError(
                    f"object {item.object_id} references missing parent {item.parent_id}"
                )
        object.__setattr__(self, "objects", ordered)
        normalized_exclusions: list[Mapping[str, str]] = []
        for exclusion in self.exclusions:
            if not isinstance(exclusion, Mapping):
                raise ValueError("exclusions must contain mappings")
            normalized_exclusions.append(
                {str(key): str(value) for key, value in sorted(exclusion.items())}
            )
        object.__setattr__(self, "exclusions", tuple(normalized_exclusions))

    def object_map(self) -> dict[str, SceneTwinObject]:
        return {item.object_id: item for item in self.objects}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "seq": self.seq,
            "stamp_ns": self.stamp_ns,
            "frame_id": self.frame_id,
            "graph_id": self.graph_id,
            "root_id": self.root_id,
            "source_graph": self.source_graph,
            "source_graph_sha256": self.source_graph_sha256,
            "scripted_demo": self.scripted_demo,
            "objects": [item.to_dict() for item in self.objects],
            "exclusions": [dict(item) for item in self.exclusions],
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, sort_keys=True, separators=None if indent else (",", ":")
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SceneTwinSnapshot":
        return cls(
            schema_version=str(
                value.get("schema_version", SCENE_TWIN_SNAPSHOT_SCHEMA_VERSION)
            ),
            snapshot_id=str(value["snapshot_id"]),
            seq=value["seq"],
            stamp_ns=value["stamp_ns"],
            frame_id=str(value["frame_id"]),
            graph_id=str(value["graph_id"]),
            root_id=str(value["root_id"]),
            source_graph=str(value["source_graph"]),
            source_graph_sha256=str(value["source_graph_sha256"]),
            objects=tuple(SceneTwinObject.from_dict(item) for item in value["objects"]),
            exclusions=tuple(value.get("exclusions", ())),
            scripted_demo=bool(value.get("scripted_demo", False)),
        )

    @classmethod
    def load(cls, path: Path) -> "SceneTwinSnapshot":
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, Mapping):
            raise ValueError("scene snapshot root must be an object")
        return cls.from_dict(value)


def _graph_has_scripted_fixture(graph: Mapping[str, Any]) -> str | None:
    marker = graph.get("scripted_demo")
    if isinstance(marker, Mapping) and marker.get("enabled") is True:
        return "scripted_demo.enabled=true"
    nodes = graph.get("nodes")
    if isinstance(nodes, Mapping):
        for key, node in nodes.items():
            if not isinstance(node, Mapping):
                continue
            source = str(node.get("source", "")).lower()
            if "scripted" in source or "fixed_fixture" in source:
                return f"node {key} has forbidden source {source}"
    return None


def _proxy_from_node(node: Mapping[str, Any]) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float, float],
    ProxyGeometry,
]:
    evidence = node.get("evidence")
    geometry = evidence.get("geometry_stats") if isinstance(evidence, Mapping) else None
    oriented = geometry.get("oriented_bbox_xy") if isinstance(geometry, Mapping) else None
    if isinstance(oriented, Mapping):
        center_xy = _finite_tuple(oriented["center_xy"], 2, "center_xy")
        z_min = float(oriented["z_min_m"])
        z_max = float(oriented["z_max_m"])
        yaw = float(oriented["yaw_rad"])
        size = (
            float(oriented["major_extent_m"]),
            float(oriented["minor_extent_m"]),
            z_max - z_min,
        )
        if not all(math.isfinite(value) for value in (*size, z_min, z_max, yaw)):
            raise ValueError("oriented bounding box contains non-finite values")
        proxy = ProxyGeometry("box", size, "pbd_oriented_bbox_xy")
        return (
            (center_xy[0], center_xy[1], (z_min + z_max) / 2.0),
            (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)),
            proxy,
        )
    bbox_min = _finite_tuple(node["bbox_min"], 3, "bbox_min")
    bbox_max = _finite_tuple(node["bbox_max"], 3, "bbox_max")
    size = tuple(high - low for low, high in zip(bbox_min, bbox_max))
    proxy = ProxyGeometry("box", size, "pbd_axis_aligned_bbox")
    center = tuple((low + high) / 2.0 for low, high in zip(bbox_min, bbox_max))
    return center, (0.0, 0.0, 0.0, 1.0), proxy


_STATIC_CLASSES = {
    "cabinet",
    "counter",
    "desk",
    "door",
    "fridge",
    "refrigerator",
    "shelf",
    "table",
    "wall",
}
_MOVABLE_OBSTACLE_CLASSES = {"cart", "chair", "stool", "trolley"}


def _mobility(semantic_class: str, parent_id: str | None, root_id: str) -> str:
    if parent_id not in {None, root_id}:
        return "active_object"
    if semantic_class in _STATIC_CLASSES:
        return "static_structure"
    if semantic_class in _MOVABLE_OBSTACLE_CLASSES:
        return "movable_obstacle"
    return "unknown"


def scene_graph_to_snapshot(
    path: Path,
    *,
    seq: int,
    stamp_ns: int | None = None,
    frame_id: str = "map",
) -> SceneTwinSnapshot:
    """Convert a saved PBD graph into deterministic simulator proxy objects.

    Scripted/fixed-fixture evidence is rejected with no override.  The root node
    is intentionally retained as ``root_id`` metadata and not spawned as a box.
    """

    source_path = Path(path)
    raw = source_path.read_bytes()
    graph = json.loads(raw)
    if not isinstance(graph, Mapping):
        raise ValueError("scene graph root must be an object")
    scripted_reason = _graph_has_scripted_fixture(graph)
    if scripted_reason is not None:
        raise ValueError(f"scripted/fixed scene graph is not admissible: {scripted_reason}")
    nodes = graph.get("nodes")
    if not isinstance(nodes, Mapping):
        raise ValueError("scene graph nodes must be an object keyed by persistent ID")
    root_id = _safe_id(str(graph.get("root_id", "floor_0")), "root_id")
    graph_id = _safe_id(str(graph.get("graph_id", source_path.stem)), "graph_id")
    snapshot_seq = _non_negative_int(seq, "seq")
    if stamp_ns is None:
        created_at = graph.get("created_at")
        if isinstance(created_at, bool) or not isinstance(created_at, (int, float)):
            raise ValueError("stamp_ns is required when graph created_at is not numeric")
        created_at_float = float(created_at)
        if not math.isfinite(created_at_float) or created_at_float < 0.0:
            raise ValueError("graph created_at must be a finite non-negative timestamp")
        stamp_ns = int(round(created_at_float * 1_000_000_000))
    stamp = _non_negative_int(stamp_ns, "stamp_ns")

    objects: list[SceneTwinObject] = []
    exclusions: list[dict[str, str]] = []
    for graph_key in sorted(nodes, key=str):
        node = nodes[graph_key]
        if str(graph_key) == root_id:
            exclusions.append({"object_id": root_id, "reason": "root_metadata_not_spawned"})
            continue
        if not isinstance(node, Mapping):
            exclusions.append({"object_id": str(graph_key), "reason": "node_not_mapping"})
            continue
        persistent_id = node.get("persistent_id")
        if isinstance(persistent_id, str) and persistent_id:
            object_id = persistent_id
            identity_source = "explicit_persistent_id"
        else:
            object_id = str(graph_key)
            identity_source = "graph_node_key_fallback"
        try:
            object_id = _safe_id(object_id, "object_id")
            semantic_class = _slug(node.get("class_name"))
            parent_raw = node.get("parent_id")
            parent_id = None if parent_raw is None else _safe_id(str(parent_raw), "parent_id")
            relation_raw = node.get("parent_relation")
            parent_relation = None if relation_raw is None else _slug(relation_raw)
            position, quaternion, proxy = _proxy_from_node(node)
            confidence = float(node.get("confidence", 0.0))
            if not math.isfinite(confidence):
                confidence = 0.0
            quality = min(1.0, max(0.0, confidence))
            objects.append(
                SceneTwinObject(
                    object_id=object_id,
                    semantic_class=semantic_class,
                    asset_id=f"proxy_{semantic_class}",
                    parent_id=parent_id,
                    parent_relation=parent_relation,
                    position_m=position,
                    quaternion_xyzw=quaternion,
                    proxy=proxy,
                    mobility=_mobility(semantic_class, parent_id, root_id),
                    tracking_state=TrackingState.DETECTED,
                    quality=quality,
                    source="pbd_scene_graph_proxy_geometry",
                    identity_source=identity_source,
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            exclusions.append({"object_id": object_id, "reason": f"invalid_geometry:{exc}"})

    # A missing support object invalidates descendants; do not silently reparent.
    while True:
        valid_ids = {item.object_id for item in objects}
        invalid = [
            item
            for item in objects
            if item.parent_id is not None
            and item.parent_id != root_id
            and item.parent_id not in valid_ids
        ]
        if not invalid:
            break
        invalid_ids = {item.object_id for item in invalid}
        objects = [item for item in objects if item.object_id not in invalid_ids]
        exclusions.extend(
            {
                "object_id": item.object_id,
                "reason": f"parent_not_exported:{item.parent_id}",
            }
            for item in invalid
        )

    digest = hashlib.sha256(raw).hexdigest()
    return SceneTwinSnapshot(
        snapshot_id=f"scene_{snapshot_seq:06d}_{digest[:12]}",
        seq=snapshot_seq,
        stamp_ns=stamp,
        frame_id=frame_id,
        graph_id=graph_id,
        root_id=root_id,
        source_graph=str(source_path.resolve()),
        source_graph_sha256=digest,
        objects=tuple(objects),
        exclusions=tuple(exclusions),
        scripted_demo=False,
    )


def write_scene_snapshot(snapshot: SceneTwinSnapshot, path: Path) -> Path:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing snapshot: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(snapshot.to_json(indent=2) + "\n", encoding="utf-8")
    return output


__all__ = [
    "PROXY_GEOMETRY_SCHEMA_VERSION",
    "SCENE_TWIN_SNAPSHOT_SCHEMA_VERSION",
    "ProxyGeometry",
    "SceneTwinObject",
    "SceneTwinSnapshot",
    "scene_graph_to_snapshot",
    "write_scene_snapshot",
]
