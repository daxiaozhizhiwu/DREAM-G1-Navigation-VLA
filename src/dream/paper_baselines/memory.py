from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from dream.scene_graph.online_memory import (
    OnlineMemoryConfig,
    memory_candidates,
    observable_track_ids as production_observable_track_ids,
    update_online_memory,
)


SUPPORTED_MEMORY_METHODS = {
    "dynamem",
    "conceptgraphs",
    "static_only",
    "online_remap",
    "append_only",
    "last_observation",
    "no_calibration",
    "no_persistent_id",
    "no_visibility_gate",
    "pbd_ag",
}

PBD_AG_MIN_CONFIDENCE = 0.10
PBD_AG_BIRTH_CONFIDENCE = 0.65
PBD_AG_MIN_VISUAL_SIMILARITY = 0.78
PBD_AG_DELETE_AFTER_MISSES = 2
PBD_AG_DYNAMIC_MIN_CONFIRMATIONS = 2


def _pbd_online_memory_config() -> OnlineMemoryConfig:
    """Return the unmodified configuration used by the production mapper."""

    return OnlineMemoryConfig()


def _vector(value: Any, length: int = 3) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size < length or not np.all(np.isfinite(array[:length])):
        return None
    return array[:length]


def _embedding(value: Any) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 1e-12 else None


def _visual_similarity(left: Any, right: Any) -> float | None:
    left_vector, right_vector = _embedding(left), _embedding(right)
    if left_vector is None or right_vector is None or left_vector.size != right_vector.size:
        return None
    return float(np.clip(np.dot(left_vector, right_vector), -1.0, 1.0))


def _observable_track_ids(
    tracks: dict[str, "Track"], visibility: dict[str, Any] | None
) -> set[str] | None:
    """Return tracks whose previous centers are visibly testable in this RGB-D frame.

    ``None`` preserves the legacy global-miss behavior for old streams. An empty
    set means that visibility metadata was supplied but no track was testable.
    """

    if not isinstance(visibility, dict):
        return None
    try:
        intrinsics = np.asarray(visibility["intrinsics"], dtype=np.float64).reshape(3, 3)
        world_from_camera = np.asarray(
            visibility["world_from_camera"], dtype=np.float64
        ).reshape(4, 4)
        width, height = [int(value) for value in visibility["image_size_wh"][:2]]
        depth_path = Path(str(visibility["depth_path"])).expanduser()
        depth_scale = float(visibility.get("depth_scale", 0.001))
        tolerance = float(visibility.get("occlusion_tolerance_m", 0.12))
        min_depth = float(visibility.get("min_depth_m", 0.05))
        max_depth = float(visibility.get("max_depth_m", 20.0))
    except (KeyError, TypeError, ValueError):
        return set()
    try:
        import cv2

        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    except Exception:
        depth_raw = None
    if depth_raw is None:
        return set()
    depth = np.asarray(depth_raw, dtype=np.float64) * depth_scale
    if depth.shape != (height, width):
        try:
            import cv2

            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
        except Exception:
            return set()
    camera_from_world = np.linalg.inv(world_from_camera)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    observable: set[str] = set()
    for track_id, track in tracks.items():
        world = np.concatenate((track.center[:3], np.ones(1, dtype=np.float64)))
        camera = camera_from_world @ world
        expected_depth = float(camera[2])
        if not np.isfinite(expected_depth) or expected_depth <= min_depth or expected_depth > max_depth:
            continue
        u = fx * float(camera[0]) / expected_depth + cx
        v = fy * float(camera[1]) / expected_depth + cy
        if not (2.0 <= u < width - 2.0 and 2.0 <= v < height - 2.0):
            continue
        col, row = int(round(u)), int(round(v))
        patch = depth[max(0, row - 2) : min(height, row + 3), max(0, col - 2) : min(width, col + 3)]
        valid = patch[np.isfinite(patch) & (patch > min_depth)]
        if valid.size == 0:
            continue
        measured_depth = float(np.median(valid))
        # A clearly closer surface occludes the remembered location and must not
        # be interpreted as negative evidence.
        if measured_depth + tolerance >= expected_depth:
            observable.add(track_id)
    return observable


def load_observation_stream(path: Path) -> list[dict[str, Any]]:
    batches: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
            raise ValueError(f"invalid observation stream line {line_number}: {path}")
        batches.append(payload)
    return batches


@dataclass
class Track:
    track_id: str
    class_name: str
    center: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    confidence: float
    parent_id: str = "floor_0"
    parent_relation: str = "on"
    parent_class_name: str | None = None
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    observations: int = 1
    misses: int = 0
    source_node_ids: set[str] = field(default_factory=set)
    visual_embedding: np.ndarray | None = None

    def update(self, observation: dict[str, Any], frame: int, *, average_geometry: bool) -> None:
        center = _vector(observation.get("center"))
        bbox_min = _vector(observation.get("bbox_min"))
        bbox_max = _vector(observation.get("bbox_max"))
        weight = float(self.observations)
        if center is not None:
            self.center = (self.center * weight + center) / (weight + 1.0) if average_geometry else center
        if bbox_min is not None:
            self.bbox_min = np.minimum(self.bbox_min, bbox_min) if average_geometry else bbox_min
        if bbox_max is not None:
            self.bbox_max = np.maximum(self.bbox_max, bbox_max) if average_geometry else bbox_max
        confidence = float(observation.get("confidence", 0.0))
        self.confidence = (
            (self.confidence * weight + confidence) / (weight + 1.0)
            if average_geometry
            else confidence
        )
        self.observations += 1
        self.last_seen_frame = frame
        self.misses = 0
        if observation.get("parent_id") is not None:
            self.parent_id = str(observation["parent_id"])
            self.parent_relation = str(observation.get("parent_relation") or "on")
        if observation.get("parent_class_name") is not None:
            self.parent_class_name = str(observation["parent_class_name"])
        self.source_node_ids.add(str(observation.get("source_node_id", "")))
        visual_embedding = _embedding(observation.get("visual_embedding"))
        if visual_embedding is not None:
            if self.visual_embedding is None or self.visual_embedding.size != visual_embedding.size:
                self.visual_embedding = visual_embedding
            else:
                combined = self.visual_embedding * weight + visual_embedding
                norm = float(np.linalg.norm(combined))
                self.visual_embedding = combined / norm if norm > 1e-12 else visual_embedding


class TrackMemory:
    def __init__(self, *, association_distance_m: float = 0.8) -> None:
        self.association_distance_m = float(association_distance_m)
        self.tracks: dict[str, Track] = {}
        self.counters: dict[str, int] = {}
        self.events: list[dict[str, Any]] = []
        self.pending_observations: list[dict[str, Any]] = []
        self.batch_index = 0

    def _new_track(self, observation: dict[str, Any], frame: int) -> Track | None:
        center = _vector(observation.get("center"))
        bbox_min = _vector(observation.get("bbox_min"))
        bbox_max = _vector(observation.get("bbox_max"))
        if center is None or bbox_min is None or bbox_max is None:
            return None
        label = str(observation.get("class_name") or "unknown").strip().lower().replace(" ", "_")
        self.counters[label] = self.counters.get(label, 0) + 1
        track_id = f"{label}_{self.counters[label]}"
        track = Track(
            track_id=track_id,
            class_name=label,
            center=center,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            confidence=float(observation.get("confidence", 0.0)),
            parent_id=str(observation.get("parent_id") or "floor_0"),
            parent_relation=str(observation.get("parent_relation") or "on"),
            parent_class_name=(
                str(observation["parent_class_name"])
                if observation.get("parent_class_name") is not None
                else None
            ),
            first_seen_frame=frame,
            last_seen_frame=frame,
            source_node_ids={str(observation.get("source_node_id", ""))},
            visual_embedding=_embedding(observation.get("visual_embedding")),
        )
        self.tracks[track_id] = track
        self.events.append({"frame": frame, "event": "add", "track_id": track_id})
        return track

    def _associate(
        self,
        observations: list[dict[str, Any]],
        *,
        unique_class_fallback: bool = False,
        min_visual_similarity: float | None = None,
    ) -> list[tuple[dict[str, Any], Track | None]]:
        candidates: list[tuple[float, int, str]] = []
        for index, observation in enumerate(observations):
            center = _vector(observation.get("center"))
            label = str(observation.get("class_name") or "").strip().lower().replace(" ", "_")
            if center is None:
                continue
            for track_id, track in self.tracks.items():
                if track.class_name != label:
                    continue
                distance = float(np.linalg.norm(center - track.center))
                similarity = _visual_similarity(
                    observation.get("visual_embedding"), track.visual_embedding
                )
                appearance_ok = (
                    min_visual_similarity is None
                    or similarity is None
                    or similarity >= float(min_visual_similarity)
                )
                if distance <= self.association_distance_m and appearance_ok:
                    candidates.append((distance, index, track_id))
        candidates.sort()
        used_observations: set[int] = set()
        used_tracks: set[str] = set()
        matches: dict[int, Track] = {}
        for _distance, index, track_id in candidates:
            if index in used_observations or track_id in used_tracks:
                continue
            used_observations.add(index)
            used_tracks.add(track_id)
            matches[index] = self.tracks[track_id]
        if unique_class_fallback:
            unmatched_classes = sorted(
                {
                    str(observation.get("class_name") or "")
                    .strip()
                    .lower()
                    .replace(" ", "_")
                    for index, observation in enumerate(observations)
                    if index not in used_observations
                }
            )
            for label in unmatched_classes:
                observation_indices = [
                    index
                    for index, observation in enumerate(observations)
                    if index not in used_observations
                    and str(observation.get("class_name") or "")
                    .strip()
                    .lower()
                    .replace(" ", "_")
                    == label
                ]
                track_ids = [
                    track_id
                    for track_id, track in self.tracks.items()
                    if track_id not in used_tracks and track.class_name == label
                ]
                if len(observation_indices) == 1 and len(track_ids) == 1:
                    index, track_id = observation_indices[0], track_ids[0]
                    similarity = _visual_similarity(
                        observations[index].get("visual_embedding"),
                        self.tracks[track_id].visual_embedding,
                    )
                    if (
                        min_visual_similarity is not None
                        and similarity is not None
                        and similarity < float(min_visual_similarity)
                    ):
                        continue
                    matches[index] = self.tracks[track_id]
                    used_observations.add(index)
                    used_tracks.add(track_id)
        return [(observation, matches.get(index)) for index, observation in enumerate(observations)]

    def update(
        self,
        observations: list[dict[str, Any]],
        frame: int,
        *,
        average_geometry: bool,
        delete_unmatched: bool,
        delete_after_misses: int = 1,
        replace_all: bool = False,
        associate: bool = True,
        observable_track_ids: set[str] | None = None,
        unique_class_fallback: bool = False,
        min_visual_similarity: float | None = None,
    ) -> None:
        if replace_all:
            for track_id in list(self.tracks):
                self.events.append({"frame": frame, "event": "remove", "track_id": track_id})
            self.tracks.clear()
        pairs = (
            self._associate(
                observations,
                unique_class_fallback=unique_class_fallback,
                min_visual_similarity=min_visual_similarity,
            )
            if associate
            else [(item, None) for item in observations]
        )
        matched_ids: set[str] = set()
        for observation, track in pairs:
            if track is None:
                track = self._new_track(observation, frame)
            else:
                track.update(observation, frame, average_geometry=average_geometry)
                self.events.append({"frame": frame, "event": "update", "track_id": track.track_id})
            if track is not None:
                matched_ids.add(track.track_id)
        if delete_unmatched:
            for track_id, track in list(self.tracks.items()):
                if track_id in matched_ids:
                    continue
                if observable_track_ids is not None and track_id not in observable_track_ids:
                    continue
                track.misses += 1
                if track.misses >= max(1, int(delete_after_misses)):
                    self.events.append({"frame": frame, "event": "remove", "track_id": track_id})
                    del self.tracks[track_id]

    def calibrate_pbd_observations(
        self,
        observations: list[dict[str, Any]],
        *,
        min_confidence: float,
        birth_confidence: float,
        min_visual_similarity: float,
    ) -> list[dict[str, Any]]:
        """Require strong birth evidence while retaining weak matched observations.

        A low-confidence proposal can update an established identity when its
        appearance agrees, or start an identity after two consecutive batches.
        Competing low-confidence appearances are not born while an identity of
        that class already exists. This calibration is independent of GT.
        """

        self.batch_index += 1
        self.pending_observations = [
            item
            for item in self.pending_observations
            if self.batch_index - int(item["batch_index"]) <= 1
        ]
        accepted: list[dict[str, Any]] = []
        for observation in observations:
            confidence = float(observation.get("confidence", 0.0))
            if confidence < float(min_confidence):
                continue
            label = str(observation.get("class_name") or "").strip().lower().replace(" ", "_")
            same_class_tracks = [
                track for track in self.tracks.values() if track.class_name == label
            ]
            appearance_match = any(
                (similarity := _visual_similarity(
                    observation.get("visual_embedding"), track.visual_embedding
                )) is not None
                and similarity >= float(min_visual_similarity)
                for track in same_class_tracks
            )
            if confidence >= float(birth_confidence) or appearance_match:
                accepted.append(observation)
                continue
            if same_class_tracks:
                continue
            pending_match = next(
                (
                    item
                    for item in self.pending_observations
                    if item["class_name"] == label
                    and (similarity := _visual_similarity(
                        observation.get("visual_embedding"), item["visual_embedding"]
                    )) is not None
                    and similarity >= float(min_visual_similarity)
                ),
                None,
            )
            if pending_match is not None:
                accepted.append(observation)
                self.pending_observations = [
                    item for item in self.pending_observations if item is not pending_match
                ]
            else:
                embedding = _embedding(observation.get("visual_embedding"))
                if embedding is not None:
                    self.pending_observations.append(
                        {
                            "class_name": label,
                            "visual_embedding": embedding,
                            "batch_index": self.batch_index,
                        }
                    )
        return accepted

    def to_scene_graph(self, method: str, final_frame: int) -> dict[str, Any]:
        nodes: dict[str, Any] = {
            "floor_0": {
                "node_id": "floor_0",
                "object_id": "floor_0",
                "class_name": "floor",
                "parent_id": None,
                "parent_relation": None,
                "children": sorted(self.tracks),
                "source": f"paper_baseline::{method}",
            }
        }
        edges: list[dict[str, Any]] = []
        for track_id, track in sorted(self.tracks.items()):
            nodes[track_id] = {
                "node_id": track_id,
                "object_id": track_id,
                "class_name": track.class_name,
                "parent_id": track.parent_id,
                "parent_relation": track.parent_relation,
                "parent_class_name": track.parent_class_name,
                "children": [],
                "center": track.center.astype(float).tolist(),
                "bbox_min": track.bbox_min.astype(float).tolist(),
                "bbox_max": track.bbox_max.astype(float).tolist(),
                "confidence": float(track.confidence),
                "first_seen_frame": int(track.first_seen_frame),
                "last_seen_frame": int(track.last_seen_frame),
                "observation_count": int(track.observations),
                "source_node_ids": sorted(item for item in track.source_node_ids if item),
                "source": f"paper_baseline::{method}",
            }
            edges.append({"source": track.parent_id, "target": track_id, "relation": track.parent_relation})
        return {
            "schema_version": "pbd-ag/baseline-scene-graph/v1",
            "graph_id": f"paper_baseline::{method}",
            "root_id": "floor_0",
            "frame": int(final_frame),
            "ground_truth_used": False,
            "nodes": nodes,
            "edges": edges,
        }

    def to_timeline_objects(self) -> dict[str, dict[str, Any]]:
        return {
            track_id: {
                "class_name": track.class_name,
                "center": track.center.astype(float).tolist(),
                "bbox_min": track.bbox_min.astype(float).tolist(),
                "bbox_max": track.bbox_max.astype(float).tolist(),
                "confidence": float(track.confidence),
                "parent_id": track.parent_id,
                "parent_relation": track.parent_relation,
                "parent_class_name": track.parent_class_name,
                "present": True,
                "first_seen_frame": int(track.first_seen_frame),
                "last_seen_frame": int(track.last_seen_frame),
            }
            for track_id, track in sorted(self.tracks.items())
        }


class _ProbabilisticMemoryTimelineAdapter:
    """Apply production online memory to shared benchmark observations.

    Sensor proposal calibration and observation-to-track association remain
    identical to the existing PBD-AG adapter. Lifecycle state, visibility
    testing, probabilities, and typed events are delegated to the same module
    used by the live mapper.
    """

    def __init__(
        self,
        *,
        association_distance_m: float,
        disable_visibility_gate: bool,
    ) -> None:
        self.association = TrackMemory(
            association_distance_m=association_distance_m
        )
        self.memory_tracks: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.visibility_audit: dict[str, dict[str, Any]] = {}
        self.config = _pbd_online_memory_config()
        self.disable_visibility_gate = bool(disable_visibility_gate)

    @staticmethod
    def _position_history_item(track: Track, frame: int) -> dict[str, Any]:
        return {
            "frame": int(frame),
            "center": track.center.astype(float).tolist(),
            "bbox_min": track.bbox_min.astype(float).tolist(),
            "bbox_max": track.bbox_max.astype(float).tolist(),
        }

    def _sync_association_tracks(self, frame: int) -> set[str]:
        observed_ids: set[str] = set()
        for track_id, track in self.association.tracks.items():
            observed = int(track.last_seen_frame) == int(frame)
            if observed:
                observed_ids.add(track_id)
            item = self.memory_tracks.get(track_id)
            shared_fields = {
                "class_name": track.class_name,
                "center": track.center.astype(float).tolist(),
                "bbox_min": track.bbox_min.astype(float).tolist(),
                "bbox_max": track.bbox_max.astype(float).tolist(),
                "confidence": float(track.confidence),
                "parent_id": track.parent_id,
                "parent_relation": track.parent_relation,
                "parent_class_name": track.parent_class_name,
                "first_seen_frame": int(track.first_seen_frame),
                "last_seen_frame": int(track.last_seen_frame),
                "seen_checks": int(track.observations),
                "observation_count": int(track.observations),
                "source_node_ids": sorted(
                    value for value in track.source_node_ids if value
                ),
                "visual_embedding": (
                    track.visual_embedding.astype(float).tolist()
                    if track.visual_embedding is not None
                    else None
                ),
            }
            if item is None:
                item = {
                    "node_id": track_id,
                    "object_id": track_id,
                    **shared_fields,
                    "position_history": [
                        self._position_history_item(track, frame)
                    ],
                    "source": (
                        "paper_baseline::pbd_ag::"
                        "production_online_memory"
                    ),
                }
                self.memory_tracks[track_id] = item
                continue

            item.update(shared_fields)
            history = item.setdefault("position_history", [])
            if observed and (
                not history or int(history[-1].get("frame", -1)) != int(frame)
            ):
                history.append(self._position_history_item(track, frame))
        return observed_ids

    def _observable_ids(
        self,
        visibility: dict[str, Any] | None,
    ) -> set[str]:
        if self.disable_visibility_gate:
            self.visibility_audit = {
                track_id: {
                    "observable": True,
                    "reason": "visibility_gate_disabled_ablation",
                }
                for track_id in self.memory_tracks
            }
            return set(self.memory_tracks)
        if not isinstance(visibility, dict):
            self.visibility_audit = {}
            return set()
        try:
            import cv2

            depth_path = Path(str(visibility["depth_path"])).expanduser()
            depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if depth_raw is None:
                raise ValueError(f"unreadable depth image: {depth_path}")
            depth = np.asarray(depth_raw, dtype=np.float64) * float(
                visibility.get("depth_scale", 0.001)
            )
            width, height = [
                int(value) for value in visibility["image_size_wh"][:2]
            ]
            if depth.shape[:2] != (height, width):
                depth = cv2.resize(
                    depth,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
            intrinsics = np.asarray(
                visibility["intrinsics"], dtype=np.float64
            ).reshape((3, 3))
            camera_pose = np.asarray(
                visibility["world_from_camera"], dtype=np.float64
            ).reshape((4, 4))
        except (KeyError, TypeError, ValueError):
            self.visibility_audit = {}
            return set()
        observable, audit = production_observable_track_ids(
            self.memory_tracks.values(),
            depth=depth,
            intrinsics=intrinsics,
            camera_pose=camera_pose,
            config=self.config,
        )
        self.visibility_audit = audit
        return observable

    def update(
        self,
        observations: list[dict[str, Any]],
        frame: int,
        *,
        visibility: dict[str, Any] | None,
    ) -> None:
        calibrated = self.association.calibrate_pbd_observations(
            observations,
            min_confidence=PBD_AG_MIN_CONFIDENCE,
            birth_confidence=PBD_AG_BIRTH_CONFIDENCE,
            min_visual_similarity=PBD_AG_MIN_VISUAL_SIMILARITY,
        )
        # Do not hard-delete unmatched tracks. The production probabilistic
        # memory state machine below owns their complete lifecycle.
        self.association.update(
            calibrated,
            frame,
            average_geometry=False,
            delete_unmatched=False,
            unique_class_fallback=True,
            min_visual_similarity=PBD_AG_MIN_VISUAL_SIMILARITY,
        )
        observed_ids = self._sync_association_tracks(frame)
        observable_ids = self._observable_ids(visibility)
        update_online_memory(
            list(self.memory_tracks.values()),
            frame_count=frame,
            observed_track_ids=observed_ids,
            observable_track_ids_set=observable_ids,
            persistent_track_ids=set(),
            min_confirmations=PBD_AG_DYNAMIC_MIN_CONFIRMATIONS,
            config=self.config,
            events=self.events,
            scope="dynamic",
        )

    def candidates(self) -> list[dict[str, Any]]:
        return memory_candidates(
            self.memory_tracks.values(),
            min_confirmations=PBD_AG_DYNAMIC_MIN_CONFIRMATIONS,
        )

    def to_timeline_objects(self) -> dict[str, dict[str, Any]]:
        objects: dict[str, dict[str, Any]] = {}
        for candidate in self.candidates():
            track_id = str(candidate["object_id"])
            state = str(candidate.get("memory_state") or "")
            if state not in {"confirmed", "stale", "persistent"}:
                continue
            objects[track_id] = {
                "class_name": str(candidate.get("class_name") or "unknown"),
                "center": list(candidate.get("center") or []),
                "bbox_min": list(candidate.get("bbox_min") or []),
                "bbox_max": list(candidate.get("bbox_max") or []),
                "confidence": float(candidate.get("confidence", 0.0)),
                "parent_id": str(candidate.get("parent_id") or "floor_0"),
                "parent_relation": str(
                    candidate.get("parent_relation") or "on"
                ),
                "parent_class_name": candidate.get("parent_class_name"),
                "present": True,
                "first_seen_frame": int(
                    candidate.get("first_seen_frame", 0)
                ),
                "last_seen_frame": int(candidate.get("last_seen_frame", 0)),
                "existence_probability": float(
                    candidate.get("existence_probability", 0.0)
                ),
                "class_probabilities": dict(
                    candidate.get("class_probabilities") or {}
                ),
                "parent_probabilities": dict(
                    candidate.get("parent_probabilities") or {}
                ),
                "memory_state": state,
            }
        return dict(sorted(objects.items()))

    def to_scene_graph(self, method: str, final_frame: int) -> dict[str, Any]:
        candidates = self.candidates()
        published_ids = {
            str(item.get("object_id") or ""): (
                f"{item.get('object_id')}_frame_{final_frame}"
                if method == "no_persistent_id"
                else str(item.get("object_id") or "")
            )
            for item in candidates
        }
        nodes: dict[str, Any] = {
            "floor_0": {
                "node_id": "floor_0",
                "object_id": "floor_0",
                "class_name": "floor",
                "parent_id": None,
                "parent_relation": None,
                "children": sorted(
                    published_ids[str(item.get("object_id") or "")]
                    for item in candidates
                ),
                "source": f"paper_baseline::{method}",
            }
        }
        edges: list[dict[str, Any]] = []
        for candidate in candidates:
            internal_track_id = str(candidate["object_id"])
            track_id = published_ids[internal_track_id]
            nodes[track_id] = dict(candidate)
            nodes[track_id]["node_id"] = track_id
            nodes[track_id]["object_id"] = track_id
            nodes[track_id]["source"] = f"paper_baseline::{method}"
            parent_id = str(candidate.get("parent_id") or "floor_0")
            edges.append(
                {
                    "source": parent_id,
                    "target": track_id,
                    "relation": str(
                        candidate.get("parent_relation") or "on"
                    ),
                }
            )
        return {
            "schema_version": "pbd-ag/baseline-scene-graph/v1",
            "graph_id": f"paper_baseline::{method}",
            "root_id": "floor_0",
            "frame": int(final_frame),
            "ground_truth_used": False,
            "nodes": nodes,
            "edges": edges,
        }


def _probabilistic_memory_metadata(
    *,
    disable_visibility_gate: bool,
    disable_persistent_identity: bool,
    association_distance_m: float,
) -> dict[str, Any]:
    return {
        "backend": "dream.scene_graph.online_memory",
        "config": _pbd_online_memory_config().to_dict(),
        "min_confirmations": PBD_AG_DYNAMIC_MIN_CONFIRMATIONS,
        "output_memory_states": ["confirmed", "stale", "persistent"],
        "removed_tracks_output": False,
        "core_change_event_schema": [
            "add",
            "update",
            "move",
            "reparent",
            "remove",
        ],
        "evidence_and_lifecycle_event_schema": [
            "negative_observation",
            "vlm_confirm",
            "sensor_consensus_confirm",
            "vlm_reject",
            "confirm",
            "pin",
            "stale",
            "restore_hypothesis",
            "demote",
            "state_change",
        ],
        "association": {
            "max_center_distance_m": float(association_distance_m),
            "unique_class_fallback": True,
            "min_visual_similarity": PBD_AG_MIN_VISUAL_SIMILARITY,
        },
        "sensor_proposal_calibration": {
            "min_confidence": PBD_AG_MIN_CONFIDENCE,
            "high_confidence_birth_acceptance": PBD_AG_BIRTH_CONFIDENCE,
            "weak_birth_cross_batch_confirmation": True,
            "note": (
                "High-confidence birth accepts a sensor proposal into the "
                "tracker; publication still follows production probabilistic "
                "memory confirmation."
            ),
        },
        "visibility_gated_negative_evidence": not disable_visibility_gate,
        "persistent_identity_continuity": not disable_persistent_identity,
        "published_identity_policy": (
            "frame_local_alias"
            if disable_persistent_identity
            else "persistent_track_id"
        ),
        "ground_truth_used": False,
    }


def _apply_memory_batch(
    memory: TrackMemory,
    method: str,
    observations: list[dict[str, Any]],
    frame: int,
    *,
    visibility: dict[str, Any] | None = None,
) -> bool:
    # The no-visibility-gate ablation deliberately treats every unmatched track
    # as negative evidence.  All other PBD-AG components remain unchanged.
    observable = (
        None
        if method == "no_visibility_gate"
        else _observable_track_ids(memory.tracks, visibility)
    )
    if method == "static_only":
        if memory.tracks or not observations:
            return False
        memory.update(observations, frame, average_geometry=False, delete_unmatched=False)
    elif method == "online_remap":
        memory.update(
            observations,
            frame,
            average_geometry=False,
            delete_unmatched=False,
            replace_all=True,
            associate=False,
        )
    elif method == "last_observation":
        memory.update(
            observations,
            frame,
            average_geometry=False,
            delete_unmatched=True,
            observable_track_ids=observable,
        )
    elif method == "dynamem":
        memory.update(
            observations,
            frame,
            average_geometry=True,
            delete_unmatched=True,
            observable_track_ids=observable,
        )
    elif method == "conceptgraphs":
        memory.update(observations, frame, average_geometry=True, delete_unmatched=False)
    elif method == "append_only":
        memory.update(observations, frame, average_geometry=False, delete_unmatched=False)
    elif method == "no_calibration":
        memory.update(
            observations,
            frame,
            average_geometry=False,
            delete_unmatched=True,
            delete_after_misses=PBD_AG_DELETE_AFTER_MISSES,
            observable_track_ids=observable,
            unique_class_fallback=True,
        )
    elif method in {
        "pbd_ag",
        "no_visibility_gate",
        "no_persistent_id",
    }:
        raise RuntimeError(
            f"{method} must use _ProbabilisticMemoryTimelineAdapter"
        )
    else:
        raise ValueError(f"unsupported memory baseline: {method}")
    return True


def run_memory_baseline(
    method: str,
    observation_stream: Path,
    *,
    association_distance_m: float = 0.8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if method not in SUPPORTED_MEMORY_METHODS:
        raise ValueError(f"unsupported memory baseline: {method}")
    batches = load_observation_stream(observation_stream)
    probabilistic = method in {
        "pbd_ag",
        "no_visibility_gate",
        "no_persistent_id",
    }
    if probabilistic:
        adapter = _ProbabilisticMemoryTimelineAdapter(
            association_distance_m=association_distance_m,
            disable_visibility_gate=method == "no_visibility_gate",
        )
        for batch in batches:
            adapter.update(
                list(batch["observations"]),
                int(batch["frame"]),
                visibility=batch.get("visibility"),
            )
        final_frame = int(batches[-1]["frame"]) if batches else -1
        graph = adapter.to_scene_graph(method, final_frame)
        final_tracks = len(adapter.candidates())
        event_counts = {
            name: sum(
                1 for item in adapter.events if item.get("event") == name
            )
            for name in ("add", "update", "remove")
        }
        processed = len(batches)
    else:
        memory = TrackMemory(association_distance_m=association_distance_m)
        processed = 0
        for batch in batches:
            frame = int(batch["frame"])
            observations = list(batch["observations"])
            processed += int(
                _apply_memory_batch(
                    memory,
                    method,
                    observations,
                    frame,
                    visibility=batch.get("visibility"),
                )
            )
        final_frame = int(batches[-1]["frame"]) if batches else -1
        graph = memory.to_scene_graph(method, final_frame)
        final_tracks = len(memory.tracks)
        event_counts = {
            name: sum(
                1 for item in memory.events if item["event"] == name
            )
            for name in ("add", "update", "remove")
        }
    fidelity = "adapted_core" if method in {"dynamem", "conceptgraphs"} else "native"
    manifest = {
        "method": method,
        "fidelity": fidelity,
        "paper_grade": fidelity in {"adapted_core", "native"},
        "official_backend_executed": False,
        "official_equivalence_claimed": False,
        "paper_table_scope": (
            "mechanism_control_non_official" if fidelity == "adapted_core" else "native_ablation_or_proposed"
        ),
        "ground_truth_used": False,
        "observation_batches": processed,
        "final_tracks": final_tracks,
        "events": event_counts,
        "probabilistic_memory": (
            _probabilistic_memory_metadata(
                disable_visibility_gate=method == "no_visibility_gate",
                disable_persistent_identity=method == "no_persistent_id",
                association_distance_m=association_distance_m,
            )
            if probabilistic
            else None
        ),
        "limitations": (
            "Uses shared 3D fixture proposals to isolate memory-update behavior; "
            "run the official backend for end-to-end detector/encoder comparison."
            if method in {"dynamem", "conceptgraphs"}
            else None
        ),
        "ablation": (
            {
                "reference_method": "pbd_ag",
                "disabled_component": "visibility_gated_negative_evidence",
            }
            if method == "no_visibility_gate"
            else {
                "reference_method": "pbd_ag",
                "disabled_component": "persistent_identity_continuity",
            }
            if method == "no_persistent_id"
            else None
        ),
    }
    return graph, manifest


def run_memory_baseline_timeline(
    method: str,
    observation_stream: Path,
    *,
    association_distance_m: float = 0.8,
) -> dict[str, Any]:
    """Run a mechanism baseline and preserve its state after every batch."""

    if method not in SUPPORTED_MEMORY_METHODS:
        raise ValueError(f"unsupported memory baseline: {method}")
    frames = []
    typed_events: list[dict[str, Any]] | None = None
    if method in {"pbd_ag", "no_visibility_gate", "no_persistent_id"}:
        adapter = _ProbabilisticMemoryTimelineAdapter(
            association_distance_m=association_distance_m,
            disable_visibility_gate=method == "no_visibility_gate",
        )
        for batch in load_observation_stream(observation_stream):
            frame = int(batch["frame"])
            adapter.update(
                list(batch["observations"]),
                frame,
                visibility=batch.get("visibility"),
            )
            objects = adapter.to_timeline_objects()
            if method == "no_persistent_id":
                objects = {
                    f"{track_id}_frame_{frame}": state
                    for track_id, state in objects.items()
                }
            frames.append({"frame": frame, "objects": objects})
        typed_events = list(adapter.events)
    else:
        memory = TrackMemory(association_distance_m=association_distance_m)
        for batch in load_observation_stream(observation_stream):
            frame = int(batch["frame"])
            _apply_memory_batch(
                memory,
                method,
                list(batch["observations"]),
                frame,
                visibility=batch.get("visibility"),
            )
            objects = memory.to_timeline_objects()
            frames.append({"frame": frame, "objects": objects})
    payload = {
        "schema_version": "pbd-ag/dynamic-prediction/v1",
        "method": method,
        "fidelity": (
            "adapted_core"
            if method in {"dynamem", "conceptgraphs"}
            else "proposed"
            if method == "pbd_ag"
            else "native_ablation"
        ),
        "ablation": (
            {
                "reference_method": "pbd_ag",
                "disabled_component": "visibility_gated_negative_evidence",
            }
            if method == "no_visibility_gate"
            else {
                "reference_method": "pbd_ag",
                "disabled_component": "persistent_identity_continuity",
            }
            if method == "no_persistent_id"
            else None
        ),
        "frames": frames,
        "ground_truth_used": False,
    }
    if method in {"pbd_ag", "no_visibility_gate", "no_persistent_id"}:
        payload["probabilistic_memory"] = _probabilistic_memory_metadata(
            disable_visibility_gate=method == "no_visibility_gate",
            disable_persistent_identity=method == "no_persistent_id",
            association_distance_m=association_distance_m,
        )
        payload["typed_events"] = typed_events
    return payload
