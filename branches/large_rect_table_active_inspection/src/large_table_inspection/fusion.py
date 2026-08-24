"""Persistent one-to-one 3D association and relation-graph updates."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .perception import RGBDObservation
from .vlm import VLMResult


@dataclass(frozen=True)
class ConfirmedDetection:
    detection_id: str
    class_name: str
    center_map: tuple[float, float, float]
    bbox_min_map: tuple[float, float, float]
    bbox_max_map: tuple[float, float, float]
    confidence: float
    proposal_id: str


@dataclass(frozen=True)
class LabeledDetection:
    detection_id: str
    label: str
    center_map: tuple[float, float, float]
    bbox_min_map: tuple[float, float, float]
    bbox_max_map: tuple[float, float, float]
    confidence: float
    proposal_id: str


class PersistentSceneGraph:
    def __init__(
        self,
        *,
        table_id: str,
        table_class: str,
        coarse_bbox_min: Sequence[float],
        coarse_bbox_max: Sequence[float],
        support_z_m: float,
        association_gate_m: float,
        association_ambiguity_margin_m: float = 0.025,
    ):
        self.table_id = str(table_id)
        self.association_gate_m = float(association_gate_m)
        if not math.isfinite(self.association_gate_m) or self.association_gate_m <= 0:
            raise ValueError("association gate must be positive")
        self.association_ambiguity_margin_m = float(association_ambiguity_margin_m)
        if (
            not math.isfinite(self.association_ambiguity_margin_m)
            or self.association_ambiguity_margin_m < 0
        ):
            raise ValueError("association ambiguity margin must be non-negative")
        self.nodes: dict[str, dict[str, Any]] = {
            self.table_id: {
                "node_id": self.table_id,
                "object_id": self.table_id,
                "class_name": str(table_class),
                "source": "coarse_mapping_then_rgbd_extent_fusion",
                "bbox_min": [float(value) for value in coarse_bbox_min[:3]],
                "bbox_max": [float(value) for value in coarse_bbox_max[:3]],
                "support_surface_z": float(support_z_m),
                "geometry_status": "coarse_prior",
                "evidence": {"extent_observations": []},
            }
        }
        self.edges: list[dict[str, Any]] = []
        self.capture_audits: list[dict[str, Any]] = []
        self._next_id = 1

    def _object_node_ids(self) -> list[str]:
        return sorted(
            node_id
            for node_id, node in self.nodes.items()
            if node_id != self.table_id and node.get("class_name") == "coke can"
        )

    @property
    def object_count(self) -> int:
        return len(self._object_node_ids())

    @property
    def confirmed_object_count(self) -> int:
        return sum(
            self.nodes[node_id].get("track_status") == "confirmed"
            for node_id in self._object_node_ids()
        )

    @property
    def needs_reinspection_count(self) -> int:
        return sum(
            self.nodes[node_id].get("track_status") != "confirmed"
            for node_id in self._object_node_ids()
        )

    def reinspection_targets(self) -> dict[str, tuple[float, float, float]]:
        return {
            node_id: tuple(float(value) for value in self.nodes[node_id]["center"])
            for node_id in self._object_node_ids()
            if self.nodes[node_id].get("track_status") != "confirmed"
        }

    def update_table_extent(
        self,
        *,
        capture_id: str,
        fused_bounds_xyxy: Sequence[float] | None,
        observed_point_count: int,
    ) -> None:
        if fused_bounds_xyxy is None:
            return
        x0, y0, x1, y1 = (float(value) for value in fused_bounds_xyxy)
        node = self.nodes[self.table_id]
        support_z = float(node["support_surface_z"])
        node["bbox_min"] = [x0, y0, min(float(node["bbox_min"][2]), support_z - 0.10)]
        node["bbox_max"] = [x1, y1, max(float(node["bbox_max"][2]), support_z)]
        node["geometry_status"] = "rgbd_multiview_refined"
        evidence = node.setdefault("evidence", {})
        observations = evidence.setdefault("extent_observations", [])
        observations.append(
            {
                "capture_id": capture_id,
                "bbox_xyxy": [x0, y0, x1, y1],
                "observed_table_point_count": int(observed_point_count),
            }
        )

    @staticmethod
    def _labeled(
        capture_id: str,
        observation: RGBDObservation,
        vlm: VLMResult,
    ) -> list[LabeledDetection]:
        proposal_by_id = {proposal.proposal_id: proposal for proposal in observation.proposals}
        values: list[LabeledDetection] = []
        for decision in vlm.decisions:
            proposal = proposal_by_id.get(decision.proposal_id)
            if proposal is None:
                continue
            values.append(
                LabeledDetection(
                    detection_id=f"{capture_id}::{proposal.proposal_id}",
                    label=str(decision.label),
                    center_map=proposal.center_map,
                    bbox_min_map=proposal.bbox_min_map,
                    bbox_max_map=proposal.bbox_max_map,
                    confidence=float(decision.confidence),
                    proposal_id=proposal.proposal_id,
                )
            )
        return values

    @classmethod
    def _confirmed(
        cls,
        capture_id: str,
        observation: RGBDObservation,
        vlm: VLMResult,
    ) -> list[ConfirmedDetection]:
        return [
            ConfirmedDetection(
                detection_id=value.detection_id,
                class_name="coke can",
                center_map=value.center_map,
                bbox_min_map=value.bbox_min_map,
                bbox_max_map=value.bbox_max_map,
                confidence=value.confidence,
                proposal_id=value.proposal_id,
            )
            for value in cls._labeled(capture_id, observation, vlm)
            if value.label == "coke_can" and value.confidence >= 0.45
        ]

    @staticmethod
    def _semantic_record(
        detection: LabeledDetection | ConfirmedDetection,
        capture_id: str,
        *,
        label: str,
        association_distance_m: float | None,
        geometry_used: bool,
    ) -> dict[str, Any]:
        value: dict[str, Any] = {
            "capture_id": capture_id,
            "detection_id": detection.detection_id,
            "proposal_id": detection.proposal_id,
            "label": label,
            "confidence": float(detection.confidence),
            "geometry_used": bool(geometry_used),
        }
        if association_distance_m is not None:
            value["association_distance_m"] = float(association_distance_m)
        return value

    @staticmethod
    def _refresh_semantic_consensus(node: dict[str, Any]) -> None:
        observations = (
            node.setdefault("evidence", {}).setdefault("semantic_observations", [])
        )
        votes = {"coke_can": 0.0, "other": 0.0, "uncertain": 0.0}
        capture_ids: set[str] = set()
        for observation in observations:
            if not isinstance(observation, Mapping):
                continue
            label = str(observation.get("label") or "uncertain")
            if label not in votes:
                label = "uncertain"
            votes[label] += max(0.0, float(observation.get("confidence") or 0.0))
            capture_ids.add(str(observation.get("capture_id") or ""))
        total = max(1.0e-9, sum(votes.values()))
        leader = max(votes, key=lambda value: (votes[value], value == "coke_can"))
        ratio = votes[leader] / total
        conflicts = sum(
            1
            for observation in observations
            if isinstance(observation, Mapping)
            and observation.get("label") not in {None, "coke_can"}
        )
        node["semantic_consensus_label"] = leader
        node["semantic_consensus_confidence"] = float(ratio)
        node["semantic_votes"] = votes
        node["semantic_conflict_count"] = conflicts
        if leader == "coke_can" and ratio >= 0.65:
            node["semantic_status"] = (
                "confirmed" if len(capture_ids) >= 2 else "tentative"
            )
        elif leader == "other" and ratio >= 0.75 and len(capture_ids) >= 3:
            # Do not silently flip an established persistent identity. Reinspection
            # or a human/stronger model must resolve sustained contradictory evidence.
            node["semantic_status"] = "disputed_requires_reinspection"
        else:
            node["semantic_status"] = "needs_reinspection"
        node["track_status"] = (
            "confirmed"
            if node["semantic_status"] == "confirmed"
            else "tentative"
        )

    def _new_node(self, detection: ConfirmedDetection, capture_id: str) -> str:
        node_id = f"coke_can_{self._next_id:03d}"
        self._next_id += 1
        self.nodes[node_id] = {
            "node_id": node_id,
            "object_id": node_id,
            "class_name": "coke can",
            "parent_id": self.table_id,
            "parent_relation": "on",
            "center": list(detection.center_map),
            "bbox_min": list(detection.bbox_min_map),
            "bbox_max": list(detection.bbox_max_map),
            "confidence": detection.confidence,
            "track_status": "tentative",
            "source": "rgbd_proposal_vlm_verified_multiview",
            "evidence": {
                "observations": [
                    {
                        "capture_id": capture_id,
                        "detection_id": detection.detection_id,
                        "proposal_id": detection.proposal_id,
                        "center_map": list(detection.center_map),
                        "confidence": detection.confidence,
                    }
                ],
                "semantic_observations": [
                    self._semantic_record(
                        detection,
                        capture_id,
                        label="coke_can",
                        association_distance_m=None,
                        geometry_used=True,
                    )
                ],
                "association": {
                    "policy": "ambiguity_rejecting_hungarian_one_to_one_3d_gate",
                    "gate_m": self.association_gate_m,
                    "ambiguity_margin_m": self.association_ambiguity_margin_m,
                },
            },
        }
        self._refresh_semantic_consensus(self.nodes[node_id])
        self.edges.append(
            {
                "child_id": node_id,
                "parent_id": self.table_id,
                "relation": "on",
                "confidence": detection.confidence,
                "source": "rgbd_geometry_plus_vlm_semantics",
            }
        )
        return node_id

    def _merge_node(
        self,
        node_id: str,
        detection: ConfirmedDetection,
        capture_id: str,
        distance_m: float,
    ) -> None:
        node = self.nodes[node_id]
        observations = node.setdefault("evidence", {}).setdefault("observations", [])
        prior_centers = [
            np.asarray(item["center_map"], dtype=np.float64)
            for item in observations
            if isinstance(item, Mapping) and item.get("center_map") is not None
        ]
        prior_weights = [
            max(0.05, float(item.get("confidence") or 0.0))
            for item in observations
            if isinstance(item, Mapping) and item.get("center_map") is not None
        ]
        prior_centers.append(np.asarray(detection.center_map, dtype=np.float64))
        prior_weights.append(max(0.05, detection.confidence))
        center = np.average(np.stack(prior_centers), axis=0, weights=np.asarray(prior_weights))
        node["center"] = center.astype(float).tolist()
        lower = np.minimum(
            np.asarray(node["bbox_min"], dtype=np.float64),
            np.asarray(detection.bbox_min_map, dtype=np.float64),
        )
        upper = np.maximum(
            np.asarray(node["bbox_max"], dtype=np.float64),
            np.asarray(detection.bbox_max_map, dtype=np.float64),
        )
        node["bbox_min"] = lower.astype(float).tolist()
        node["bbox_max"] = upper.astype(float).tolist()
        node["confidence"] = max(float(node.get("confidence") or 0.0), detection.confidence)
        observations.append(
            {
                "capture_id": capture_id,
                "detection_id": detection.detection_id,
                "proposal_id": detection.proposal_id,
                "center_map": list(detection.center_map),
                "confidence": detection.confidence,
                "association_distance_m": float(distance_m),
            }
        )
        node.setdefault("evidence", {}).setdefault("semantic_observations", []).append(
            self._semantic_record(
                detection,
                capture_id,
                label="coke_can",
                association_distance_m=distance_m,
                geometry_used=True,
            )
        )
        self._refresh_semantic_consensus(node)

    def _record_conflicting_semantic_observation(
        self,
        node_id: str,
        detection: LabeledDetection,
        capture_id: str,
        distance_m: float,
    ) -> None:
        node = self.nodes[node_id]
        node.setdefault("evidence", {}).setdefault("semantic_observations", []).append(
            self._semantic_record(
                detection,
                capture_id,
                label=detection.label,
                association_distance_m=distance_m,
                geometry_used=False,
            )
        )
        self._refresh_semantic_consensus(node)

    def _unique_nearest_prior(
        self,
        center_map: Sequence[float],
        prior_ids: Sequence[str],
        *,
        excluded_prior_ids: set[str] | None = None,
    ) -> tuple[str, float] | None:
        excluded_prior_ids = excluded_prior_ids or set()
        center = np.asarray(center_map, dtype=np.float64)
        values: list[tuple[float, str]] = []
        for node_id in prior_ids:
            if node_id in excluded_prior_ids:
                continue
            distance = float(
                np.linalg.norm(center - np.asarray(self.nodes[node_id]["center"]))
            )
            if distance <= self.association_gate_m:
                values.append((distance, node_id))
        values.sort()
        if not values:
            return None
        if (
            len(values) >= 2
            and values[1][0] - values[0][0] < self.association_ambiguity_margin_m
        ):
            return None
        return values[0][1], values[0][0]

    def _nearby_track_warnings(self) -> list[dict[str, Any]]:
        ids = self._object_node_ids()
        values: list[dict[str, Any]] = []
        for index, first in enumerate(ids):
            first_center = np.asarray(self.nodes[first]["center"], dtype=np.float64)
            for second in ids[index + 1 :]:
                distance = float(
                    np.linalg.norm(
                        first_center
                        - np.asarray(self.nodes[second]["center"], dtype=np.float64)
                    )
                )
                if distance <= 2.0 * self.association_gate_m:
                    values.append(
                        {
                            "first_node_id": first,
                            "second_node_id": second,
                            "center_distance_m": distance,
                            "action": "kept_separate_pending_more_evidence",
                        }
                    )
        return values

    def fuse_capture(
        self,
        *,
        capture_id: str,
        observation: RGBDObservation,
        vlm: VLMResult,
    ) -> dict[str, Any]:
        labeled = self._labeled(capture_id, observation, vlm)
        detections = [
            ConfirmedDetection(
                detection_id=value.detection_id,
                class_name="coke can",
                center_map=value.center_map,
                bbox_min_map=value.bbox_min_map,
                bbox_max_map=value.bbox_max_map,
                confidence=value.confidence,
                proposal_id=value.proposal_id,
            )
            for value in labeled
            if value.label == "coke_can" and value.confidence >= 0.45
        ]
        prior_ids = self._object_node_ids()
        matches: list[dict[str, Any]] = []
        matched_detections: set[int] = set()
        ambiguous_detection_ids: set[str] = set()
        matched_prior_ids: set[str] = set()
        if detections and prior_ids:
            cost = np.full((len(detections), len(prior_ids)), 1.0e6, dtype=np.float64)
            for row, detection in enumerate(detections):
                center = np.asarray(detection.center_map, dtype=np.float64)
                valid_distances: list[float] = []
                for col, node_id in enumerate(prior_ids):
                    node_center = np.asarray(self.nodes[node_id]["center"], dtype=np.float64)
                    distance = float(np.linalg.norm(center - node_center))
                    if distance <= self.association_gate_m:
                        cost[row, col] = distance
                        valid_distances.append(distance)
                valid_distances.sort()
                if (
                    len(valid_distances) >= 2
                    and valid_distances[1] - valid_distances[0]
                    < self.association_ambiguity_margin_m
                ):
                    cost[row, :] = 1.0e6
                    ambiguous_detection_ids.add(detection.detection_id)
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows.tolist(), cols.tolist()):
                distance = float(cost[row, col])
                if distance > self.association_gate_m:
                    continue
                self._merge_node(prior_ids[col], detections[row], capture_id, distance)
                matched_detections.add(row)
                matched_prior_ids.add(prior_ids[col])
                matches.append(
                    {
                        "detection_id": detections[row].detection_id,
                        "persistent_node_id": prior_ids[col],
                        "center_distance_m": distance,
                    }
                )
        new_nodes: list[str] = []
        for index, detection in enumerate(detections):
            if (
                index not in matched_detections
                and detection.detection_id not in ambiguous_detection_ids
            ):
                new_nodes.append(self._new_node(detection, capture_id))

        conflict_matches: list[dict[str, Any]] = []
        for detection in labeled:
            if detection.label == "coke_can" or detection.confidence < 0.45:
                continue
            nearest = self._unique_nearest_prior(
                detection.center_map,
                prior_ids,
                excluded_prior_ids=matched_prior_ids,
            )
            if nearest is None:
                continue
            node_id, distance = nearest
            self._record_conflicting_semantic_observation(
                node_id, detection, capture_id, distance
            )
            matched_prior_ids.add(node_id)
            conflict_matches.append(
                {
                    "detection_id": detection.detection_id,
                    "persistent_node_id": node_id,
                    "observed_label": detection.label,
                    "center_distance_m": distance,
                    "action": "attached_as_conflict_no_class_flip_no_geometry_update",
                }
            )
        nearby_warnings = self._nearby_track_warnings()
        audit = {
            "capture_id": capture_id,
            "policy": "ambiguity_rejecting_hungarian_one_to_one_3d_gate_with_semantic_hysteresis",
            "association_gate_m": self.association_gate_m,
            "association_ambiguity_margin_m": self.association_ambiguity_margin_m,
            "proposal_count": len(observation.proposals),
            "vlm_confirmed_detection_count": len(detections),
            "prior_track_count": len(prior_ids),
            "matched_count": len(matches),
            "conflicting_semantic_match_count": len(conflict_matches),
            "ambiguous_detection_count": len(ambiguous_detection_ids),
            "new_persistent_count": len(new_nodes),
            "persistent_object_count": self.object_count,
            "confirmed_persistent_object_count": self.confirmed_object_count,
            "needs_reinspection_object_count": self.needs_reinspection_count,
            "matches": matches,
            "conflicting_semantic_matches": conflict_matches,
            "ambiguous_detection_ids": sorted(ambiguous_detection_ids),
            "nearby_track_warnings": nearby_warnings,
            "new_node_ids": new_nodes,
        }
        self.capture_audits.append(copy.deepcopy(audit))
        return audit

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "dream/large-table-active-scene-graph/v1",
            "nodes": copy.deepcopy(self.nodes),
            "edges": copy.deepcopy(self.edges),
            "fusion_audits": copy.deepcopy(self.capture_audits),
            "contracts": {
                "expected_object_count_is_input": False,
                "association": "ambiguity_rejecting_hungarian_one_to_one_3d_gate_with_semantic_hysteresis",
                "single_conflicting_view_can_flip_class": False,
                "ambiguous_detection_can_merge_tracks": False,
                "coordinate_frame": "map",
            },
        }


__all__ = ["ConfirmedDetection", "LabeledDetection", "PersistentSceneGraph"]
