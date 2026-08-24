"""Conservative one-to-one fusion of fine objects across inspection views."""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

import numpy as np


def _center(node: Mapping[str, Any]) -> np.ndarray | None:
    try:
        value = np.asarray(node.get("center"), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if value.shape != (3,) or not np.isfinite(value).all():
        return None
    return value


def _observation(node_id: str, node: Mapping[str, Any]) -> dict[str, Any]:
    evidence = node.get("evidence")
    copied = copy.deepcopy(dict(evidence)) if isinstance(evidence, Mapping) else {}
    copied.pop("observations", None)
    return {
        "source_node_id": str(node_id),
        "center": copy.deepcopy(node.get("center")),
        "confidence": node.get("confidence"),
        "evidence": copied,
    }


def _observations(node_id: str, node: Mapping[str, Any]) -> list[dict[str, Any]]:
    evidence = node.get("evidence")
    values = evidence.get("observations") if isinstance(evidence, Mapping) else None
    if isinstance(values, list) and values:
        return [copy.deepcopy(item) for item in values if isinstance(item, Mapping)]
    return [_observation(node_id, node)]


def _merge_node(
    retained_id: str,
    retained: Mapping[str, Any],
    incoming_id: str,
    incoming: Mapping[str, Any],
) -> dict[str, Any]:
    result = copy.deepcopy(dict(retained))
    retained_center = _center(retained)
    incoming_center = _center(incoming)
    retained_confidence = max(1.0e-6, float(retained.get("confidence") or 0.0))
    incoming_confidence = max(1.0e-6, float(incoming.get("confidence") or 0.0))
    if retained_center is not None and incoming_center is not None:
        fused_center = (
            retained_center * retained_confidence
            + incoming_center * incoming_confidence
        ) / (retained_confidence + incoming_confidence)
        result["center"] = fused_center.astype(float).tolist()
        for minimum_key, maximum_key in (("bbox_min", "bbox_max"),):
            try:
                retained_min = np.asarray(retained.get(minimum_key), dtype=np.float64)
                retained_max = np.asarray(retained.get(maximum_key), dtype=np.float64)
                incoming_min = np.asarray(incoming.get(minimum_key), dtype=np.float64)
                incoming_max = np.asarray(incoming.get(maximum_key), dtype=np.float64)
                half_extent = np.maximum(
                    0.5 * (retained_max - retained_min),
                    0.5 * (incoming_max - incoming_min),
                )
                if half_extent.shape == (3,) and np.isfinite(half_extent).all():
                    result[minimum_key] = (fused_center - half_extent).astype(float).tolist()
                    result[maximum_key] = (fused_center + half_extent).astype(float).tolist()
            except (TypeError, ValueError):
                pass
    result["confidence"] = max(
        float(retained.get("confidence") or 0.0),
        float(incoming.get("confidence") or 0.0),
    )
    evidence = (
        copy.deepcopy(dict(result.get("evidence")))
        if isinstance(result.get("evidence"), Mapping)
        else {}
    )
    observations = _observations(retained_id, retained) + _observations(
        incoming_id, incoming
    )
    unique: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for observation in observations:
        observation_evidence = observation.get("evidence")
        capture_dir = (
            str(observation_evidence.get("capture_dir") or "")
            if isinstance(observation_evidence, Mapping)
            else ""
        )
        identity = (str(observation.get("source_node_id") or ""), capture_dir)
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(observation)
    evidence["observations"] = unique
    evidence["multiview_fusion"] = {
        "policy": "one_to_one_map_frame_center_gate",
        "observation_count": len(unique),
        "persistent_node_id": retained_id,
    }
    result["evidence"] = evidence
    return result


def fuse_current_capture_nodes(
    nodes: Mapping[str, Mapping[str, Any]],
    edges: Sequence[Mapping[str, Any]],
    *,
    current_node_ids: Sequence[str],
    maximum_center_distance_m: float = 0.07,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fuse a new view into prior views without merging same-view instances.

    Candidate matches must have the same canonical class and parent.  Globally
    sorted, one-to-one matching prevents two nearby cans in one photograph
    from collapsing into one identity through a transitive cluster.
    """

    gate = float(maximum_center_distance_m)
    if not math.isfinite(gate) or gate <= 0.0:
        raise ValueError("maximum_center_distance_m must be positive and finite")
    output_nodes = {
        str(node_id): copy.deepcopy(dict(node)) for node_id, node in nodes.items()
    }
    current = {str(value) for value in current_node_ids if str(value) in output_nodes}
    prior = [
        node_id
        for node_id, node in output_nodes.items()
        if node_id not in current
        and str(node.get("source") or "") == "local_fine_grained_image"
    ]
    pairs: list[tuple[float, str, str]] = []
    for current_id in sorted(current):
        current_node = output_nodes[current_id]
        current_center = _center(current_node)
        if current_center is None:
            continue
        for prior_id in prior:
            prior_node = output_nodes[prior_id]
            if str(current_node.get("parent_id") or "") != str(
                prior_node.get("parent_id") or ""
            ):
                continue
            if str(current_node.get("class_name") or "").strip().lower() != str(
                prior_node.get("class_name") or ""
            ).strip().lower():
                continue
            prior_center = _center(prior_node)
            if prior_center is None:
                continue
            distance = float(np.linalg.norm(current_center - prior_center))
            if distance <= gate + 1.0e-12:
                pairs.append((distance, current_id, prior_id))
    matched_current: set[str] = set()
    matched_prior: set[str] = set()
    remap: dict[str, str] = {}
    matches: list[dict[str, Any]] = []
    for distance, current_id, prior_id in sorted(pairs):
        if current_id in matched_current or prior_id in matched_prior:
            continue
        output_nodes[prior_id] = _merge_node(
            prior_id, output_nodes[prior_id], current_id, output_nodes[current_id]
        )
        del output_nodes[current_id]
        remap[current_id] = prior_id
        matched_current.add(current_id)
        matched_prior.add(prior_id)
        matches.append(
            {
                "incoming_node_id": current_id,
                "persistent_node_id": prior_id,
                "center_distance_m": distance,
            }
        )

    output_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for raw_edge in edges:
        edge = copy.deepcopy(dict(raw_edge))
        child_key = "child_id" if "child_id" in edge else "target"
        child = str(edge.get(child_key) or "")
        if child in remap:
            edge[child_key] = remap[child]
            evidence = edge.get("evidence")
            evidence = copy.deepcopy(dict(evidence)) if isinstance(evidence, Mapping) else {}
            evidence["multiview_fused_from"] = child
            edge["evidence"] = evidence
        identity = (
            str(edge.get("child_id") or edge.get("target") or ""),
            str(edge.get("parent_id") or edge.get("source") or ""),
            str(edge.get("relation") or ""),
        )
        if identity in seen_edges:
            continue
        seen_edges.add(identity)
        output_edges.append(edge)
    audit = {
        "policy": "one_to_one_map_frame_center_gate",
        "maximum_center_distance_m": gate,
        "current_detection_count": len(current),
        "prior_candidate_count": len(prior),
        "matched_count": len(matches),
        "new_persistent_count": len(current) - len(matches),
        "matches": matches,
    }
    return output_nodes, output_edges, audit


__all__ = ["fuse_current_capture_nodes"]
