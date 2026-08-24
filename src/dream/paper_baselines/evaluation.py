from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from dream.simulation.ground_truth import evaluate_scene_graph


def _nodes(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nodes = graph.get("nodes") or {}
    return nodes if isinstance(nodes, dict) else {}


def _label(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def canonicalize_graph_classes(
    graph: dict[str, Any], aliases: dict[str, str] | None
) -> dict[str, Any]:
    if not aliases:
        return graph
    normalized = {_label(source): _label(target) for source, target in aliases.items()}
    result = {**graph, "nodes": {}}
    for node_id, node in _nodes(graph).items():
        item = dict(node)
        original = _label(item.get("class_name"))
        item["class_name"] = normalized.get(original, original)
        if item["class_name"] != original:
            item["source_class_name"] = original
        result["nodes"][node_id] = item
    return result


def _class_counts(graph: dict[str, Any], classes: set[str]) -> dict[str, int]:
    counts = {label: 0 for label in sorted(classes)}
    for node in _nodes(graph).values():
        label = str(node.get("class_name") or "").strip().lower()
        if label in counts:
            counts[label] += 1
    return counts


def evaluate_prediction(
    predicted: dict[str, Any],
    ground_truth: dict[str, Any],
    *,
    classes: Iterable[str] | None = None,
    max_center_distance_m: float = 1.0,
    class_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    predicted = canonicalize_graph_classes(predicted, class_aliases)
    ground_truth = canonicalize_graph_classes(ground_truth, class_aliases)
    labels = {
        str(item).strip().lower()
        for item in (classes or [])
        if str(item).strip() and str(item).strip().lower() != "floor"
    }
    if not labels:
        labels = {
            str(node.get("class_name") or "").strip().lower()
            for node in _nodes(ground_truth).values()
            if str(node.get("class_name") or "").strip().lower() != "floor"
        }
    metrics = evaluate_scene_graph(
        predicted,
        ground_truth,
        classes=sorted(labels),
        max_center_distance_m=max_center_distance_m,
    )
    pred_counts = _class_counts(predicted, labels)
    gt_counts = _class_counts(ground_truth, labels)
    absolute_errors = {label: abs(pred_counts[label] - gt_counts[label]) for label in sorted(labels)}
    metrics["count_mae"] = (
        sum(absolute_errors.values()) / len(absolute_errors) if absolute_errors else None
    )
    metrics["count_error_by_class"] = {
        label: pred_counts[label] - gt_counts[label] for label in sorted(labels)
    }
    metrics["evaluation_scope"] = {
        "classes": sorted(labels),
        "dynamic_metrics_available": False,
        "dynamic_metrics_reason": "episode does not contain time-indexed object-state ground truth",
        "ground_truth_used_by_algorithm": False,
        "class_aliases": {
            _label(source): _label(target) for source, target in sorted((class_aliases or {}).items())
        },
    }
    return metrics
