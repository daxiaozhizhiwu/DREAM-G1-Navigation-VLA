#!/usr/bin/env python3
"""Fuse detector proposals into an existing DREAM scene graph.

This is the adapter point for local small-object detectors such as
RAM + GroundingDINO + SAM2 + CLIP. The detector side only needs to write a
proposal JSON file; this tool associates/fuses proposals with existing
scene objects and rebuilds the relation graph.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.scene_graph.graph_store import (  # noqa: E402
    save_build_summary,
    save_scene_graph,
    save_scene_objects,
    write_json,
)
from dream.scene_graph.instance_extractor import canonical_class_name  # noqa: E402
from dream.scene_graph.object_association import (  # noqa: E402
    ObjectAssociationConfig,
    associate_and_fuse_objects,
)
from dream.scene_graph.relation_rules import RelationRuleConfig, build_scene_graph, graph_relation_counts  # noqa: E402
from dream.scene_graph.schema import DreamSceneObject  # noqa: E402


def split_names(text: str | None) -> list[str]:
    if not text:
        return []
    return [canonical_class_name(item) for item in text.split(",") if item.strip()]


def bbox_points(bbox_min: np.ndarray, bbox_max: np.ndarray) -> np.ndarray:
    xs = [bbox_min[0], bbox_max[0]]
    ys = [bbox_min[1], bbox_max[1]]
    zs = [bbox_min[2], bbox_max[2]]
    corners = [[x, y, z] for x in xs for y in ys for z in zs]
    corners.append(((bbox_min + bbox_max) * 0.5).tolist())
    return np.asarray(corners, dtype=np.float32)


def load_objects(path: Path) -> list[DreamSceneObject]:
    with path.open("rb") as handle:
        objects = pickle.load(handle)
    if not isinstance(objects, list):
        raise TypeError(f"Expected list in {path}, got {type(objects)!r}")
    return objects


def proposal_to_object(item: dict[str, Any], index: int) -> DreamSceneObject:
    class_name = canonical_class_name(item.get("class_name") or item.get("label") or "object")
    bbox_min = np.asarray(item.get("bbox_min", []), dtype=np.float32).reshape(-1)
    bbox_max = np.asarray(item.get("bbox_max", []), dtype=np.float32).reshape(-1)
    center = np.asarray(item.get("center", []), dtype=np.float32).reshape(-1)
    points = np.asarray(item.get("points", []), dtype=np.float32)
    if bbox_min.size != 3 or bbox_max.size != 3:
        if points.size:
            points = points.reshape((-1, 3))
            bbox_min = points.min(axis=0)
            bbox_max = points.max(axis=0)
        elif center.size == 3:
            half_extent = np.asarray(item.get("extent", [0.08, 0.08, 0.08]), dtype=np.float32).reshape(3) * 0.5
            bbox_min = center - half_extent
            bbox_max = center + half_extent
        else:
            raise ValueError(f"proposal {index} needs bbox_min/bbox_max, points, or center+extent")
    if points.size:
        points = points.reshape((-1, 3)).astype(np.float32)
    else:
        points = bbox_points(bbox_min, bbox_max)
    if center.size != 3:
        center = points.mean(axis=0)
    feature = item.get("feature") or item.get("clip_feature") or item.get("feature_mean")
    feature_mean = None
    if feature is not None:
        feature_mean = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feature_mean))
        if norm > 1e-9:
            feature_mean = feature_mean / norm
    confidence = float(item.get("confidence", item.get("score", 0.5)))
    object_id = item.get("object_id") or f"{class_name.replace(' ', '_')}_proposal_{index}"
    source_obs_ids = [int(x) for x in item.get("source_obs_ids", item.get("obs_ids", []))]
    geometry_stats = dict(item.get("geometry_stats", {}))
    geometry_stats["proposal_source"] = item.get("source", "external_detector")
    geometry_stats["proposal_parent_hint"] = item.get("parent_hint")
    return DreamSceneObject(
        object_id=str(object_id),
        class_name=class_name,
        points=points,
        point_indices=np.asarray(item.get("point_indices", []), dtype=np.int64),
        colors=None,
        bbox_min=bbox_min.astype(np.float32),
        bbox_max=bbox_max.astype(np.float32),
        center=center.astype(np.float32),
        semantic_score_max=confidence,
        semantic_score_mean=confidence,
        confidence=confidence,
        feature_mean=feature_mean,
        source_obs_ids=source_obs_ids,
        geometry_stats=geometry_stats,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-objects", required=True, help="Existing scene_objects.pkl.")
    parser.add_argument("--proposals-json", required=True, help="Detector proposal JSON.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--association-spatial-weight", type=float, default=1.0)
    parser.add_argument("--association-visual-weight", type=float, default=0.45)
    parser.add_argument("--association-text-weight", type=float, default=0.15)
    parser.add_argument("--association-min-overall-similarity", type=float, default=0.32)
    parser.add_argument("--association-min-visual-similarity", type=float, default=0.50)
    parser.add_argument("--association-max-center-distance", type=float, default=0.60)
    parser.add_argument("--association-min-iou", type=float, default=0.03)
    parser.add_argument("--association-large-object-long-range", action="store_true")
    parser.add_argument(
        "--association-large-object-classes",
        default="cabinet,fridge,refrigerator,television,table,desk,door,shelf,bed",
    )
    parser.add_argument("--association-large-object-max-center-distance", type=float, default=4.5)
    parser.add_argument("--association-large-object-min-visual-similarity", type=float, default=0.82)
    parser.add_argument("--association-large-object-min-vertical-overlap", type=float, default=0.55)
    parser.add_argument("--association-large-object-min-extent-similarity", type=float, default=0.45)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_objects = load_objects(Path(args.scene_objects).expanduser().resolve())
    proposal_data = json.loads(Path(args.proposals_json).expanduser().read_text(encoding="utf-8"))
    proposal_items = proposal_data.get("proposals", proposal_data if isinstance(proposal_data, list) else [])
    proposals = [proposal_to_object(item, idx + 1) for idx, item in enumerate(proposal_items)]

    association_config = ObjectAssociationConfig(
        enabled=True,
        spatial_weight=args.association_spatial_weight,
        visual_weight=args.association_visual_weight,
        text_weight=args.association_text_weight,
        min_overall_similarity=args.association_min_overall_similarity,
        min_visual_similarity=args.association_min_visual_similarity,
        max_center_distance=args.association_max_center_distance,
        min_iou=args.association_min_iou,
        large_object_long_range=args.association_large_object_long_range,
        large_object_classes=tuple(split_names(args.association_large_object_classes)),
        large_object_max_center_distance=args.association_large_object_max_center_distance,
        large_object_min_visual_similarity=args.association_large_object_min_visual_similarity,
        large_object_min_vertical_overlap=args.association_large_object_min_vertical_overlap,
        large_object_min_extent_similarity=args.association_large_object_min_extent_similarity,
    )
    objects, association_report = associate_and_fuse_objects(
        existing_objects + proposals,
        association_config,
        progress=print,
    )
    graph = build_scene_graph(objects, RelationRuleConfig(), graph_id=f"proposal_fused::{output_dir.name}")
    paths = {}
    paths.update(save_scene_objects(output_dir, objects))
    paths["object_association_json"] = str(write_json(output_dir / "object_association.json", association_report))
    paths.update(save_scene_graph(output_dir, graph))
    summary = {
        "scene_objects": str(Path(args.scene_objects).expanduser().resolve()),
        "proposals_json": str(Path(args.proposals_json).expanduser().resolve()),
        "input_existing_count": len(existing_objects),
        "input_proposal_count": len(proposals),
        "object_count": len(objects),
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "relation_counts": graph_relation_counts(graph),
        "association_report": association_report,
        "paths": paths,
    }
    paths["build_summary_json"] = save_build_summary(output_dir, summary)
    summary["paths"] = paths
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
