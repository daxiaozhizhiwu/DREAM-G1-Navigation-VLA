#!/usr/bin/env python3
"""Attach class-query baseline predictions to observed coarse supports."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FINALIZER_PATH = ROOT / "tools" / "finalize_multiview_fine_graph.py"
SPEC = importlib.util.spec_from_file_location("fine_finalizer", FINALIZER_PATH)
assert SPEC and SPEC.loader
FINALIZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FINALIZER)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(path)
    return payload


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method-name", default="dynamem")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    source = load_json(args.queries)
    coarse_graph = load_json(
        args.episode_dir / config["coarse_graph_relative_path"]
    )
    allowed = {FINALIZER.canonical(value) for value in config["fine_classes"]}
    instances: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for query, result in (source.get("queries") or {}).items():
        class_name = FINALIZER.canonical(query)
        center = result.get("center") if isinstance(result, dict) else None
        if (
            class_name not in allowed
            or not isinstance(result, dict)
            or result.get("present") is not True
            or not isinstance(center, (list, tuple))
            or len(center) < 3
        ):
            rejected.append({"query": query, "reason": "not_present_or_not_in_protocol"})
            continue
        instances.append(
            {
                "class_name": class_name,
                "center": [float(value) for value in center[:3]],
                "confidence": float(
                    result.get("grounding_dino_selected_confidence")
                    or result.get("similarity")
                    or 0.0
                ),
                "observations": [],
                "baseline_query": query,
            }
        )
    groups = FINALIZER.group_support_surfaces(
        instances,
        float(config["support_group_max_xy_distance_m"]),
        float(config["support_group_max_z_delta_m"]),
    )
    # A class-query baseline has no persistent association envelope of its own.
    # Attach to the current observed coarse geometry so the adapter does not
    # borrow the proposed method's temporal support expansion.
    attachment_nodes = copy.deepcopy(coarse_graph.get("nodes", {}))
    for node in attachment_nodes.values():
        if isinstance(node, dict):
            node.pop("fine_support_envelope", None)
            evidence = node.get("evidence")
            if isinstance(evidence, dict):
                evidence.pop("fine_support_envelope", None)
                geometry = evidence.get("geometry_stats")
                if isinstance(geometry, dict):
                    geometry.pop("fine_support_envelope", None)
    assignments, support_audit = FINALIZER.choose_supports(
        instances, groups, attachment_nodes, config
    )
    graph = FINALIZER.build_final_graph(
        coarse_graph, instances, assignments, config
    )
    for node_id, node in graph["nodes"].items():
        if "::local::" not in node_id:
            continue
        node["source"] = "fine_class_query_baseline"
        node["evidence"].update(
            {
                "method": args.method_name,
                "baseline_variant": source.get("variant"),
                "common_geometric_parent_attachment": True,
                "parent_attachment_geometry": "current_coarse_bbox_without_temporal_envelope",
            }
        )
    graph["fine_graph_finalization"].update(
        {
            "method": args.method_name,
            "baseline_variant": source.get("variant"),
            "common_geometric_parent_attachment": True,
            "parent_attachment_geometry": "current_coarse_bbox_without_temporal_envelope",
        }
    )
    dump_json(args.output_dir / "scene_graph.json", graph)
    dump_json(
        args.output_dir / "baseline_adapter_summary.json",
        {
            "method": args.method_name,
            "source": str(args.queries.resolve()),
            "ground_truth_used": False,
            "query_prediction_count": len(instances),
            "attached_prediction_count": len(assignments),
            "rejected_queries": rejected,
            "support_assignment": support_audit,
        },
    )
    print(
        json.dumps(
            {
                "method": args.method_name,
                "queries": len(instances),
                "attached": len(assignments),
                "output": str((args.output_dir / "scene_graph.json").resolve()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
