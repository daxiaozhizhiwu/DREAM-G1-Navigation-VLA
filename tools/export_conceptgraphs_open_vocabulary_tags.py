#!/usr/bin/env python3
"""Restore Qwen open-vocabulary tags on a converted ConceptGraphs graph.

The normal coarse baseline converter maps tags outside the task vocabulary to
``other``.  Fine-grained evaluation needs the original Qwen tag while keeping
the official ConceptGraphs instance geometry unchanged.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def canonical(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-graph", required=True, type=Path)
    parser.add_argument("--refinement-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    graph = json.loads(args.scene_graph.expanduser().read_text(encoding="utf-8"))
    audit = json.loads(args.refinement_audit.expanduser().read_text(encoding="utf-8"))
    refinements = audit.get("objects") or {}
    if not isinstance(refinements, dict):
        raise ValueError("Refinement audit must contain an objects dictionary")
    non_floor_ids = [
        node_id
        for node_id, node in (graph.get("nodes") or {}).items()
        if canonical(node.get("class_name")) != "floor"
    ]
    ordered_refinements = sorted(
        (
            (int(index), item)
            for index, item in refinements.items()
            if isinstance(item, dict)
        ),
        key=lambda item: item[0],
    )
    if len(non_floor_ids) != len(ordered_refinements):
        raise ValueError(
            "Converted graph and refinement audit object counts differ: "
            f"{len(non_floor_ids)} != {len(ordered_refinements)}"
        )

    result = copy.deepcopy(graph)
    for node_id, (object_index, refinement) in zip(
        non_floor_ids,
        ordered_refinements,
        strict=True,
    ):
        tag = canonical(refinement.get("open_vocabulary_object_tag"))
        if not tag:
            continue
        node = result["nodes"][node_id]
        node["coarse_task_label"] = node.get("class_name")
        node["class_name"] = tag
        node["open_vocabulary_refinement"] = {
            "object_index": object_index,
            "confidence": refinement.get("confidence"),
            "views_consistent": refinement.get("views_consistent"),
            "description": refinement.get("description"),
            "ground_truth_used": False,
        }
    result["graph_id"] = f"{graph.get('graph_id', 'conceptgraphs')}::qwen_open_tags"
    result["evaluation_note"] = (
        "Official ConceptGraphs geometry with already-computed Qwen open-vocabulary "
        "tags restored; no ground truth was used."
    )
    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(output.resolve())


if __name__ == "__main__":
    main()
