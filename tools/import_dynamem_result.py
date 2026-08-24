#!/usr/bin/env python3
"""Convert official DynaMem text localizations to DREAM's evaluation schema.

DynaMem returns one best semantic-memory location per text query rather than a
multi-instance scene graph. The converted graph therefore contains at most one
node per queried class; this limitation is recorded in the output metadata.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def convert(payload: dict[str, Any]) -> dict[str, Any]:
    nodes: dict[str, Any] = {
        "floor_0": {
            "node_id": "floor_0",
            "object_id": "floor_0",
            "class_name": "floor",
            "parent_id": None,
            "parent_relation": None,
            "children": [],
            "source": "dynamem_official",
        }
    }
    for raw_label, result in (payload.get("queries") or {}).items():
        if not isinstance(result, dict) or not result.get("present") or result.get("center") is None:
            continue
        label = str(raw_label).strip().lower().replace(" ", "_")
        node_id = f"{label}_1"
        nodes[node_id] = {
            "node_id": node_id,
            "object_id": node_id,
            "class_name": label,
            "parent_id": "floor_0",
            "parent_relation": "on",
            "children": [],
            "center": [float(value) for value in result["center"]],
            "confidence": float(result["similarity"]),
            "source": "dynamem_official",
            "localization_only": True,
        }
        nodes["floor_0"]["children"].append(node_id)
    return {
        "schema_version": "pbd-ag/baseline-scene-graph/v1",
        "graph_id": "dynamem_official",
        "root_id": "floor_0",
        "ground_truth_used": False,
        "evaluation_note": "DynaMem exposes one best localization per query, not instance enumeration.",
        "nodes": nodes,
        "edges": [
            {"source": "floor_0", "target": node_id, "relation": "on"}
            for node_id in nodes["floor_0"]["children"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.expanduser().read_text(encoding="utf-8"))
    graph = convert(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
