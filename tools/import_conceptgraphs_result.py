#!/usr/bin/env python3
"""Convert an official ConceptGraphs pkl.gz result to DREAM's evaluation schema."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


CONCEPTGRAPHS_COMMIT = "93277a02bd89171f8121e84203121cf7af9ebb5d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_for_object(item: dict[str, Any], class_names: list[str]) -> str:
    labels = [str(value) for value in item.get("class_name", []) if str(value)]
    if labels:
        return Counter(labels).most_common(1)[0][0].strip().lower().replace(" ", "_")
    ids = [int(value) for value in item.get("class_id", [])]
    if ids:
        class_id = Counter(ids).most_common(1)[0][0]
        if 0 <= class_id < len(class_names):
            return str(class_names[class_id]).strip().lower().replace(" ", "_")
    return "unknown"


def convert(payload: dict[str, Any]) -> dict[str, Any]:
    objects = payload.get("objects") or []
    class_names = [str(value) for value in payload.get("class_names") or []]
    nodes: dict[str, Any] = {
        "floor_0": {
            "node_id": "floor_0",
            "object_id": "floor_0",
            "class_name": "floor",
            "parent_id": None,
            "parent_relation": None,
            "children": [],
            "source": "conceptgraphs_official",
        }
    }
    counters: dict[str, int] = {}
    for item in objects:
        points = np.asarray(item.get("pcd_np"), dtype=np.float64).reshape(-1, 3)
        points = points[np.all(np.isfinite(points), axis=1)]
        if points.size == 0:
            continue
        label = label_for_object(item, class_names)
        counters[label] = counters.get(label, 0) + 1
        node_id = f"{label}_{counters[label]}"
        nodes[node_id] = {
            "node_id": node_id,
            "object_id": node_id,
            "class_name": label,
            "parent_id": "floor_0",
            "parent_relation": "on",
            "children": [],
            "center": np.median(points, axis=0).astype(float).tolist(),
            "bbox_min": np.percentile(points, 2.0, axis=0).astype(float).tolist(),
            "bbox_max": np.percentile(points, 98.0, axis=0).astype(float).tolist(),
            "confidence": float(np.max(item.get("conf", [0.0]))),
            "num_detections": int(item.get("num_detections", 0)),
            "source": "conceptgraphs_official",
        }
        nodes["floor_0"]["children"].append(node_id)
    return {
        "schema_version": "pbd-ag/baseline-scene-graph/v1",
        "graph_id": "conceptgraphs_official",
        "root_id": "floor_0",
        "ground_truth_used": False,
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
    parser.add_argument("--pinned-commit", default=CONCEPTGRAPHS_COMMIT)
    args = parser.parse_args()
    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    with gzip.open(source, "rb") as stream:
        payload = pickle.load(stream)
    graph = convert(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "pbd-ag/official-baseline-run/v1",
        "method": "conceptgraphs",
        "fidelity": "official",
        "official_commit": str(args.pinned_commit),
        "official_result": str(source),
        "official_result_sha256": sha256(source),
        "converted_scene_graph": str(output),
        "converted_scene_graph_sha256": sha256(output),
        "converted_nodes": len(graph["nodes"]),
        "ground_truth_used": False,
    }
    manifest_path = output.parent / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
