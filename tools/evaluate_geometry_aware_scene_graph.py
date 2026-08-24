#!/usr/bin/env python3
"""Write a supplementary center-or-3D-overlap scene-graph evaluation.

The canonical strict center-distance metric remains unchanged.  This tool is
intended for elongated fixtures whose observed local fragment can overlap the
correct instance while its fragment center lies far from the full asset center.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dream.simulation.ground_truth import evaluate_scene_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted", required=True, type=Path)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--classes", required=True, help="Comma-separated evaluated classes.")
    parser.add_argument("--max-center-distance-m", type=float, default=1.0)
    parser.add_argument("--min-bbox-overlap-over-smaller", type=float, default=0.30)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def main() -> None:
    args = parse_args()
    classes = [item.strip() for item in args.classes.split(",") if item.strip()]
    metrics = evaluate_scene_graph(
        load_json(args.predicted),
        load_json(args.ground_truth),
        classes=classes,
        max_center_distance_m=args.max_center_distance_m,
        min_bbox_overlap_over_smaller=args.min_bbox_overlap_over_smaller,
    )
    metrics["protocol_note"] = (
        "Supplementary geometry-aware evaluation; the canonical strict "
        "center-distance result remains in scene_graph_metrics.json."
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(metrics["node_detection"], ensure_ascii=False))
    print(output)


if __name__ == "__main__":
    main()
