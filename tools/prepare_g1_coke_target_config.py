#!/usr/bin/env python3
"""Bind fine-detected Coke-can IDs and live 640x360 masks to coke_can_v1."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402


DEFAULT_ALIASES = {
    "coke can",
    "coca cola can",
    "coca-cola can",
    "cola can",
    "soda can",
    "soft drink can",
    "beverage can",
    "can of coke",
}


def canonical(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", "-").split()).replace("-", " ")


def safe_filename(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    if not result:
        raise ValueError(f"object id cannot form a safe mask filename: {value!r}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-graph", required=True, type=Path)
    parser.add_argument("--operation-masks-dir", required=True, type=Path)
    parser.add_argument(
        "--asset-registry",
        type=Path,
        default=ROOT / "configs/twin/assets.coke_can_demo.json",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-objects", type=int, default=2)
    parser.add_argument("--max-objects", type=int, default=3)
    parser.add_argument("--expected-width", type=int, default=640)
    parser.add_argument("--expected-height", type=int, default=360)
    parser.add_argument(
        "--extra-class-alias",
        action="append",
        default=[],
        help="Additional exact fine-detection class accepted as a Coke can.",
    )
    args = parser.parse_args()
    if args.min_objects < 1 or args.max_objects < args.min_objects:
        parser.error("invalid object-count range")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite target config: {args.output}")
    return args


def nodes_from_graph(payload: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = payload.get("nodes")
    if isinstance(nodes, dict):
        return [dict(value) for value in nodes.values() if isinstance(value, dict)]
    if isinstance(nodes, list):
        return [dict(value) for value in nodes if isinstance(value, dict)]
    raise ValueError("scene graph has no nodes dictionary/list")


def main() -> int:
    args = parse_args()
    graph_path = args.scene_graph.expanduser().resolve()
    mask_root = args.operation_masks_dir.expanduser().resolve()
    if not graph_path.is_file() or not mask_root.is_dir():
        raise FileNotFoundError("scene graph or operation mask directory is missing")
    registry = AssetRegistry.load(args.asset_registry)
    asset = registry.get("coke_can_v1")
    asset.require_production_ready()
    assert asset.registration_mesh is not None

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    aliases = DEFAULT_ALIASES | {canonical(value) for value in args.extra_class_alias}
    selected = [
        node
        for node in nodes_from_graph(graph)
        if canonical(node.get("class_name") or node.get("semantic_class")) in aliases
    ]
    selected.sort(key=lambda node: str(node.get("object_id") or node.get("node_id") or ""))
    if not args.min_objects <= len(selected) <= args.max_objects:
        raise ValueError(
            f"expected {args.min_objects}..{args.max_objects} Coke cans, found {len(selected)}"
        )

    targets: list[dict[str, Any]] = []
    for node in selected:
        object_id = str(node.get("object_id") or node.get("node_id") or "")
        if not object_id:
            raise ValueError("selected Coke-can node has no persistent object_id")
        mask_path = mask_root / f"{safe_filename(object_id)}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(
                f"live operation mask missing for {object_id!r}: {mask_path}"
            )
        if mask.shape != (args.expected_height, args.expected_width):
            raise ValueError(
                f"mask {mask_path} shape {mask.shape} != "
                f"{(args.expected_height, args.expected_width)}"
            )
        pixels = int(np.count_nonzero(mask))
        if pixels < 80:
            raise ValueError(f"mask {mask_path} contains only {pixels} foreground pixels")
        target: dict[str, Any] = {
            "object_id": object_id,
            "asset_id": asset.asset_id,
            "mesh_path": str(asset.registration_mesh),
            "initial_mask_path": str(mask_path),
            "mask_foreground_pixels": pixels,
            "fine_detection_class": node.get("class_name"),
            "parent_id": node.get("parent_id"),
        }
        center = node.get("center")
        bbox_min = node.get("bbox_min")
        if (
            isinstance(center, list)
            and len(center) == 3
            and isinstance(bbox_min, list)
            and len(bbox_min) == 3
        ):
            target["initial_map_bottom_center_m"] = [
                float(center[0]),
                float(center[1]),
                float(bbox_min[2]),
            ]
        targets.append(target)

    result = {
        "schema_version": "dream/g1-foundationpose-targets/v1",
        "source_scene_graph": str(graph_path),
        "asset_registry": str(args.asset_registry.expanduser().resolve()),
        "targets": targets,
        "identity_contract": (
            "persistent fine-detection object_id and a different real first-frame "
            "instance mask for every physical can"
        ),
        "ground_truth_consumed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
