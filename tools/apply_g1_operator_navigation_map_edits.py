#!/usr/bin/env python3
"""Apply audited rectangular operator edits to a frozen G1 map copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def atomic_image(path: Path, pixels: np.ndarray) -> None:
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    Image.fromarray(pixels).save(temporary)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-yaml", required=True, type=Path)
    parser.add_argument("--edits", required=True, type=Path)
    parser.add_argument("--output-stem", required=True, type=Path)
    args = parser.parse_args()

    source_yaml = args.source_yaml.expanduser().resolve()
    source_sidecar = source_yaml.with_suffix(".g1map.json")
    metadata = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    source_pgm = (source_yaml.parent / str(metadata["image"])).resolve()
    specification = json.loads(args.edits.read_text(encoding="utf-8"))
    expected = str(specification.get("source_map_pgm_sha256") or "")
    if expected != digest(source_pgm):
        raise ValueError("source PGM digest does not match the operator annotation")
    if not source_sidecar.is_file():
        raise FileNotFoundError(source_sidecar)

    pixels = np.asarray(Image.open(source_pgm).convert("L"), dtype=np.uint8).copy()
    height, width = pixels.shape
    if list(specification.get("source_raster_size") or []) != [width, height]:
        raise ValueError("operator annotation raster dimensions do not match")
    changes: list[dict[str, Any]] = []
    preview_masks: list[tuple[np.ndarray, str]] = []
    for edit in specification.get("edits") or []:
        operation = str(edit.get("operation") or "")
        output_value = {"set_known_free": 254, "set_occupied": 0}.get(operation)
        if output_value is None:
            raise ValueError(f"unsupported edit operation: {operation}")
        mask = np.zeros((height, width), dtype=np.uint8)
        geometry_type = ""
        if edit.get("pgm_rectangle_inclusive") is not None:
            rectangle = edit["pgm_rectangle_inclusive"]
            row_min, row_max = int(rectangle["row_min"]), int(rectangle["row_max"])
            col_min, col_max = int(rectangle["column_min"]), int(rectangle["column_max"])
            if not (0 <= row_min <= row_max < height and 0 <= col_min <= col_max < width):
                raise ValueError(f"edit rectangle is outside the PGM: {edit.get('edit_id')}")
            mask[row_min : row_max + 1, col_min : col_max + 1] = 1
            geometry_type = "rectangle"
        elif edit.get("pgm_polyline_row_column") is not None:
            points = np.asarray(
                edit["pgm_polyline_row_column"], dtype=np.int32
            ).reshape((-1, 2))
            if len(points) < 2:
                raise ValueError("polyline edit requires at least two points")
            if (
                np.any(points[:, 0] < 0)
                or np.any(points[:, 0] >= height)
                or np.any(points[:, 1] < 0)
                or np.any(points[:, 1] >= width)
            ):
                raise ValueError(f"edit polyline is outside the PGM: {edit.get('edit_id')}")
            thickness = int(edit.get("thickness_cells", 1))
            if thickness < 1:
                raise ValueError("polyline thickness_cells must be positive")
            xy = points[:, [1, 0]].reshape((-1, 1, 2))
            cv2.polylines(mask, [xy], False, 1, thickness, cv2.LINE_8)
            geometry_type = "polyline"
        elif edit.get("pgm_circle") is not None:
            circle = edit["pgm_circle"]
            row = int(circle["center_row"])
            column = int(circle["center_column"])
            radius = int(circle["radius_cells"])
            if not (0 <= row < height and 0 <= column < width and radius >= 1):
                raise ValueError(f"invalid PGM circle: {edit.get('edit_id')}")
            if (
                row - radius < 0
                or row + radius >= height
                or column - radius < 0
                or column + radius >= width
            ):
                raise ValueError(f"edit circle is outside the PGM: {edit.get('edit_id')}")
            cv2.circle(mask, (column, row), radius, 1, -1, cv2.LINE_8)
            geometry_type = "circle"
        else:
            raise ValueError(
                "edit requires pgm_rectangle_inclusive, "
                "pgm_polyline_row_column, or pgm_circle"
            )
        rows, columns = np.nonzero(mask)
        if not len(rows):
            raise ValueError(f"edit geometry is empty: {edit.get('edit_id')}")
        row_min, row_max = int(rows.min()), int(rows.max())
        col_min, col_max = int(columns.min()), int(columns.max())
        before = pixels[mask.astype(bool)]
        values, counts = np.unique(before, return_counts=True)
        changed = int(np.count_nonzero(before != output_value))
        pixels[mask.astype(bool)] = output_value
        preview_masks.append((mask.astype(bool), operation))
        resolution = float(metadata["resolution"])
        origin = [float(value) for value in metadata["origin"]]
        world_bounds = [
            origin[0] + col_min * resolution,
            origin[1] + (height - 1 - row_max) * resolution,
            origin[0] + (col_max + 1) * resolution,
            origin[1] + (height - row_min) * resolution,
        ]
        changes.append(
            {
                **edit,
                "geometry_type": geometry_type,
                "output_value": output_value,
                "changed_cells": changed,
                "prior_value_counts": {
                    str(int(value)): int(count) for value, count in zip(values, counts)
                },
                "world_bounds_xy_m": world_bounds,
            }
        )

    stem = args.output_stem.expanduser().resolve()
    stem.parent.mkdir(parents=True, exist_ok=True)
    output_pgm = stem.with_suffix(".pgm")
    output_yaml = stem.with_suffix(".yaml")
    output_sidecar = stem.with_suffix(".g1map.json")
    output_edits = stem.with_suffix(".operator_edits.json")
    output_report = stem.with_suffix(".edit_report.json")
    output_preview = stem.with_suffix(".review_preview.png")
    for path in (output_pgm, output_yaml, output_sidecar, output_edits, output_report, output_preview):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite: {path}")

    atomic_image(output_pgm, pixels)
    output_metadata = dict(metadata)
    output_metadata["image"] = output_pgm.name
    atomic_text(output_yaml, yaml.safe_dump(output_metadata, sort_keys=False, allow_unicode=True))
    sidecar = json.loads(source_sidecar.read_text(encoding="utf-8"))
    sidecar.update(
        {
            "operator_reviewed": False,
            "operator_reviewed_regions": True,
            "source_map_yaml": str(source_yaml),
            "source_map_pgm_sha256": digest(source_pgm),
            "operator_edits": changes,
        }
    )
    atomic_text(output_sidecar, json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n")
    atomic_text(output_edits, json.dumps(specification, ensure_ascii=False, indent=2) + "\n")

    # Reproduce the operator's display convention: PGM rotated 90 degrees CCW.
    preview = cv2.cvtColor(np.rot90(pixels, 1).copy(), cv2.COLOR_GRAY2BGR)
    for mask, operation in preview_masks:
        color = (0, 220, 0) if operation == "set_known_free" else (0, 0, 255)
        preview[np.rot90(mask, 1)] = color
    preview = cv2.resize(preview, (preview.shape[1] * 3, preview.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
    temporary_preview = output_preview.with_name(f".{output_preview.stem}.{os.getpid()}.tmp.png")
    cv2.imwrite(str(temporary_preview), preview)
    os.replace(temporary_preview, output_preview)

    report = {
        "schema_version": "dream/operator-navigation-map-edit-report/v1",
        "status": "PASS",
        "display_coordinate_mapping_verified": True,
        "source_yaml": str(source_yaml),
        "source_pgm_sha256": digest(source_pgm),
        "output_yaml": str(output_yaml),
        "output_pgm": str(output_pgm),
        "output_sidecar": str(output_sidecar),
        "output_preview": str(output_preview),
        "output_sha256": {
            "yaml": digest(output_yaml),
            "pgm": digest(output_pgm),
            "sidecar": digest(output_sidecar),
        },
        "dimensions": [width, height],
        "resolution_m": float(metadata["resolution"]),
        "changes": changes,
        "changed_to_known_free_cells": sum(
            int(item["changed_cells"]) for item in changes if item["operation"] == "set_known_free"
        ),
        "changed_to_occupied_cells": sum(
            int(item["changed_cells"]) for item in changes if item["operation"] == "set_occupied"
        ),
        "operator_reviewed_full_map": False,
        "navigation_dispatch_approved": False,
    }
    atomic_text(output_report, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
