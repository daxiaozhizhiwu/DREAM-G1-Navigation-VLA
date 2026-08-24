#!/usr/bin/env python3
"""Verify the immutable reviewed coarse input used by the G1 demo."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def object_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [value for value in payload if isinstance(value, dict)]
    if isinstance(payload, dict):
        values = payload.get("objects")
        if isinstance(values, list):
            return [value for value in values if isinstance(value, dict)]
    return []


def read_pgm_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        if handle.readline().strip() != b"P5":
            raise ValueError(f"not a binary PGM: {path}")
        line = handle.readline()
        while line.startswith(b"#"):
            line = handle.readline()
        width, height = (int(value) for value in line.split())
        if int(handle.readline()) != 255:
            raise ValueError(f"unsupported PGM maximum value: {path}")
    return width, height


def verify_bundle(bundle_path: Path) -> dict[str, Any]:
    bundle_path = bundle_path.expanduser().resolve()
    bundle = load_json(bundle_path)
    if bundle.get("schema_version") != "dream/g1-demo-frozen-coarse-bundle/v1":
        raise ValueError("unsupported frozen-coarse bundle schema")

    integrity: dict[str, Any] = {}
    errors: list[str] = []
    for name, spec in (bundle.get("artifacts") or {}).items():
        path = Path(str(spec.get("path") or "")).expanduser().resolve()
        expected = str(spec.get("sha256") or "")
        actual = sha256(path) if path.is_file() else ""
        ok = bool(expected and actual == expected)
        integrity[str(name)] = {
            "path": str(path),
            "exists": path.is_file(),
            "expected_sha256": expected,
            "actual_sha256": actual,
            "ok": ok,
        }
        if not ok:
            errors.append(f"artifact integrity failed: {name}")

    objects_path = Path(bundle["artifacts"]["scene_objects_json"]["path"])
    objects = object_records(load_json(objects_path))
    counts = Counter(str(obj.get("class_name") or "") for obj in objects)
    table_ids = sorted(
        str(obj.get("object_id") or "")
        for obj in objects
        if str(obj.get("class_name") or "") == "table"
    )
    expected_inventory = bundle.get("reviewed_inventory") or {}
    if dict(sorted(counts.items())) != dict(
        sorted((expected_inventory.get("class_counts") or {}).items())
    ):
        errors.append("reviewed class inventory differs from frozen contract")
    if table_ids != sorted(expected_inventory.get("table_ids") or []):
        errors.append("reviewed table IDs differ from frozen contract")

    navigation = bundle.get("navigation_map") or {}
    yaml_path = Path(str(navigation.get("yaml") or "")).expanduser().resolve()
    map_validation: dict[str, Any] = {
        "declared_status": navigation.get("status"),
        "reasons": list(navigation.get("reasons") or []),
        "yaml": str(yaml_path),
    }
    if yaml_path.is_file():
        map_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        pgm_path = (yaml_path.parent / str(map_yaml.get("image") or "")).resolve()
        width, height = read_pgm_size(pgm_path)
        resolution = float(map_yaml["resolution"])
        origin = [float(value) for value in map_yaml["origin"]]
        pgm_digest = sha256(pgm_path)
        bounds = [
            origin[0],
            origin[1],
            origin[0] + width * resolution,
            origin[1] + height * resolution,
        ]
        outside_tables: list[str] = []
        for obj in objects:
            if str(obj.get("class_name") or "") != "table":
                continue
            center = obj.get("center") or []
            if len(center) < 2:
                outside_tables.append(str(obj.get("object_id") or ""))
                continue
            x, y = float(center[0]), float(center[1])
            if not (bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]):
                outside_tables.append(str(obj.get("object_id") or ""))
        map_validation.update(
            {
                "pgm": str(pgm_path),
                "pgm_sha256": pgm_digest,
                "pgm_integrity_ok": pgm_digest
                == str(navigation.get("source_pgm_sha256") or ""),
                "width": width,
                "height": height,
                "resolution_m": resolution,
                "bounds_xyxy_m": bounds,
                "outside_reviewed_table_ids": outside_tables,
            }
        )
        if outside_tables:
            errors.append("reviewed tables lie outside LiDAR navigation map")
        if not map_validation["pgm_integrity_ok"]:
            errors.append("LiDAR navigation PGM differs from frozen source")
        metadata_path = Path(
            str(navigation.get("source_metadata") or "")
        ).expanduser().resolve()
        if metadata_path.is_file():
            metadata = load_json(metadata_path)
            robot = metadata.get("robot_xyt") or []
            robot_inside = bool(
                len(robot) >= 2
                and bounds[0] <= float(robot[0]) <= bounds[2]
                and bounds[1] <= float(robot[1]) <= bounds[3]
            )
            alignment = metadata.get("semantic_alignment") or {}
            map_validation.update(
                {
                    "final_robot_xyt": robot,
                    "final_robot_inside_bounds": robot_inside,
                    "lidar_semantic_alignment_valid": alignment.get("valid") is True,
                    "lidar_semantic_alignment_reason": alignment.get("reason"),
                }
            )
            if not robot_inside:
                errors.append("final robot pose lies outside LiDAR navigation map")
            if alignment.get("valid") is not True:
                errors.append("LiDAR-to-semantic alignment gate is not valid")
    else:
        map_validation["available"] = False

    intent = bundle.get("operator_demo_intent") or {}
    target_contract_ready = bool(
        intent.get("gate_passed") is True
        and int(intent.get("actual_reviewed_table_count") or 0) == len(table_ids)
    )
    return {
        "schema_version": "dream/g1-demo-frozen-coarse-verification/v1",
        "ok": not errors,
        "coarse_artifacts_integrity_ok": all(
            value.get("ok") is True for value in integrity.values()
        ),
        "coarse_mapping_disabled": True,
        "bundle": str(bundle_path),
        "bundle_id": bundle.get("bundle_id"),
        "object_count": len(objects),
        "class_counts": dict(sorted(counts.items())),
        "table_ids": table_ids,
        "operator_demo_intent": intent,
        "fine_target_contract_ready": target_contract_ready,
        "navigation_ready": bool(
            navigation.get("status") == "ready"
            and not map_validation.get("outside_reviewed_table_ids")
        ),
        "navigation_map": map_validation,
        "integrity": integrity,
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--require-demo-ready", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = verify_bundle(Path(args.bundle))
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(output)
    print(text, end="")
    if not report["coarse_artifacts_integrity_ok"]:
        return 2
    if args.require_demo_ready and not (
        report["fine_target_contract_ready"] and report["navigation_ready"]
    ):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
