#!/usr/bin/env python3
"""Validate multi-scene DREAM profiles without launching OmniGibson."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.simulation import (  # noqa: E402
    load_dynamic_schedule,
    load_experiment_config,
    parse_class_depth_consistency_ratios,
    parse_class_projected_area_ratios,
)


DEFAULT_PROFILES = [
    ROOT / "configs/simulation/hotel_suite_large_full_pipeline.yaml",
    ROOT / "configs/simulation/house_single_floor_full_pipeline.yaml",
    ROOT / "configs/simulation/restaurant_brunch_full_pipeline.yaml",
    ROOT / "configs/simulation/grocery_store_cafe_full_pipeline.yaml",
]


def names(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def canonical_name(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def resolve_repo_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def scene_registry(scene_root: Path, scene: str) -> tuple[dict[str, Any], dict[str, str]]:
    source = scene_root / scene / "json" / f"{scene}_best.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    init_info = payload["objects_info"]["init_info"]
    categories = {
        str(object_id): str((item.get("args") or {}).get("category") or "")
        for object_id, item in init_info.items()
    }
    return payload, categories


def validate_profile(profile: Path, scene_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    config = load_experiment_config(profile)
    simulation = config.get("simulation") or {}
    taxonomy = config.get("taxonomy") or {}
    mapping = config.get("mapping") or {}
    inspection = config.get("inspection") or {}
    evaluation = config.get("evaluation") or {}
    scene = str(simulation.get("scene") or "")
    scene_source = scene_root / scene / "json" / f"{scene}_best.json"
    categories: dict[str, str] = {}
    if not scene_source.is_file():
        errors.append(f"missing OmniGibson scene: {scene_source}")
    else:
        _, categories = scene_registry(scene_root, scene)

    class_file = resolve_repo_path(taxonomy.get("class_file"))
    classes: list[str] = []
    if not class_file.is_file():
        errors.append(f"missing class file: {class_file}")
    else:
        classes = [
            line.strip()
            for line in class_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    queries = names(mapping.get("queries"))
    missing_queries = sorted(set(classes) - set(queries))
    if missing_queries:
        errors.append(f"class file entries absent from mapping.queries: {missing_queries}")
    fixtures = names(taxonomy.get("fixture_classes"))
    targets = names(inspection.get("target_fixture_classes") or fixtures)
    class_aliases = {
        str(source).strip().lower().replace("_", " "): str(target).strip().lower().replace(
            "_", " "
        )
        for source, target in (taxonomy.get("class_aliases") or {}).items()
    }
    if not set(targets).issubset(fixtures):
        errors.append("inspection target_fixture_classes must be a subset of fixture_classes")
    target_names = {canonical_name(item) for item in targets}

    raw_default_projected_area_ratio = inspection.get(
        "min_projected_support_area_ratio", 0.08
    )
    try:
        default_projected_area_ratio = float(
            raw_default_projected_area_ratio
        )
    except (TypeError, ValueError):
        default_projected_area_ratio = None
        errors.append(
            "inspection.min_projected_support_area_ratio must be a finite "
            "ratio in [0, 1]"
        )
    else:
        if (
            not math.isfinite(default_projected_area_ratio)
            or not 0.0 <= default_projected_area_ratio <= 1.0
        ):
            errors.append(
                "inspection.min_projected_support_area_ratio must be a "
                "finite ratio in [0, 1]"
            )

    try:
        class_projected_area_ratios = parse_class_projected_area_ratios(
            inspection.get(
                "class_min_projected_support_area_ratio", ""
            )
        )
    except ValueError as exc:
        class_projected_area_ratios = {}
        errors.append(
            "invalid inspection class projected-area thresholds: "
            f"{exc}"
        )
    unknown_projected_area_classes = sorted(
        set(class_projected_area_ratios) - target_names
    )
    if unknown_projected_area_classes:
        errors.append(
            "inspection class_min_projected_support_area_ratio keys must be "
            "active target_fixture_classes: "
            f"{unknown_projected_area_classes}"
        )

    raw_default_depth_ratio = inspection.get(
        "min_depth_consistent_surface_ratio", 0.35
    )
    try:
        default_depth_ratio = float(raw_default_depth_ratio)
    except (TypeError, ValueError):
        default_depth_ratio = None
        errors.append(
            "inspection.min_depth_consistent_surface_ratio must be a finite ratio in [0, 1]"
        )
    else:
        if not math.isfinite(default_depth_ratio) or not 0.0 <= default_depth_ratio <= 1.0:
            errors.append(
                "inspection.min_depth_consistent_surface_ratio must be a finite ratio in [0, 1]"
            )

    try:
        class_depth_ratios = parse_class_depth_consistency_ratios(
            inspection.get("class_min_depth_consistent_surface_ratio", "")
        )
    except ValueError as exc:
        class_depth_ratios = {}
        errors.append(f"invalid inspection class depth consistency thresholds: {exc}")
    unknown_depth_ratio_classes = sorted(set(class_depth_ratios) - target_names)
    if unknown_depth_ratio_classes:
        errors.append(
            "inspection class_min_depth_consistent_surface_ratio keys must be "
            "active target_fixture_classes: "
            f"{unknown_depth_ratio_classes}"
        )

    schedule_path = None
    placements = 0
    schedule_value = evaluation.get("dynamic_object_schedule")
    if schedule_value:
        schedule_path = resolve_repo_path(schedule_value)
        if not schedule_path.is_file():
            errors.append(f"missing dynamic object schedule: {schedule_path}")
        else:
            try:
                schedule = load_dynamic_schedule(schedule_path)
            except Exception as exc:
                errors.append(f"invalid dynamic object schedule: {exc}")
            else:
                for object_id, item in schedule["objects"].items():
                    initial = item.get("initial") or {}
                    placement = initial.get("surface_placement")
                    if not placement:
                        continue
                    placements += 1
                    parent_id = str(placement.get("parent_id") or "")
                    if parent_id not in categories:
                        errors.append(f"{object_id}: unknown support parent {parent_id}")
                    expected = str(initial.get("parent_class_name") or "").replace("_", " ")
                    actual = categories.get(parent_id, "").replace("_", " ")
                    if expected and actual and expected != actual:
                        errors.append(
                            f"{object_id}: parent class mismatch, configured={expected}, scene={actual}"
                        )
                    canonical_actual = class_aliases.get(actual, actual)
                    if canonical_actual and canonical_actual not in targets:
                        warnings.append(
                            f"{object_id}: support class '{actual}' (canonical "
                            f"'{canonical_actual}') is not an active inspection target"
                        )

    return {
        "profile": str(profile),
        "scene": scene,
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "scene_object_count": len(categories),
        "fixture_classes": fixtures,
        "inspection_target_classes": targets,
        "inspection_projected_area_thresholds": {
            "global_default": default_projected_area_ratio,
            "class_overrides": class_projected_area_ratios,
        },
        "inspection_depth_consistency_thresholds": {
            "global_default": default_depth_ratio,
            "class_overrides": class_depth_ratios,
        },
        "class_file": str(class_file),
        "dynamic_object_schedule": str(schedule_path) if schedule_path else None,
        "relative_surface_placements": placements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="*", default=[str(path) for path in DEFAULT_PROFILES])
    parser.add_argument(
        "--scene-root",
        default="/home/dream/omnigibson_data/behavior-1k-assets/scenes",
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    records = [
        validate_profile(Path(value).expanduser().resolve(), Path(args.scene_root).expanduser().resolve())
        for value in args.profiles
    ]
    payload = {
        "schema_version": "pbd-ag/simulation-profile-validation/v1",
        "ok": all(record["ok"] for record in records),
        "profiles": records,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).expanduser().resolve().write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
