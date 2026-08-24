#!/usr/bin/env python3
"""Rebuild simulation GT with explicit taxonomy fixes without altering an episode.

Episode config snapshots are immutable by design.  When a post-run taxonomy
audit finds a missing class alias, this tool writes a separate revised GT and
evaluation directory so both the original and corrected protocols remain
traceable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from dream.simulation.ground_truth import (
    build_ground_truth_scene_graph,
    evaluate_scene_graph,
)


def names(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def parse_aliases(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Alias must be SOURCE=TARGET: {value}")
        source, target = (item.strip() for item in value.split("=", 1))
        if not source or not target:
            raise ValueError(f"Alias must be SOURCE=TARGET: {value}")
        result[source] = target
    return result


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--class-alias", action="append", default=[])
    parser.add_argument("--min-bbox-overlap-over-smaller", type=float, default=0.30)
    args = parser.parse_args()

    episode = args.episode_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    manifest = json.loads((episode / "episode_manifest.json").read_text(encoding="utf-8"))
    snapshot = Path(
        str(manifest.get("config_snapshot_path") or episode / "config_snapshot.yaml")
    ).expanduser()
    config = yaml.safe_load(snapshot.read_text(encoding="utf-8")) or {}
    taxonomy = config.get("taxonomy") or {}
    evaluation = config.get("evaluation") or {}
    aliases = {
        str(source): str(target)
        for source, target in (taxonomy.get("class_aliases") or {}).items()
    }
    alias_overrides = parse_aliases(args.class_alias)
    aliases.update(alias_overrides)
    fixture_classes = names(taxonomy.get("fixture_classes"))
    evaluated_classes = names(taxonomy.get("evaluated_classes"))
    object_summary = json.loads(
        (episode / "01_capture/omnigibson_objects.json").read_text(encoding="utf-8")
    )
    ground_truth = build_ground_truth_scene_graph(
        object_summary,
        fixture_classes=fixture_classes,
        evaluated_classes=evaluated_classes,
        graph_id=f"{manifest['episode_id']}::ground_truth::revised_taxonomy",
        aggregate_fixture_classes=names(
            evaluation.get("ground_truth_aggregate_fixture_classes")
        ),
        fixture_assembly_xy_gap_m=float(
            evaluation.get("ground_truth_fixture_assembly_xy_gap_m", 0.15)
        ),
        fixture_assembly_max_yaw_difference_deg=float(
            evaluation.get(
                "ground_truth_fixture_assembly_max_yaw_difference_deg",
                20.0,
            )
        ),
        max_fixture_horizontal_span_m=(
            float(evaluation["ground_truth_max_fixture_horizontal_span_m"])
            if evaluation.get("ground_truth_max_fixture_horizontal_span_m") is not None
            else None
        ),
        class_aliases=aliases,
    )
    predicted = json.loads(
        (episode / "03_scene_graph/scene_graph.json").read_text(encoding="utf-8")
    )
    max_center_distance_m = float(evaluation.get("max_center_distance_m", 1.0))
    strict = evaluate_scene_graph(
        predicted,
        ground_truth,
        classes=evaluated_classes,
        max_center_distance_m=max_center_distance_m,
    )
    geometry_aware = evaluate_scene_graph(
        predicted,
        ground_truth,
        classes=evaluated_classes,
        max_center_distance_m=max_center_distance_m,
        min_bbox_overlap_over_smaller=args.min_bbox_overlap_over_smaller,
    )
    audit = {
        "schema_version": "dream/revised_taxonomy_evaluation/v1",
        "episode": str(episode),
        "immutable_config_snapshot": str(snapshot.resolve()),
        "original_aliases": taxonomy.get("class_aliases") or {},
        "alias_overrides": alias_overrides,
        "resolved_aliases": aliases,
        "ground_truth_used_by_algorithm": False,
        "note": (
            "Post-run evaluation-only taxonomy correction. The original episode "
            "snapshot and canonical metrics remain unchanged."
        ),
    }
    write_json(output / "scene_graph_gt.json", ground_truth)
    write_json(output / "scene_graph_metrics_strict.json", strict)
    write_json(output / "scene_graph_metrics_geometry_aware.json", geometry_aware)
    write_json(output / "taxonomy_revision_audit.json", audit)
    print(
        json.dumps(
            {
                "ground_truth_nodes": len(ground_truth.get("nodes") or {}) - 1,
                "strict": strict["node_detection"],
                "geometry_aware": geometry_aware["node_detection"],
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
