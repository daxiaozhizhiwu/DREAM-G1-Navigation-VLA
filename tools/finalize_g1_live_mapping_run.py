#!/usr/bin/env python3
"""Finalize a G1 live mapping output directory and build its scene graph."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
DEFAULT_CLASS_FILE = ROOT / "configs" / "scene_graph" / "household_classes.txt"

from dream.scene_graph.persistent_registry import update_persistent_registry  # noqa: E402
from dream.scene_graph.online_fixture_reconciliation import (  # noqa: E402
    OnlineFixtureReconciliationConfig,
    reconcile_online_fixture_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="G1 live mapping output directory.")
    parser.add_argument(
        "--scene-graph-output-dir",
        default="",
        help="Scene graph output directory. Defaults to DREAM/relation_result/g1_<run_id>.",
    )
    parser.add_argument("--scene-graph-classes", default=str(DEFAULT_CLASS_FILE))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--disable-persistent-registry", action="store_true")
    parser.add_argument(
        "--reconcile-online-fixtures",
        action="store_true",
        help=(
            "Replace final batch fixture instances with current confirmed online "
            "fixture tracks while retaining reusable batch geometry."
        ),
    )
    parser.add_argument(
        "--online-fixture-graph",
        default="",
        help=(
            "Online fixture graph JSON. Defaults to "
            "<output-dir>/fixture_scene_graph_latest.json."
        ),
    )
    parser.add_argument(
        "--online-fixture-classes",
        default="",
        help="Comma-separated fixture classes whose online IDs are authoritative.",
    )
    parser.add_argument(
        "--online-fixture-match-center-distance",
        type=float,
        default=1.60,
    )
    parser.add_argument(
        "--online-fixture-min-footprint-overlap",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--merge-duplicate-online-fixtures",
        action="store_true",
        help=(
            "Apply conservative GT-free global reconciliation to same-class "
            "online tracks using 3D IoU, observation Jaccard, and position history."
        ),
    )
    parser.add_argument(
        "--retain-unmatched-batch-fixtures",
        action="store_true",
        help=(
            "Retain sensor-only batch fixtures that cannot be assigned to an "
            "online track. Use this only as a frozen scene-level reconciliation "
            "policy; retained instances remain subject to the same extraction "
            "and evaluation gates as every method."
        ),
    )
    parser.add_argument("--persistent-registry-path", default="")
    parser.add_argument(
        "--persistent-static-classes",
        default="cabinet,fridge,refrigerator,television,table,desk,door,shelf,bed",
    )
    parser.add_argument("--persistent-movable-classes", default="towel,cup,chair,box")
    parser.add_argument("--persistent-match-center-distance", type=float, default=0.75)
    parser.add_argument("--persistent-match-min-iou", type=float, default=0.15)
    parser.add_argument("--persistent-static-remove-after-misses", type=int, default=999)
    parser.add_argument("--persistent-movable-remove-after-misses", type=int, default=3)
    parser.add_argument("--min-similarity", type=float, default=0.09)
    parser.add_argument("--class-min-similarity", default="")
    parser.add_argument("--class-prompt-aliases", default="")
    parser.add_argument("--min-score-margin", type=float, default=0.01)
    parser.add_argument("--competitive-class-assignment", action="store_true")
    parser.add_argument(
        "--competition-class-names",
        default="",
        help="Competition-only semantic labels forwarded to the batch extractor.",
    )
    parser.add_argument("--dbscan-eps", type=float, default=0.22)
    parser.add_argument("--dbscan-min-samples", type=int, default=10)
    parser.add_argument("--min-points-per-object", type=int, default=25)
    parser.add_argument("--class-dbscan-eps", default="")
    parser.add_argument("--class-dbscan-min-samples", default="")
    parser.add_argument("--class-min-points-per-object", default="")
    parser.add_argument("--class-min-height-m", default="")
    parser.add_argument("--class-min-horizontal-span-m", default="")
    parser.add_argument("--class-min-horizontal-minor-span-m", default="")
    parser.add_argument("--class-max-horizontal-span-m", default="")
    parser.add_argument("--class-max-horizontal-minor-span-m", default="")
    parser.add_argument("--class-max-bbox-min-z-m", default="")
    parser.add_argument("--class-split-max-horizontal-span-m", default="")
    parser.add_argument("--class-split-min-gap-m", default="")
    parser.add_argument("--horizontal-slab-classes", default="")
    parser.add_argument("--vertical-panel-classes", default="")
    parser.add_argument("--large-object-merge-center-distance", type=float, default=0.0)
    parser.add_argument("--pose-ghost-suppression", action="store_true")
    parser.add_argument("--pose-ghost-center-distance", type=float, default=1.5)
    parser.add_argument("--pose-ghost-minor-axis-distance", type=float, default=1.25)
    parser.add_argument("--pose-ghost-vertical-overlap", type=float, default=0.55)
    parser.add_argument("--pose-ghost-classes", default="fridge,refrigerator")
    parser.add_argument("--use-object-association", action="store_true")
    parser.add_argument("--association-spatial-weight", type=float, default=1.0)
    parser.add_argument("--association-visual-weight", type=float, default=0.35)
    parser.add_argument("--association-text-weight", type=float, default=0.15)
    parser.add_argument("--association-min-overall-similarity", type=float, default=0.35)
    parser.add_argument("--association-min-visual-similarity", type=float, default=0.55)
    parser.add_argument("--association-max-center-distance", type=float, default=0.75)
    parser.add_argument("--association-min-iou", type=float, default=0.05)
    parser.add_argument("--association-large-object-long-range", action="store_true")
    parser.add_argument(
        "--association-large-object-classes",
        default="cabinet,fridge,refrigerator,television,table,desk,door,shelf,bed",
    )
    parser.add_argument("--association-large-object-max-center-distance", type=float, default=4.5)
    parser.add_argument("--association-large-object-min-visual-similarity", type=float, default=0.82)
    parser.add_argument("--association-large-object-min-vertical-overlap", type=float, default=0.55)
    parser.add_argument("--association-large-object-min-extent-similarity", type=float, default=0.45)
    parser.add_argument("--association-fragment-merge", action="store_true")
    parser.add_argument("--association-fragment-classes", default="bed,table,desk")
    parser.add_argument("--association-fragment-max-axis-gap", type=float, default=0.55)
    parser.add_argument("--association-fragment-min-cross-axis-overlap", type=float, default=0.60)
    parser.add_argument("--association-fragment-min-vertical-overlap", type=float, default=0.10)
    parser.add_argument("--association-fragment-min-visual-similarity", type=float, default=0.75)
    parser.add_argument("--use-mllm-verify", action="store_true")
    parser.add_argument("--mllm-provider", default="deepseek", choices=["deepseek", "qwen", "openai"])
    parser.add_argument("--mllm-model", default="deepseek-v4-pro")
    parser.add_argument("--mllm-base-url", default="")
    parser.add_argument("--mllm-input-scope", default="all_extracted", choices=["owl_kept", "all_extracted"])
    parser.add_argument("--mllm-max-objects", type=int, default=0)
    parser.add_argument("--mllm-include-classes", default="")
    parser.add_argument("--mllm-max-frames-per-object", type=int, default=2)
    parser.add_argument("--mllm-min-positive-votes", type=int, default=1)
    parser.add_argument("--mllm-confidence-threshold", type=float, default=0.55)
    parser.add_argument("--mllm-timeout-sec", type=int, default=90)
    parser.add_argument(
        "--mllm-keep-unverified",
        action="store_true",
        help="Deprecated compatibility flag. Inconclusive mLLM objects are kept by default.",
    )
    parser.add_argument(
        "--mllm-drop-unverified",
        action="store_true",
        help="Drop objects when mLLM cannot verify them. Use only after the endpoint is confirmed working.",
    )
    parser.add_argument("--no-rerun-overlay", action="store_true")
    return parser.parse_args()


def run_command(cmd: list[str], log_prefix: Path) -> None:
    print("[finalize]", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    log_prefix.with_suffix(".command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    log_prefix.with_suffix(".stdout.log").write_text(proc.stdout, encoding="utf-8")
    log_prefix.with_suffix(".stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.stdout:
        print(proc.stdout)
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed with code {proc.returncode}: {' '.join(cmd)}")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not output_dir.exists():
        raise FileNotFoundError(f"Missing output directory: {output_dir}")

    map_path = output_dir / "semantic_map.pkl"
    if not map_path.exists():
        map_path = output_dir / "semantic_map_live.pkl"
    if not map_path.exists():
        raise FileNotFoundError(f"Missing semantic_map.pkl or semantic_map_live.pkl in {output_dir}")

    scene_graph_dir = (
        Path(args.scene_graph_output_dir).expanduser().resolve()
        if args.scene_graph_output_dir
        else ROOT / "relation_result" / f"g1_{output_dir.name}"
    )
    scene_graph_dir.mkdir(parents=True, exist_ok=True)

    build_cmd = [
        sys.executable,
        str(ROOT / "tools" / "build_scene_graph_from_semantic_map.py"),
        "--map",
        str(map_path),
        "--output-dir",
        str(scene_graph_dir),
        "--classes",
        str(Path(args.scene_graph_classes).expanduser().resolve()),
        "--device",
        str(args.device),
        "--min-similarity",
        str(args.min_similarity),
        "--min-score-margin",
        str(args.min_score_margin),
        "--dbscan-eps",
        str(args.dbscan_eps),
        "--dbscan-min-samples",
        str(args.dbscan_min_samples),
        "--min-points-per-object",
        str(args.min_points_per_object),
        "--large-object-merge-center-distance",
        str(args.large_object_merge_center_distance),
        "--pose-ghost-center-distance",
        str(args.pose_ghost_center_distance),
        "--pose-ghost-minor-axis-distance",
        str(args.pose_ghost_minor_axis_distance),
        "--pose-ghost-vertical-overlap",
        str(args.pose_ghost_vertical_overlap),
        "--pose-ghost-classes",
        args.pose_ghost_classes,
    ]
    lidar_occupancy_image = output_dir / "lidar_navigation_occupancy_live.png"
    if not lidar_occupancy_image.exists():
        lidar_occupancy_image = output_dir / "lidar_navigation_map_live.png"
    lidar_occupancy_metadata = output_dir / "lidar_navigation_map_live.json"
    if lidar_occupancy_image.exists() and lidar_occupancy_metadata.exists():
        build_cmd.extend(
            [
                "--lidar-occupancy-image",
                str(lidar_occupancy_image),
                "--lidar-occupancy-metadata",
                str(lidar_occupancy_metadata),
                "--lidar-door-classes",
                args.vertical_panel_classes or "door",
            ]
        )
    if args.class_min_similarity:
        build_cmd.extend(["--class-min-similarity", args.class_min_similarity])
    if args.class_prompt_aliases:
        build_cmd.extend(["--class-prompt-aliases", args.class_prompt_aliases])
    if args.competitive_class_assignment:
        build_cmd.append("--competitive-class-assignment")
    if args.competition_class_names:
        build_cmd.extend(
            ["--competition-class-names", args.competition_class_names]
        )
    if args.class_dbscan_eps:
        build_cmd.extend(["--class-dbscan-eps", args.class_dbscan_eps])
    if args.class_dbscan_min_samples:
        build_cmd.extend(["--class-dbscan-min-samples", args.class_dbscan_min_samples])
    if args.class_min_points_per_object:
        build_cmd.extend(["--class-min-points-per-object", args.class_min_points_per_object])
    if args.class_min_height_m:
        build_cmd.extend(["--class-min-height-m", args.class_min_height_m])
    if args.class_min_horizontal_span_m:
        build_cmd.extend(
            ["--class-min-horizontal-span-m", args.class_min_horizontal_span_m]
        )
    for option, value in (
        ("--class-min-horizontal-minor-span-m", args.class_min_horizontal_minor_span_m),
        ("--class-max-horizontal-span-m", args.class_max_horizontal_span_m),
        (
            "--class-max-horizontal-minor-span-m",
            args.class_max_horizontal_minor_span_m,
        ),
        ("--class-max-bbox-min-z-m", args.class_max_bbox_min_z_m),
        ("--class-split-max-horizontal-span-m", args.class_split_max_horizontal_span_m),
        ("--class-split-min-gap-m", args.class_split_min_gap_m),
        ("--horizontal-slab-classes", args.horizontal_slab_classes),
        ("--vertical-panel-classes", args.vertical_panel_classes),
    ):
        if value:
            build_cmd.extend([option, value])
    if args.pose_ghost_suppression:
        build_cmd.append("--pose-ghost-suppression")
    if args.use_object_association:
        build_cmd.extend(
            [
                "--use-object-association",
                "--association-spatial-weight",
                str(args.association_spatial_weight),
                "--association-visual-weight",
                str(args.association_visual_weight),
                "--association-text-weight",
                str(args.association_text_weight),
                "--association-min-overall-similarity",
                str(args.association_min_overall_similarity),
                "--association-min-visual-similarity",
                str(args.association_min_visual_similarity),
                "--association-max-center-distance",
                str(args.association_max_center_distance),
                "--association-min-iou",
                str(args.association_min_iou),
                "--association-large-object-classes",
                args.association_large_object_classes,
                "--association-large-object-max-center-distance",
                str(args.association_large_object_max_center_distance),
                "--association-large-object-min-visual-similarity",
                str(args.association_large_object_min_visual_similarity),
                "--association-large-object-min-vertical-overlap",
                str(args.association_large_object_min_vertical_overlap),
                "--association-large-object-min-extent-similarity",
                str(args.association_large_object_min_extent_similarity),
            ]
        )
    if args.association_large_object_long_range:
            build_cmd.append("--association-large-object-long-range")
    if args.use_mllm_verify:
        build_cmd.extend(
            [
                "--use-mllm-verify",
                "--mllm-provider",
                args.mllm_provider,
                "--mllm-model",
                args.mllm_model,
                "--mllm-input-scope",
                args.mllm_input_scope,
                "--mllm-include-classes",
                args.mllm_include_classes,
                "--mllm-max-frames-per-object",
                str(args.mllm_max_frames_per_object),
                "--mllm-min-positive-votes",
                str(args.mllm_min_positive_votes),
                "--mllm-confidence-threshold",
                str(args.mllm_confidence_threshold),
                "--mllm-timeout-sec",
                str(args.mllm_timeout_sec),
            ]
        )
        if args.mllm_base_url:
            build_cmd.extend(["--mllm-base-url", args.mllm_base_url])
        if args.mllm_max_objects > 0:
            build_cmd.extend(["--mllm-max-objects", str(args.mllm_max_objects)])
        if args.mllm_drop_unverified:
            build_cmd.append("--mllm-drop-unverified")
    if args.association_fragment_merge:
        build_cmd.extend(
            [
                "--association-fragment-merge",
                "--association-fragment-classes",
                args.association_fragment_classes,
                "--association-fragment-max-axis-gap",
                str(args.association_fragment_max_axis_gap),
                "--association-fragment-min-cross-axis-overlap",
                str(args.association_fragment_min_cross_axis_overlap),
                "--association-fragment-min-vertical-overlap",
                str(args.association_fragment_min_vertical_overlap),
                "--association-fragment-min-visual-similarity",
                str(args.association_fragment_min_visual_similarity),
            ]
        )
    run_command(build_cmd, output_dir / "manual_finalize_scene_graph")
    online_fixture_reconciliation: dict[str, Any] | None = None
    if args.reconcile_online_fixtures:
        if not str(args.online_fixture_classes).strip():
            raise ValueError(
                "--reconcile-online-fixtures requires --online-fixture-classes"
            )
        online_fixture_graph = (
            Path(args.online_fixture_graph).expanduser().resolve()
            if args.online_fixture_graph
            else output_dir / "fixture_scene_graph_latest.json"
        )
        online_fixture_reconciliation = reconcile_online_fixture_outputs(
            scene_graph_dir=scene_graph_dir,
            online_fixture_graph_path=online_fixture_graph,
            fixture_classes=args.online_fixture_classes,
            config=OnlineFixtureReconciliationConfig(
                max_center_distance_m=float(
                    args.online_fixture_match_center_distance
                ),
                min_footprint_overlap_ratio=float(
                    args.online_fixture_min_footprint_overlap
                ),
                retain_unmatched_batch_fixtures=bool(
                    args.retain_unmatched_batch_fixtures
                ),
                merge_duplicate_online_fixtures=bool(
                    args.merge_duplicate_online_fixtures
                ),
            ),
        )
        print("[finalize] online fixture reconciliation")
        print(
            json.dumps(
                online_fixture_reconciliation,
                indent=2,
                ensure_ascii=False,
            )
        )
    registry_result: dict[str, Any] | None = None
    if not args.disable_persistent_registry:
        registry_path = (
            Path(args.persistent_registry_path).expanduser().resolve()
            if args.persistent_registry_path
            else scene_graph_dir / "object_registry.json"
        )
        registry_result = update_persistent_registry(
            scene_objects_path=scene_graph_dir / "scene_objects.json",
            registry_path=registry_path,
            output_dir=scene_graph_dir,
            snapshot_id=scene_graph_dir.name,
            static_classes=args.persistent_static_classes,
            movable_classes=args.persistent_movable_classes,
            max_center_distance=float(args.persistent_match_center_distance),
            min_iou=float(args.persistent_match_min_iou),
            static_remove_after_misses=int(args.persistent_static_remove_after_misses),
            movable_remove_after_misses=int(args.persistent_movable_remove_after_misses),
        )
        print("[finalize] persistent registry")
        print(json.dumps(registry_result, indent=2, ensure_ascii=False))

    rerun_result: dict[str, Any] | None = None
    if not args.no_rerun_overlay:
        rerun_cmd = [
            sys.executable,
            str(ROOT / "tools" / "visualize_scene_graph_in_rerun.py"),
            "--map",
            str(map_path),
            "--scene-graph-dir",
            str(scene_graph_dir),
            "--output-rrd",
            str(scene_graph_dir / "scene_graph_rerun.rrd"),
        ]
        run_command(rerun_cmd, output_dir / "manual_finalize_scene_graph_rerun")
        rerun_result = {"output_rrd": str(scene_graph_dir / "scene_graph_rerun.rrd")}

    summary = {
        "output_dir": str(output_dir),
        "map_path": str(map_path),
        "scene_graph_output_dir": str(scene_graph_dir),
        "scene_graph_json": str(scene_graph_dir / "scene_graph.json"),
        "scene_objects_json": str(scene_graph_dir / "scene_objects.json"),
        "online_fixture_reconciliation": online_fixture_reconciliation,
        "persistent_registry": registry_result,
        "rerun": rerun_result,
    }
    (output_dir / "manual_finalize_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[finalize] done")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
