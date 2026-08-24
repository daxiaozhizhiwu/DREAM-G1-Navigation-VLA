#!/usr/bin/env python3
"""Recover a consistent simulation prefix and complete sensor-only post-processing."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from simulated_world_model_experiment import load_episode_config


ROOT = Path(__file__).resolve().parents[1]
API_CREDENTIAL_ENV_NAMES = (
    "DASHSCOPE_API_KEY",
    "DEEPSEEK_API_KEY",
    "LLM_API_KEY",
    "OPENAI_API_KEY",
)
ONLINE_FIXTURE_GRAPH_SCHEMA = "dream/online_fixture_scene_graph/v1"


def split_names(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def resolved_config_path(value: Any, default: Path) -> Path:
    path = Path(str(value or default)).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def safe_finalize_environment() -> dict[str, str]:
    """Return a child environment that cannot authenticate external LLM calls."""

    environment = os.environ.copy()
    for name in API_CREDENTIAL_ENV_NAMES:
        environment.pop(name, None)
    return environment


def recovered_prefix_frames(manifest_path: Path) -> int | None:
    """Return the sensor prefix frozen by recovery, if it can be proven."""

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    recovery = manifest.get("recovery") if isinstance(manifest, dict) else None
    if not isinstance(recovery, dict):
        return None
    try:
        frame_count = int(recovery.get("processed_prefix_frames", 0))
    except (TypeError, ValueError):
        return None
    return frame_count if frame_count > 0 else None


def safe_online_fixture_graph(
    mapping_dir: Path,
    *,
    max_frame: int | None,
) -> Path | None:
    """Select a local online fixture graph consistent with a recovered prefix.

    The live graph is written before the semantic-map checkpoint in each frame.
    After an interruption, ``fixture_scene_graph_latest.json`` can consequently
    be newer than the map selected by recovery.  Only a schema-valid, sensor-only
    graph at or before the recovered prefix is safe to reconcile into the final
    batch graph.  Immutable frame snapshots win ties with the mutable ``latest``
    alias.
    """

    if max_frame is None or int(max_frame) <= 0:
        return None
    candidates = list(mapping_dir.glob("fixture_scene_graph_frame_*.json"))
    latest = mapping_dir / "fixture_scene_graph_latest.json"
    if latest.is_file():
        candidates.append(latest)

    eligible: list[tuple[int, bool, Path]] = []
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            frame = int(payload.get("frame", 0))
        except (AttributeError, json.JSONDecodeError, OSError, TypeError, ValueError):
            continue
        if payload.get("schema_version") != ONLINE_FIXTURE_GRAPH_SCHEMA:
            continue
        if payload.get("ground_truth_used") is not False:
            continue
        if not isinstance(payload.get("nodes"), (dict, list)):
            continue
        if frame <= 0 or frame > int(max_frame):
            continue
        is_immutable_snapshot = path.name != "fixture_scene_graph_latest.json"
        eligible.append((frame, is_immutable_snapshot, path.resolve()))
    if not eligible:
        return None
    return max(eligible, key=lambda item: (item[0], item[1]))[2]


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[safe-finalize]", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=safe_finalize_environment(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log.write(completed.stdout or "")
    if completed.returncode != 0:
        tail = "\n".join((completed.stdout or "").splitlines()[-30:])
        raise RuntimeError(
            f"safe-finalize command failed ({completed.returncode}): {' '.join(command)}\n{tail}"
        )


def safe_inspection_recovery_mode(
    output_dir: Path,
    *,
    inspections_requested: bool,
) -> str | None:
    """Choose a no-API fine-inspection action for interrupted episodes.

    A non-empty online ledger is authoritative evidence that API execution may
    already have happened.  It must therefore be reconciled, never replaced by
    a fresh prepare-only summary and never executed again.  An invalid ledger
    also fails closed so uncertain execution evidence cannot be overwritten.
    """

    state_path = output_dir / "online_fine_inspection_state.json"
    if not state_path.is_file():
        return "prepare_only" if inspections_requested else None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"refusing to overwrite unreadable online fine-inspection ledger: {state_path}"
        ) from exc
    if not isinstance(state, dict) or not isinstance(state.get("records"), dict):
        raise RuntimeError(
            f"refusing to overwrite invalid online fine-inspection ledger: {state_path}"
        )
    records = state["records"]
    if any(not isinstance(record, dict) for record in records.values()):
        raise RuntimeError(
            f"refusing to overwrite invalid online fine-inspection records: {state_path}"
        )
    if records:
        return "reconcile_online"
    return "prepare_only" if inspections_requested else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument(
        "--prepare-inspections",
        action="store_true",
        help="Prepare inspection inputs only when no online execution ledger exists.",
    )
    parser.add_argument(
        "--execute-inspections",
        action="store_true",
        help=(
            "Deprecated recovery-safe alias for --prepare-inspections; safe finalize "
            "never starts external API execution."
        ),
    )
    parser.add_argument("--build-baseline", action="store_true")
    args = parser.parse_args()

    episode = Path(args.episode_dir).expanduser().resolve()
    manifest_path = episode / "episode_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config, config_path = load_episode_config(episode, manifest)
    paths = {key: Path(value) for key, value in (manifest.get("paths") or {}).items()}
    capture = paths.get("capture", episode / "01_capture")
    mapping_dir = paths.get("mapping", episode / "02_mapping")
    graph_dir = paths.get("scene_graph", episode / "03_scene_graph")
    incremental_dir = paths.get("incremental_runs", episode / "07_incremental_runs")
    logs = paths.get("logs", episode / "logs")
    mapping = config.get("mapping") or {}
    exploration = config.get("exploration") or {}
    taxonomy = config.get("taxonomy") or {}
    inspection = config.get("inspection") or {}
    lidar = ((config.get("sensor") or {}).get("lidar") or {})
    fixture_classes = ",".join(split_names(taxonomy.get("fixture_classes")))
    competition_class_names = ",".join(
        split_names(
            mapping.get(
                "competition_class_names",
                mapping.get("queries", "floor,table,fridge"),
            )
        )
    )
    inspection_fixture_classes = ",".join(
        split_names(inspection.get("target_fixture_classes") or taxonomy.get("fixture_classes"))
    )
    class_file = resolved_config_path(
        taxonomy.get("class_file"), ROOT / "configs/scene_graph/household_classes.txt"
    )

    run_logged(
        [
            sys.executable,
            str(ROOT / "tools/recover_interrupted_simulation_episode.py"),
            "--episode-dir",
            str(episode),
            "--force",
        ],
        logs / "safe_finalize_recover.log",
    )

    if bool(lidar.get("enabled", True)):
        run_logged(
            [
                sys.executable,
                str(ROOT / "tools/build_simulated_lidar_occupancy.py"),
                "--capture-dir",
                str(capture),
                "--output-dir",
                str(mapping_dir / "navigation"),
                "--resolution",
                str(lidar.get("occupancy_resolution_m", 0.05)),
                "--padding-m",
                str(lidar.get("occupancy_padding_m", 1.0)),
                "--ray-stride",
                str(lidar.get("occupancy_ray_stride", 1)),
                "--min-occupied-hits",
                str(lidar.get("occupancy_min_hits", 2)),
            ],
            logs / "safe_finalize_lidar.log",
        )

    final_graph_command = [
        sys.executable,
        str(ROOT / "tools/finalize_g1_live_mapping_run.py"),
        "--output-dir",
        str(mapping_dir),
        "--scene-graph-output-dir",
        str(graph_dir),
        "--scene-graph-classes",
        str(class_file),
        "--device",
        "cuda",
        "--min-similarity",
        str(mapping.get("min_similarity", 0.09)),
        "--class-min-similarity",
        str(mapping.get("class_min_similarity", "")),
        "--class-prompt-aliases",
        str(mapping.get("class_prompt_aliases", "")),
        "--min-score-margin",
        str(mapping.get("min_score_margin", 0.005)),
        "--competition-class-names",
        competition_class_names,
        "--dbscan-eps",
        str(mapping.get("dbscan_eps", 0.24)),
        "--min-points-per-object",
        str(mapping.get("min_points_per_object", 25)),
        "--class-dbscan-eps",
        str(mapping.get("class_dbscan_eps", "")),
        "--class-dbscan-min-samples",
        str(mapping.get("class_dbscan_min_samples", "")),
        "--class-min-points-per-object",
        str(mapping.get("class_min_points_per_object", "")),
        "--class-min-height-m",
        str(mapping.get("class_min_height_m", "")),
        "--class-min-horizontal-span-m",
        str(mapping.get("class_min_horizontal_span_m", "")),
        "--class-min-horizontal-minor-span-m",
        str(mapping.get("class_min_horizontal_minor_span_m", "")),
        "--class-max-bbox-min-z-m",
        str(mapping.get("class_max_bbox_min_z_m", "")),
        "--class-split-max-horizontal-span-m",
        str(mapping.get("class_split_max_horizontal_span_m", "")),
        "--class-split-min-gap-m",
        str(mapping.get("class_split_min_gap_m", "")),
        "--horizontal-slab-classes",
        str(mapping.get("horizontal_slab_classes", "")),
        "--use-object-association",
        "--association-max-center-distance",
        str(mapping.get("association_max_center_distance_m", 0.8)),
        "--association-large-object-long-range",
        "--association-large-object-classes",
        fixture_classes,
        "--association-large-object-max-center-distance",
        str(mapping.get("association_large_object_max_center_distance_m", 1.6)),
        "--persistent-static-classes",
        fixture_classes,
        "--persistent-movable-classes",
        "",
        "--no-rerun-overlay",
    ]
    recovered_frames = recovered_prefix_frames(manifest_path)
    online_fixture_graph = safe_online_fixture_graph(
        mapping_dir,
        max_frame=recovered_frames,
    )
    if fixture_classes and online_fixture_graph is not None:
        final_graph_command.extend(
            [
                "--reconcile-online-fixtures",
                "--online-fixture-graph",
                str(online_fixture_graph),
                "--online-fixture-classes",
                fixture_classes,
            ]
        )
        print(
            "[safe-finalize] reconciling sensor-only online fixture identities "
            f"from {online_fixture_graph.name} (recovered prefix={recovered_frames})",
            flush=True,
        )
    elif fixture_classes:
        print(
            "[safe-finalize] coarse online fixture reconciliation skipped: no "
            "schema-valid sensor-only graph within the recovered prefix",
            flush=True,
        )
    if bool(mapping.get("competitive_class_assignment", True)):
        final_graph_command.append("--competitive-class-assignment")
    if bool(mapping.get("association_fragment_merge", False)):
        final_graph_command.extend(
            [
                "--association-fragment-merge",
                "--association-fragment-classes",
                str(mapping.get("association_fragment_classes", "bed,table,desk")),
            ]
        )
    run_logged(final_graph_command, logs / "safe_finalize_scene_graph.log")

    if bool((config.get("evaluation") or {}).get("prefix_benchmark", False)):
        prefix_command = [
            sys.executable,
            str(ROOT / "tools/build_simulated_prefix_scene_graphs.py"),
            "--checkpoint-dir",
            str(mapping_dir / "semantic_map_checkpoints"),
            "--output-dir",
            str(graph_dir / "checkpoints"),
            "--classes",
            str(class_file),
            "--device",
            "cuda",
            "--min-similarity",
            str(mapping.get("min_similarity", 0.09)),
            "--class-min-similarity",
            str(mapping.get("class_min_similarity", "")),
            "--class-prompt-aliases",
            str(mapping.get("class_prompt_aliases", "")),
            "--min-score-margin",
            str(mapping.get("min_score_margin", 0.005)),
            "--competition-class-names",
            competition_class_names,
            "--dbscan-eps",
            str(mapping.get("dbscan_eps", 0.24)),
            "--min-points-per-object",
            str(mapping.get("min_points_per_object", 25)),
            "--class-dbscan-eps",
            str(mapping.get("class_dbscan_eps", "")),
            "--class-dbscan-min-samples",
            str(mapping.get("class_dbscan_min_samples", "")),
            "--class-min-points-per-object",
            str(mapping.get("class_min_points_per_object", "")),
            "--class-min-height-m",
            str(mapping.get("class_min_height_m", "")),
            "--class-min-horizontal-span-m",
            str(mapping.get("class_min_horizontal_span_m", "")),
            "--class-min-horizontal-minor-span-m",
            str(mapping.get("class_min_horizontal_minor_span_m", "")),
            "--class-max-bbox-min-z-m",
            str(mapping.get("class_max_bbox_min_z_m", "")),
            "--class-split-max-horizontal-span-m",
            str(mapping.get("class_split_max_horizontal_span_m", "")),
            "--class-split-min-gap-m",
            str(mapping.get("class_split_min_gap_m", "")),
            "--horizontal-slab-classes",
            str(mapping.get("horizontal_slab_classes", "")),
            "--fixture-classes",
            fixture_classes,
        ]
        if bool(mapping.get("competitive_class_assignment", True)):
            prefix_command.append("--competitive-class-assignment")
        run_logged(prefix_command, logs / "safe_finalize_prefix_graphs.log")

    inspection_output_dir = incremental_dir / "fine_inspection"
    inspection_recovery_mode = safe_inspection_recovery_mode(
        inspection_output_dir,
        inspections_requested=bool(args.prepare_inspections or args.execute_inspections),
    )
    if inspection_recovery_mode is not None:
        inspection_command = [
                sys.executable,
                str(ROOT / "tools/run_simulated_fine_inspection.py"),
                "--mapping-dir",
                str(mapping_dir),
                "--scene-graph-dir",
                str(graph_dir),
                "--output-dir",
                str(inspection_output_dir),
                "--fixture-classes",
                inspection_fixture_classes,
                "--dovsg-root",
                str(resolved_config_path(inspection.get("dovsg_root"), ROOT.parent / "dovsg/DovSG")),
                "--local-classes",
                str(
                    resolved_config_path(
                        inspection.get("class_file"),
                        ROOT / "configs/scene_graph/july_demo_fine_grained_classes.txt",
                    )
                ),
                "--local-taxonomy",
                str(
                    resolved_config_path(
                        inspection.get("taxonomy"),
                        ROOT / "configs/scene_graph/july_demo_keyword_taxonomy.yaml",
                    )
                ),
                "--inventory-model",
                str(inspection.get("inventory_model", "qwen3-vl-flash")),
                "--crop-model",
                str(inspection.get("crop_model", "qwen3-vl-flash")),
                "--base-url",
                str(inspection.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")),
                "--inventory-review-passes",
                str(inspection.get("inventory_review_passes", 1)),
                "--box-threshold",
                str(inspection.get("box_threshold", 0.18)),
                "--text-threshold",
                str(inspection.get("text_threshold", 0.18)),
                "--local-min-confidence",
                str(inspection.get("local_min_confidence", 0.12)),
                "--inspection-capture-root",
                str(capture / "inspection_captures"),
                "--capture-match-max-center-distance-m",
                str(inspection.get("capture_match_max_center_distance_m", 1.0)),
                "--capture-match-min-bbox-overlap-ratio",
                str(inspection.get("capture_match_min_bbox_overlap_ratio", 0.25)),
                "--min-capture-width",
                str(inspection.get("capture_width", 1920)),
                "--min-capture-height",
                str(inspection.get("capture_height", 1080)),
                "--continue-on-error",
                "--device",
                "cuda",
                "--resume",
            ]
        if bool(inspection.get("require_active_capture", True)):
            inspection_command.append("--require-active-capture")
        if bool(inspection.get("require_support_view_contract", True)):
            inspection_command.append("--require-support-view-contract")
        max_targets = int(inspection.get("max_targets", 0))
        if max_targets > 0:
            inspection_command.extend(["--max-targets", str(max_targets)])
        if inspection_recovery_mode == "reconcile_online":
            inspection_command.append("--reconcile-online-results")
            inspection_log = logs / "safe_finalize_reconcile_inspections.log"
            print(
                "[safe-finalize] preserving and reconciling the existing online "
                "fine-inspection ledger (external API credentials disabled)",
                flush=True,
            )
        else:
            inspection_log = logs / "safe_finalize_prepare_inspections.log"
            if args.execute_inspections:
                print(
                    "[safe-finalize] --execute-inspections is recovery-safe prepare-only; "
                    "interrupted finalization never starts external API execution",
                    flush=True,
                )
        run_logged(inspection_command, inspection_log)

    finalize_command = [
        sys.executable,
        str(ROOT / "tools/simulated_world_model_experiment.py"),
        "finalize",
        "--episode-dir",
        str(episode),
    ]
    if args.build_baseline:
        finalize_command.append("--build-baseline")
    run_logged(finalize_command, logs / "safe_finalize_evaluation.log")
    print(json.dumps({"ok": True, "episode": str(episode)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
