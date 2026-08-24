#!/usr/bin/env python3
"""Build scene graphs for immutable semantic-map prefixes of one simulation run."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def frame_number(path: Path) -> int:
    match = re.search(r"frame_(\d+)", path.stem)
    if match is None:
        raise ValueError(f"checkpoint name does not contain frame number: {path}")
    return int(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--classes", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-similarity", type=float, default=0.09)
    parser.add_argument("--class-min-similarity", default="")
    parser.add_argument("--class-prompt-aliases", default="")
    parser.add_argument("--competitive-class-assignment", action="store_true")
    parser.add_argument("--competition-class-names", default="")
    parser.add_argument("--min-score-margin", type=float, default=0.005)
    parser.add_argument("--dbscan-eps", type=float, default=0.24)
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
    parser.add_argument("--fixture-classes", default="")
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(checkpoint_dir.glob("semantic_map_frame_*.pkl"), key=frame_number)
    if not checkpoints:
        raise FileNotFoundError(f"no semantic map checkpoints in {checkpoint_dir}")

    records = []
    for checkpoint in checkpoints:
        frame = frame_number(checkpoint)
        graph_dir = output_dir / f"frame_{frame:06d}"
        command = [
            sys.executable,
            str(ROOT / "tools/build_scene_graph_from_semantic_map.py"),
            "--map",
            str(checkpoint),
            "--output-dir",
            str(graph_dir),
            "--classes",
            str(Path(args.classes).expanduser().resolve()),
            "--device",
            args.device,
            "--min-similarity",
            str(args.min_similarity),
            "--min-score-margin",
            str(args.min_score_margin),
            "--dbscan-eps",
            str(args.dbscan_eps),
            "--min-points-per-object",
            str(args.min_points_per_object),
            "--use-object-association",
            "--no-render-png",
            "--no-debug-ply",
        ]
        if args.class_min_similarity:
            command.extend(["--class-min-similarity", args.class_min_similarity])
        if args.class_prompt_aliases:
            command.extend(["--class-prompt-aliases", args.class_prompt_aliases])
        if args.competitive_class_assignment:
            command.append("--competitive-class-assignment")
        if args.competition_class_names:
            command.extend(
                ["--competition-class-names", args.competition_class_names]
            )
        if args.class_dbscan_eps:
            command.extend(["--class-dbscan-eps", args.class_dbscan_eps])
        if args.class_dbscan_min_samples:
            command.extend(["--class-dbscan-min-samples", args.class_dbscan_min_samples])
        if args.class_min_points_per_object:
            command.extend(["--class-min-points-per-object", args.class_min_points_per_object])
        if args.class_min_height_m:
            command.extend(["--class-min-height-m", args.class_min_height_m])
        if args.class_min_horizontal_span_m:
            command.extend(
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
                command.extend([option, value])
        if args.fixture_classes:
            command.extend(
                [
                    "--association-large-object-long-range",
                    "--association-large-object-classes",
                    args.fixture_classes,
                ]
            )
        print(f"[prefix-graph] frame={frame} map={checkpoint.name}", flush=True)
        subprocess.run(command, check=True)
        records.append(
            {
                "frame": frame,
                "semantic_map": str(checkpoint),
                "scene_graph": str(graph_dir / "scene_graph.json"),
            }
        )

    manifest = {"checkpoint_count": len(records), "checkpoints": records}
    (output_dir / "prefix_scene_graph_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
