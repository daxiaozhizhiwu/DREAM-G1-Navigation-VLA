#!/usr/bin/env python3
"""Create a dynamic-memory experiment config from a static simulation config."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


DYNAMIC_CLASSES = ["water bottle", "coffee cup", "notebook", "pen"]


def names(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--navigation-script", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=300)
    parser.add_argument(
        "--seed",
        type=int,
        help="Simulator/evaluation seed. The dynamic schedule and trajectory remain frozen.",
    )
    args = parser.parse_args()

    base_path = args.base_config.expanduser().resolve()
    config = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    config["experiment"]["name"] = "hotel_suite_large_dynamic_memory"
    config["simulation"]["num_frames"] = int(args.num_frames)
    if args.seed is not None:
        config["simulation"]["seed"] = int(args.seed)
        config["evaluation"]["pose_seed"] = int(args.seed)

    # This benchmark isolates persistent dynamic memory under a fixed,
    # sensor-only revisit trajectory.  Autonomous fixture pursuit and its
    # optional remote VLM would otherwise perturb both the trajectory and
    # runtime without contributing an observation used by this protocol.
    # The grounded observation stream is built offline from the captured
    # RGB-D frames and never receives the simulator event schedule.
    config["exploration"]["fixture_priority_enabled"] = False
    config["exploration"]["online_fixture_vlm_verify"] = False
    config["exploration"]["online_fixture_vlm_selective"] = False
    config["exploration"]["auto_stop"] = False
    config["exploration"]["stalled_navigation_stop_frames"] = 0
    config["mapping"]["use_mllm_verify_when_available"] = False
    config["inspection"]["max_targets"] = 0
    config["mapping"]["queries"] = ",".join(
        unique(names(config["mapping"].get("queries")) + DYNAMIC_CLASSES)
    )
    class_thresholds = str(config["mapping"].get("class_min_similarity") or "")
    additions = "water bottle=0.09,coffee cup=0.09,notebook=0.09,pen=0.09"
    config["mapping"]["class_min_similarity"] = ",".join(
        item for item in (class_thresholds, additions) if item
    )
    config["taxonomy"]["evaluated_classes"] = unique(
        names(config["taxonomy"].get("evaluated_classes")) + DYNAMIC_CLASSES
    )
    config["evaluation"]["dynamic_object_schedule"] = str(args.schedule.expanduser().resolve())
    if args.navigation_script:
        config["evaluation"]["controlled_navigation_script"] = str(
            args.navigation_script.expanduser().resolve()
        )
    config["dynamic_memory"] = {
        "classes": DYNAMIC_CLASSES,
        "check_every_frames": 10,
        "min_similarity": 0.08,
        "class_min_similarity": "water bottle=0.08,coffee cup=0.08,notebook=0.08,pen=0.08",
        "dbscan_eps_m": 0.16,
        "min_cluster_points": 6,
        "association_distance_m": 0.35,
    }
    config["benchmark"] = {
        "type": "dynamic_object_memory",
        "events": ["appear", "disappear", "move", "reparent"],
        "ground_truth_visible_to_algorithm": False,
        "observation_protocol": (
            "fixed_sensor_only_revisit_trajectory"
            if args.navigation_script
            else "autonomous_active_exploration"
        ),
        "metrics": [
            "IDF1",
            "presence_state_F1",
            "ID_switches",
            "change_detection_rate",
            "change_detection_latency",
            "disappearance_stale_retention",
            "post_acquisition_false_absence",
        ],
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
