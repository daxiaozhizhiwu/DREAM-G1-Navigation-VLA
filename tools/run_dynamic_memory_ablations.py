#!/usr/bin/env python3
"""Run all shared-observation memory ablations and evaluate dynamic timelines."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.paper_baselines.dynamic_evaluation import evaluate_dynamic_timeline  # noqa: E402
from dream.paper_baselines.memory import run_memory_baseline_timeline  # noqa: E402


METHODS = (
    "static_only",
    "online_remap",
    "append_only",
    "last_observation",
    "no_calibration",
    "no_persistent_id",
    "no_visibility_gate",
    "dynamem",
    "conceptgraphs",
    "pbd_ag",
)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation-stream", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--association-distance-m", type=float, default=0.8)
    parser.add_argument("--max-center-distance-m", type=float, default=1.0)
    args = parser.parse_args()

    output = args.output_dir.expanduser().resolve()
    methods = [
        item.strip() for item in args.methods.split(",") if item.strip()
    ]
    timelines = {}
    # Phase 1 is prediction-only. Ground truth is deliberately not loaded
    # until every method's immutable prediction timeline has been written.
    for method in methods:
        timeline = run_memory_baseline_timeline(
            method,
            args.observation_stream.expanduser(),
            association_distance_m=args.association_distance_m,
        )
        timelines[method] = timeline
        atomic_json(
            output / method / "prediction_timeline.json",
            timeline,
        )

    # Phase 2 evaluates already-materialized predictions.
    gt = json.loads(args.ground_truth.expanduser().read_text(encoding="utf-8"))
    summary = {}
    for method in methods:
        timeline = timelines[method]
        method_dir = output / method
        metrics = evaluate_dynamic_timeline(
            timeline,
            gt,
            max_center_distance_m=args.max_center_distance_m,
        )
        atomic_json(method_dir / "dynamic_metrics.json", metrics)
        summary[method] = {
            "method": method,
            "fidelity": timeline["fidelity"],
            "ablation": timeline.get("ablation"),
            "idf1": metrics["identity"]["idf1"],
            "presence_f1": metrics["presence_state"]["f1"],
            "id_switches": metrics["identity"]["id_switches"],
            "latency": metrics["change_detection_latency"],
        }
    payload = {"schema_version": "pbd-ag/dynamic-ablation-summary/v1", "methods": summary}
    atomic_json(output / "dynamic_ablation_summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
