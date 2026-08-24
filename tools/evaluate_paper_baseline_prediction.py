#!/usr/bin/env python3
"""Evaluate an externally produced baseline scene graph with DREAM's GT protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.paper_baselines import evaluate_prediction  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", required=True)
    parser.add_argument("--max-center-distance-m", type=float, default=1.0)
    parser.add_argument("--class-aliases", type=Path, default=None)
    args = parser.parse_args()
    prediction = json.loads(args.prediction.read_text(encoding="utf-8"))
    ground_truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    aliases = None
    if args.class_aliases:
        alias_payload = yaml.safe_load(args.class_aliases.read_text(encoding="utf-8")) or {}
        aliases = alias_payload.get("aliases", alias_payload)
        if not isinstance(aliases, dict):
            raise ValueError("class alias file must contain an aliases dictionary")
    metrics = evaluate_prediction(
        prediction,
        ground_truth,
        classes=[item.strip() for item in args.classes.split(",") if item.strip()],
        max_center_distance_m=args.max_center_distance_m,
        class_aliases=aliases,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
