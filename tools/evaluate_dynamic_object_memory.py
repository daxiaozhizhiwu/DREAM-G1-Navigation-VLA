#!/usr/bin/env python3
"""Evaluate time-indexed object-memory predictions against dynamic GT."""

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


def load(path: Path) -> dict:
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-center-distance-m", type=float, default=1.0)
    parser.add_argument("--movement-threshold-m", type=float, default=0.25)
    args = parser.parse_args()
    metrics = evaluate_dynamic_timeline(
        load(args.prediction),
        load(args.ground_truth),
        max_center_distance_m=args.max_center_distance_m,
        movement_threshold_m=args.movement_threshold_m,
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
