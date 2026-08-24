#!/usr/bin/env python3
"""Measure pose accuracy against an independently sourced ground-truth JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.metrics import evaluate_pose_pairs  # noqa: E402
from dream.twin.replay import read_states_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted", required=True, type=Path)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--max-stamp-delta-ms", type=float, default=50.0)
    parser.add_argument(
        "--independent-ground-truth",
        action="store_true",
        help="Assert that truth was measured independently of the estimator/simulator.",
    )
    parser.add_argument(
        "--ground-truth-provenance",
        default="",
        help="Required description/path when --independent-ground-truth is set.",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite pose report: {args.output}")
    if args.independent_ground_truth and not args.ground_truth_provenance.strip():
        parser.error(
            "--independent-ground-truth requires --ground-truth-provenance"
        )
    report = evaluate_pose_pairs(
        read_states_jsonl(args.predicted),
        read_states_jsonl(args.ground_truth),
        max_stamp_delta_ns=int(args.max_stamp_delta_ms * 1.0e6),
    )
    report["independent_ground_truth"] = bool(args.independent_ground_truth)
    report["ground_truth_provenance"] = (
        args.ground_truth_provenance.strip() or None
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["matched_samples"] > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
