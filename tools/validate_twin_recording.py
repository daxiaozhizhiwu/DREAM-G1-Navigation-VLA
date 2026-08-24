#!/usr/bin/env python3
"""Audit an existing G1 RGB-D + map-pose recording without modifying it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.recording import G1MappingRecording  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 validates every frame; positive values validate a prefix",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = G1MappingRecording(args.recording).audit(max_frames=args.max_frames)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
