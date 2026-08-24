#!/usr/bin/env python3
"""Create the strict Coke-can target bundle from an atomic receiver frame."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--local-scene-graph", type=Path)
    parser.add_argument("--minimum-objects", type=int, default=1)
    parser.add_argument("--maximum-objects", type=int, default=32)
    parser.add_argument("--minimum-confidence", type=float, default=0.20)
    args = parser.parse_args()
    receiver = args.receiver_dir.expanduser().resolve()
    latest_path = receiver / "relay_recent/latest.json"
    if not latest_path.is_file():
        raise FileNotFoundError(
            f"atomic relay frame pointer not found: {latest_path}; capture operation RGB-D first"
        )
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    frame = Path(str(latest.get("frame_dir") or "")).expanduser().resolve()
    if receiver not in frame.parents or not frame.is_dir():
        raise ValueError(f"latest frame is outside receiver directory: {frame}")
    required = {
        "rgb": frame / "rgb.png",
        "depth": frame / "depth.png",
        "intrinsics": frame / "intrinsics.npy",
        "relay-header": frame / "meta.json",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"latest atomic RGB-D frame is incomplete: {missing}")
    command = [sys.executable, str(ROOT / "tools/prepare_g1_coke_targets_from_rgbd.py")]
    for name, path in required.items():
        command.extend([f"--{name}", str(path)])
    command.extend(
        [
            "--output-dir",
            str(args.output_dir.expanduser().resolve()),
            "--minimum-objects",
            str(args.minimum_objects),
            "--maximum-objects",
            str(args.maximum_objects),
            "--minimum-confidence",
            str(args.minimum_confidence),
        ]
    )
    if args.local_scene_graph is not None:
        command.extend(
            ["--local-scene-graph", str(args.local_scene_graph.expanduser().resolve())]
        )
    completed = subprocess.run(command, cwd=ROOT, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
