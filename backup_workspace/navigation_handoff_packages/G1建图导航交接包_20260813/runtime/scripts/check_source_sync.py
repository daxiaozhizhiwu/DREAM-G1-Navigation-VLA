#!/usr/bin/env python3
"""Check that the deployable navigation snapshot matches its development source."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


RUNTIME_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = RUNTIME_ROOT.parent / "GR00T-WholeBodyControl"

# These files intentionally adapt the full development tree to a standalone
# deployment package.  Every other mapped difference is accidental drift.
INTENTIONAL_OVERRIDES = {
    "g1pilot_ros/package.xml": "standalone package metadata",
    "g1pilot_ros/setup.py": "standalone package metadata",
    "g1pilot_ros/scripts/run_token_navigation_adapter.sh": (
        "system Python/NAV_PYTHON replaces the development virtualenv"
    ),
    "g1pilot_ros/scripts/run_token_remote_real.sh": (
        "system Python/NAV_PYTHON replaces the development virtualenv"
    ),
    "g1pilot_ros/scripts/real_navigation_preflight.sh": (
        "standalone runtime checks NX-hosted models instead of local model files"
    ),
}

IGNORED_PARTS = {
    ".pytest_cache",
    "__pycache__",
    "build",
    "build-humble",
    "install",
    "install-humble",
    "log",
    "log-humble",
}
IGNORED_NAMES: set[str] = set()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(os.environ.get(
            "NAVIGATION_SOURCE_ROOT", DEFAULT_SOURCE_ROOT
        )),
        help="full GR00T-WholeBodyControl development checkout",
    )
    return parser.parse_args()


def mapped_files(source_root: Path):
    mappings = (
        (RUNTIME_ROOT / "g1pilot_ros", source_root / "G1-Nav-master"),
        (RUNTIME_ROOT / "gear_sonic", source_root / "gear_sonic"),
        (RUNTIME_ROOT / "tests", source_root / "gear_sonic" / "tests"),
    )
    for runtime_base, source_base in mappings:
        for runtime_path in sorted(runtime_base.rglob("*")):
            if not runtime_path.is_file():
                continue
            relative = runtime_path.relative_to(runtime_base)
            if runtime_path.name in IGNORED_NAMES:
                continue
            if any(part in IGNORED_PARTS for part in relative.parts):
                continue
            yield runtime_path, source_base / relative


def main() -> int:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    if not (source_root / "G1-Nav-master").is_dir():
        print(f"ERROR source checkout not found: {source_root}")
        return 2

    checked = 0
    same = 0
    overrides = []
    drift = []
    runtime_only = []
    for runtime_path, source_path in mapped_files(source_root):
        runtime_relative = runtime_path.relative_to(RUNTIME_ROOT).as_posix()
        if not source_path.is_file():
            runtime_only.append(runtime_relative)
            continue
        checked += 1
        if runtime_path.read_bytes() == source_path.read_bytes():
            same += 1
            continue
        reason = INTENTIONAL_OVERRIDES.get(runtime_relative)
        if reason:
            overrides.append((runtime_relative, reason))
        else:
            drift.append((
                runtime_relative,
                source_path.relative_to(source_root).as_posix(),
            ))

    print(f"source:  {source_root}")
    print(f"runtime: {RUNTIME_ROOT}")
    print(
        f"mapped={checked}, identical={same}, "
        f"intentional_overrides={len(overrides)}, drift={len(drift)}, "
        f"runtime_only={len(runtime_only)}"
    )
    for path, reason in overrides:
        print(f"OVERRIDE {path}: {reason}")
    for path in runtime_only:
        print(f"RUNTIME_ONLY {path}")
    for runtime_path, source_path in drift:
        print(f"DRIFT {runtime_path} <- {source_path}")

    if drift or runtime_only:
        print(
            "FAIL: runtime contains unclassified drift or files absent from "
            "the development source."
        )
        return 1
    print("PASS: no unclassified source/runtime drift or runtime-only files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
