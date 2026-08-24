#!/usr/bin/env python3
"""Wait for and tile RGB-D, Rerun, and OmniGibson windows."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from run_foundationpose_twin_triple_view_demo import arrange_windows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-sec", type=float, default=300.0)
    args = parser.parse_args()
    width, height = arrange_windows(args.timeout_sec)
    print(f"tiled RGB-D / Rerun / OmniGibson on {width}x{height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

