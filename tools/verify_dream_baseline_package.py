#!/usr/bin/env python3
"""Verify all immutable DREAM baseline assets against manifest hashes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.baseline import verify_baseline_package  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-package", required=True)
    args = parser.parse_args()
    result = verify_baseline_package(args.baseline_package)
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    if not result.ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

