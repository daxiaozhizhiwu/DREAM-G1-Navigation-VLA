#!/usr/bin/env python3
"""Validate the operator-reviewed 1+1 inspection pose contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.reviewed_viewpoints import load_bundle, load_document  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--viewpoints", required=True)
    args = parser.parse_args()
    _, bundle = load_bundle(args.bundle)
    resolved, document = load_document(
        args.viewpoints,
        bundle=bundle,
        required_counts={"table_1": 1, "table_2": 1},
        require_operator_reviewed=True,
    )
    print(json.dumps({
        "ok": True,
        "source": str(resolved),
        "frame_id": document["frame_id"],
        "counts": {key: len(document["viewpoints"][key]) for key in ("table_1", "table_2")},
        "fixed_orientation": True,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
