#!/usr/bin/env python3
"""Verify that an incremental run did not modify its immutable baseline package."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.baseline import verify_baseline_package  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", required=True)
    args = parser.parse_args()
    session = Path(args.session_dir).expanduser().resolve()
    manifest_path = session / "incremental_session.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    baseline_raw = manifest.get("baseline_package")
    if not baseline_raw:
        raise ValueError("session was created from a legacy baseline run, not a verified baseline package")
    baseline = Path(baseline_raw).expanduser().resolve()
    verification = verify_baseline_package(baseline)
    source_paths = [
        Path(manifest["semantic_map"]).resolve(),
        Path(manifest["baseline_total_scene_graph"]).resolve(),
    ]
    boundaries_ok = all(baseline == path or baseline in path.parents for path in source_paths)
    runtime_paths = [
        session / "semantic_map_live.pkl",
        session / "semantic_map.pkl",
        session / "total_scene_graph_latest.json",
        session / "local_captures",
    ]
    outputs_outside_baseline = all(baseline not in path.resolve().parents for path in runtime_paths)
    report = {
        "schema_version": "g1_dream_incremental_integrity/v1",
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ok": bool(verification.ok and boundaries_ok and outputs_outside_baseline),
        "session_dir": str(session),
        "baseline_package": str(baseline),
        "baseline_verification": verification.to_dict(),
        "baseline_sources_belong_to_package": boundaries_ok,
        "runtime_outputs_outside_baseline": outputs_outside_baseline,
    }
    output = session / "baseline_integrity_latest.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

