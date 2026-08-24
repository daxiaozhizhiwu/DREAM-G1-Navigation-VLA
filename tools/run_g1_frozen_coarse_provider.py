#!/usr/bin/env python3
"""Expose one reviewed coarse scene as an immutable live-run input."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path
from typing import Any

from verify_g1_frozen_coarse_bundle import verify_bundle


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def replace_symlink(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    temporary = link.with_name(f".{link.name}.{os.getpid()}.tmp")
    try:
        temporary.unlink()
    except FileNotFoundError:
        pass
    temporary.symlink_to(target.resolve())
    os.replace(temporary, link)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--duration-sec", type=float, default=1800.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bundle_path = Path(args.bundle).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    report = verify_bundle(bundle_path)
    if not report["coarse_artifacts_integrity_ok"]:
        raise RuntimeError("frozen coarse artifact integrity check failed")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    artifacts = bundle["artifacts"]
    scene_dir = output / "scene_graph"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("scene_graph_json", "scene_graph_pkl", "scene_objects_json", "scene_objects_pkl"):
        source = Path(artifacts[name]["path"])
        replace_symlink(source, scene_dir / source.name)
    replace_symlink(Path(artifacts["semantic_map"]["path"]), output / "semantic_map.pkl")
    replace_symlink(Path(artifacts["semantic_map"]["path"]), output / "semantic_map_live.pkl")
    reviewed_map_dir = output / "reviewed_map"
    replace_symlink(
        Path(artifacts["reviewed_nav_map_yaml"]["path"]),
        reviewed_map_dir / "nav_map_reviewed.yaml",
    )
    replace_symlink(
        Path(artifacts["reviewed_nav_map_pgm"]["path"]),
        reviewed_map_dir / "nav_map_reviewed.pgm",
    )
    atomic_json(output / "frozen_coarse_verification.json", report)
    status = {
        "schema_version": "dream/g1-live-mapping-status/v1",
        "mode": "frozen_reviewed_coarse_input",
        "bundle_id": bundle["bundle_id"],
        "processed_keyframes": 1,
        "coarse_mapping_disabled": True,
        "coarse_scene_graph_read_only": True,
        "fine_target_contract_ready": report["fine_target_contract_ready"],
        "navigation_ready": report["navigation_ready"],
        "table_ids": report["table_ids"],
        "state": "ready_fixed_coarse_input",
    }
    atomic_json(output / "live_status.json", status)
    atomic_json(
        output / "fixed_coarse_input.json",
        {
            "schema_version": "dream/g1-fixed-coarse-runtime/v1",
            "bundle": str(bundle_path),
            "scene_graph_dir": str(scene_dir),
            "semantic_map": str(output / "semantic_map.pkl"),
            "reviewed_semantic_occupancy_yaml": str(
                reviewed_map_dir / "nav_map_reviewed.yaml"
            ),
            "coarse_outputs_must_not_be_modified": True,
            "fine_viewpoints_committed": False,
        },
    )

    stop = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    started = time.monotonic()
    while not stop and time.monotonic() - started < max(0.1, args.duration_sec):
        if (output / "STOP").exists():
            break
        time.sleep(0.25)
    atomic_json(
        output / "run_summary.json",
        {
            **status,
            "stopped_reason": "signal_or_duration",
            "frozen_inputs_unchanged": True,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
