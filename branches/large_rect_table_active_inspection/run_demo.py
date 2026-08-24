#!/usr/bin/env python3
"""Run and record the isolated 6 m x 2 m active-inspection branch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


BRANCH_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(BRANCH_ROOT / "src"))

from large_table_inspection import (  # noqa: E402
    ActiveInspectionMission,
    HeuristicProposalVLM,
    LiveQwenProposalVLM,
    ReplayProposalVLM,
)
from large_table_inspection.artifacts import save_mission_artifacts  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=BRANCH_ROOT / "config" / "large_table_6x2.yaml",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--vlm-mode", choices=("heuristic", "live", "replay"), default="heuristic"
    )
    parser.add_argument("--replay-file", type=Path)
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.expanduser().read_text(encoding="utf-8")) or {}
    if args.vlm_mode == "live":
        vlm = LiveQwenProposalVLM(config["vlm"])
    elif args.vlm_mode == "replay":
        if args.replay_file is None:
            parser.error("--replay-file is required for --vlm-mode replay")
        replay = json.loads(args.replay_file.expanduser().read_text(encoding="utf-8"))
        vlm = ReplayProposalVLM(replay)
    else:
        vlm = HeuristicProposalVLM()
    mission = ActiveInspectionMission(config, vlm)
    result = mission.run()
    artifacts = save_mission_artifacts(
        output, result=result, config=config, grid=mission.grid
    )
    summary = {
        "status": result.status,
        "stop_reason": result.stop_reason,
        "selected_view_count": len(result.steps),
        "final_actual_fine_coverage": result.report["result"]["final_actual_fine_coverage"],
        "persistent_coke_can_count": result.report["result"]["persistent_coke_can_count"],
        "vlm_backends": result.report["result"]["vlm_backends"],
        "artifacts": artifacts,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result.status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

