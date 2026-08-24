#!/usr/bin/env python3
"""Fit and validate rigid T_sim_map from surveyed landmark pairs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.sim_map_calibration import calibration_from_payload  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correspondences", required=True, type=Path)
    parser.add_argument(
        "--method",
        choices=["rigid_kabsch_se3", "yaw_xy_plus_z"],
        default="rigid_kabsch_se3",
    )
    parser.add_argument("--max-rmse-m", required=True, type=float)
    parser.add_argument("--max-error-m", required=True, type=float)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-npy", required=True, type=Path)
    args = parser.parse_args()
    if args.output_json.exists() or args.output_npy.exists():
        raise FileExistsError("refusing to overwrite calibration output")
    payload = json.loads(args.correspondences.read_text(encoding="utf-8"))
    if payload.get("surveyed") is not True:
        raise ValueError(
            "correspondence input must explicitly set surveyed=true after replacing "
            "all template coordinates with measured landmarks"
        )
    calibration = calibration_from_payload(
        payload, created_at_ns=time.time_ns(), method=args.method
    )
    accepted = (
        calibration.rmse_m <= args.max_rmse_m
        and calibration.max_error_m <= args.max_error_m
    )
    report = calibration.to_dict()
    report["acceptance"] = {
        "accepted": accepted,
        "max_rmse_m": args.max_rmse_m,
        "max_error_m": args.max_error_m,
    }
    if not accepted:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    np.save(args.output_npy, calibration.sim_T_map, allow_pickle=False)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
