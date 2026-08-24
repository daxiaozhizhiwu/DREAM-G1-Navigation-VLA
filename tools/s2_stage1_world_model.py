#!/usr/bin/env python3
"""Replay standardized S2 captures through the read-only Stage-1 world model.

This entry point is intentionally filesystem-only.  It does not import rclpy,
publish TF, call NavigateToPose, or send chassis commands.  A live ROS adapter
can later construct the same ``S2Stage1Observation`` objects from the frozen
``/s2_relay/*`` subscription contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.scene_graph.s2_stage1_world_model import (  # noqa: E402
    S2Stage1Observation,
    S2Stage1WorldModel,
    S2Stage1WorldModelConfig,
)


def _parse_names(raw: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            " ".join(value.strip().lower().replace("_", " ").split())
            for value in str(raw or "").split(",")
            if value.strip()
        )
    )


def _resolve_path(base: Path, raw: Any) -> Path | None:
    text = str(raw or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _load_numpy_or_inline(
    payload: dict[str, Any],
    *,
    inline_key: str,
    path_key: str,
    base: Path,
    dtype: Any,
) -> np.ndarray | None:
    if payload.get(inline_key) is not None:
        return np.asarray(payload[inline_key], dtype=dtype)
    path = _resolve_path(base, payload.get(path_key))
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        keys = list(loaded.keys())
        if len(keys) != 1:
            loaded.close()
            raise ValueError(f"{path} must contain exactly one array")
        array = np.asarray(loaded[keys[0]], dtype=dtype)
        loaded.close()
        return array
    return np.asarray(loaded, dtype=dtype)


def _load_rgb(payload: dict[str, Any], base: Path) -> np.ndarray | None:
    if payload.get("rgb") is not None:
        return np.asarray(payload["rgb"], dtype=np.uint8)
    path = _resolve_path(base, payload.get("rgb_path"))
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _observation_from_record(
    payload: dict[str, Any],
    *,
    base: Path,
    allow_candidate_only: bool,
) -> S2Stage1Observation:
    rgb = _load_rgb(payload, base)
    depth = _load_numpy_or_inline(
        payload,
        inline_key="sparse_depth_m",
        path_key="sparse_depth_path",
        base=base,
        dtype=np.float32,
    )
    intrinsics = _load_numpy_or_inline(
        payload,
        inline_key="intrinsics",
        path_key="intrinsics_path",
        base=base,
        dtype=np.float32,
    )
    camera_pose = _load_numpy_or_inline(
        payload,
        inline_key="camera_pose",
        path_key="camera_pose_path",
        base=base,
        dtype=np.float32,
    )
    complete = all(
        value is not None for value in (rgb, depth, intrinsics, camera_pose)
    )
    if not complete and not allow_candidate_only:
        raise ValueError(
            "standardized replay requires RGB, sparse depth, intrinsics, and "
            "T_map_camera; use --allow-candidate-only-replay only for offline "
            "logic tests, never as a real-sensor result"
        )
    source = dict(payload.get("source") or {})
    source["replay_input_complete"] = bool(complete)
    source["candidate_only_replay"] = bool(not complete)
    return S2Stage1Observation(
        frame=int(payload["frame"]),
        capture_stamp=float(payload["capture_stamp"]),
        map_session_id=str(payload["map_session_id"]),
        map_revision=int(payload["map_revision"]),
        map_available=bool(payload.get("map_available", False)),
        rgb=rgb,
        sparse_depth_m=depth,
        intrinsics=intrinsics,
        camera_pose=camera_pose,
        proposals=list(payload.get("proposals") or []),
        source=source,
        map_metadata=dict(payload.get("map_metadata") or {}),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--fixture-classes",
        required=True,
        help="Frozen comma-separated coarse fixture taxonomy.",
    )
    parser.add_argument(
        "--inspection-classes",
        default="",
        help="Advisory queue subset; defaults to all fixture classes.",
    )
    parser.add_argument("--min-confirmations", type=int, default=3)
    parser.add_argument("--association-distance-m", type=float, default=0.80)
    parser.add_argument(
        "--allow-candidate-only-replay",
        action="store_true",
        help=(
            "Permit proposal-only offline logic tests. Outputs are explicitly "
            "marked candidate_only_replay and are not real-sensor evidence."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_jsonl).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    fixture_labels = _parse_names(args.fixture_classes)
    inspection_labels = (
        _parse_names(args.inspection_classes)
        if str(args.inspection_classes).strip()
        else fixture_labels
    )
    config = S2Stage1WorldModelConfig(
        fixture_labels=fixture_labels,
        inspection_labels=inspection_labels,
        min_confirmations=int(args.min_confirmations),
        association_distance_m=float(args.association_distance_m),
    )
    model = S2Stage1WorldModel(config=config, output_dir=output_dir)
    processed = 0
    latest: dict[str, Any] | None = None
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("record is not a JSON object")
                observation = _observation_from_record(
                    payload,
                    base=input_path.parent,
                    allow_candidate_only=bool(args.allow_candidate_only_replay),
                )
                latest = model.ingest(observation)
                processed += 1
            except Exception as exc:
                raise RuntimeError(
                    f"failed at {input_path}:{line_number}: {type(exc).__name__}: {exc}"
                ) from exc
    if processed == 0 or latest is None:
        raise RuntimeError("input JSONL contained no observations")
    summary = {
        "schema_version": "dream/s2-stage1-replay-summary/v1",
        "input_jsonl": str(input_path),
        "output_dir": str(output_dir),
        "processed_observations": processed,
        "last_frame": latest["frame"],
        "map_session_id": latest["map_session_id"],
        "authoritative_fixture_count": latest["authoritative_fixture_count"],
        "suggested_inspection_count": latest["suggested_inspection_count"],
        "read_only": True,
        "motion_authorized": False,
        "negative_evidence_enabled": False,
        "ground_truth_used": False,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

