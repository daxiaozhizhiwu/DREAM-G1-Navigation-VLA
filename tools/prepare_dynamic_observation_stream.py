#!/usr/bin/env python3
"""Export GT-isolated dynamic observations and a time-aligned evaluation timeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    episode = args.episode_dir.expanduser().resolve()
    output = (args.output_dir or episode / "08_paper_baselines" / "dynamic_protocol").resolve()
    snapshots = sorted((episode / "02_mapping").glob("dynamic_candidates_frame_*.json"))
    if not snapshots:
        raise FileNotFoundError(f"no dynamic candidate snapshots in {episode / '02_mapping'}")

    batches = []
    for path in snapshots:
        payload = load_json(path)
        observations = []
        for index, candidate in enumerate(payload.get("observed_candidates") or []):
            observations.append(
                {
                    "source_node_id": str(
                        candidate.get("object_id")
                        or f"dynamic_frame_{int(payload['frame']):06d}_{index:04d}"
                    ),
                    "class_name": str(candidate.get("class_name") or "unknown"),
                    "center": candidate.get("center"),
                    "bbox_min": candidate.get("bbox_min"),
                    "bbox_max": candidate.get("bbox_max"),
                    "confidence": float(candidate.get("confidence", 0.0)),
                    "parent_id": candidate.get("parent_id") or "floor_0",
                    "parent_class_name": candidate.get("parent_class_name") or "floor",
                    "parent_relation": candidate.get("parent_relation") or "on",
                }
            )
        batches.append({"frame": int(payload["frame"]), "observations": observations})
    stream = output / "dynamic_observations.jsonl"
    stream.parent.mkdir(parents=True, exist_ok=True)
    stream.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in batches) + "\n",
        encoding="utf-8",
    )

    gt_candidates = [
        episode / "04_ground_truth" / "dynamic_object_timeline.json",
        episode / "01_capture" / "ground_truth" / "dynamic_object_timeline.json",
    ]
    gt_path = next((path for path in gt_candidates if path.is_file()), None)
    if gt_path is None:
        raise FileNotFoundError("dynamic_object_timeline.json is missing")
    gt = load_json(gt_path)
    gt_by_frame = {int(item["frame"]): item for item in gt.get("frames") or []}
    sampled_frames = []
    for batch in batches:
        frame = int(batch["frame"])
        if frame not in gt_by_frame:
            available = [index for index in gt_by_frame if index <= frame]
            if not available:
                raise ValueError(f"no ground-truth state at or before frame {frame}")
            source = gt_by_frame[max(available)]
        else:
            source = gt_by_frame[frame]
        sampled_frames.append({"frame": frame, "objects": source.get("objects") or {}})
    sampled_gt = {
        "schema_version": "pbd-ag/dynamic-object-timeline-sampled/v1",
        "source": str(gt_path),
        "frames": sampled_frames,
    }
    sampled_path = output / "dynamic_ground_truth_sampled.json"
    atomic_json(sampled_path, sampled_gt)
    manifest = {
        "schema_version": "pbd-ag/dynamic-protocol/v1",
        "ground_truth_exposed_to_algorithm": False,
        "observation_stream": str(stream),
        "sampled_ground_truth": str(sampled_path),
        "checkpoints": len(batches),
        "observations": sum(len(item["observations"]) for item in batches),
        "frames": [int(item["frame"]) for item in batches],
    }
    atomic_json(output / "dynamic_protocol_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
