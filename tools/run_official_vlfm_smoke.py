#!/usr/bin/env python3
"""Run the official VLFM BLIP2-ITM value model on a canonical frame protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from dream.paper_baselines.vlfm_client import BLIP2ITMClient


def resolve(episode: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else episode / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server-url", default="http://127.0.0.1:12182/blip2itm")
    parser.add_argument("--target-text", default="bed")
    parser.add_argument("--timeout-sec", type=float, default=60.0)
    args = parser.parse_args()

    protocol = json.loads(args.frame_manifest.expanduser().read_text(encoding="utf-8"))
    episode = Path(protocol["episode_dir"])
    client = BLIP2ITMClient(url=args.server_url, timeout_sec=args.timeout_sec)
    scores = []
    for frame in protocol["frames"]:
        bgr = cv2.imread(str(resolve(episode, frame["rgb_path"])), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"failed to read frame {frame['frame_index']}")
        # BLIP2 server consumes the encoded visual content; use RGB consistently.
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        score = client.cosine(rgb, args.target_text)
        if not np.isfinite(score):
            raise RuntimeError(f"non-finite score for frame {frame['frame_index']}")
        scores.append({"frame_index": int(frame["frame_index"]), "score": float(score)})

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "vlfm_blip2itm",
        "fidelity": "official_value_model",
        "frame_manifest": str(args.frame_manifest.expanduser().resolve()),
        "processed_frames": len(scores),
        "target_text": args.target_text,
        "server_url": args.server_url,
        "scores": scores,
        "score_summary": {
            "min": float(min(item["score"] for item in scores)),
            "max": float(max(item["score"] for item in scores)),
            "mean": float(np.mean([item["score"] for item in scores])),
        },
        "ground_truth_used": False,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
