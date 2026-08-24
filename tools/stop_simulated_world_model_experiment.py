#!/usr/bin/env python3
"""Request a running simulation episode to stop after its current frame."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument("--reason", default="user_requested_graceful_stop")
    args = parser.parse_args()

    episode = Path(args.episode_dir).expanduser().resolve()
    manifest_path = episode / "episode_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    capture = Path((manifest.get("paths") or {}).get("capture", episode / "01_capture"))
    request_path = capture / "stop_capture.json"
    payload = {
        "reason": str(args.reason),
        "requested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "requested_by": "stop_simulated_world_model_experiment.py",
        "ground_truth_used": False,
    }
    atomic_json(request_path, payload)
    print(
        json.dumps(
            {
                "ok": True,
                "episode_dir": str(episode),
                "request_path": str(request_path),
                "message": "The current frame will finish, then mapping and post-processing will finalize.",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
