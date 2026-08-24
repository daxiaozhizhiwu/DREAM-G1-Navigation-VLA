#!/usr/bin/env python3
"""Mirror the small G1 LiDAR map export into the current DREAM run directory."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from g1_semantic_lidar_alignment import (
        AlignmentConfig,
        TrajectoryAlignmentEstimator,
    )
except ImportError:  # Allows import as ``tools.sync_g1_lidar_map`` in tests.
    from tools.g1_semantic_lidar_alignment import (
        AlignmentConfig,
        TrajectoryAlignmentEstimator,
    )


RUNNING = True
REQUIRED_FILES = ("lidar_nav_map_latest.pgm", "lidar_nav_map_latest.yaml", "lidar_nav_map_latest.json")
OPTIONAL_FILES = ("lidar_nav_map_latest_raw.pgm",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://10.11.32.162:8766")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--timeout-sec", type=float, default=3.0)
    parser.add_argument(
        "--revision-retries",
        type=int,
        default=5,
        help="Retry a map snapshot when the exporter advances during the fetch.",
    )
    parser.add_argument(
        "--semantic-map-json",
        default="",
        help="DREAM nav_map_latest.json. Defaults to OUTPUT_DIR/nav_map_latest.json.",
    )
    parser.add_argument(
        "--alignment-state",
        default="",
        help="Persistent paired-pose state. Defaults to OUTPUT_DIR/lidar_semantic_alignment_samples.json.",
    )
    parser.add_argument("--alignment-max-pair-skew-sec", type=float, default=1.5)
    parser.add_argument("--alignment-min-samples", type=int, default=6)
    parser.add_argument("--alignment-min-inliers", type=int, default=5)
    parser.add_argument("--alignment-min-inlier-ratio", type=float, default=0.65)
    parser.add_argument("--alignment-min-translation-m", type=float, default=0.8)
    parser.add_argument("--alignment-min-yaw-deg", type=float, default=35.0)
    parser.add_argument("--alignment-position-inlier-m", type=float, default=0.20)
    parser.add_argument("--alignment-yaw-inlier-deg", type=float, default=12.0)
    parser.add_argument("--alignment-max-position-rmse-m", type=float, default=0.15)
    parser.add_argument("--alignment-max-yaw-rmse-deg", type=float, default=8.0)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def fetch(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def pgm_size(payload: bytes) -> tuple[int, int]:
    if not payload.startswith(b"P5"):
        raise ValueError("expected binary P5 PGM")
    tokens: list[bytes] = []
    for line in payload.splitlines()[1:]:
        line = line.split(b"#", 1)[0]
        tokens.extend(line.split())
        if len(tokens) >= 3:
            break
    if len(tokens) < 3:
        raise ValueError("incomplete PGM header")
    return int(tokens[0]), int(tokens[1])


def atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def sync_once(
    args: argparse.Namespace,
    output_dir: Path,
    estimator: TrajectoryAlignmentEstimator | None = None,
    *,
    alignment_state_path: Path | None = None,
    semantic_map_path: Path | None = None,
) -> dict[str, object]:
    base_url = args.base_url.rstrip("/")
    received_at = time.time()
    # The remote exporter atomically replaces each file, but a growing map can
    # legitimately advance between three independent HTTP requests.  Bracket
    # the raster/YAML fetch with metadata reads and publish only one coherent
    # revision.  This removes false data-loss alarms without ever combining
    # geometry and metadata from different map sessions.
    revision_retries = max(1, int(getattr(args, "revision_retries", 5)))
    last_revision_error = ""
    payloads: dict[str, bytes] = {}
    metadata: dict[str, object] = {}
    expected = (0, 0)
    for attempt in range(1, revision_retries + 1):
        before_payload = fetch(
            f"{base_url}/lidar_nav_map_latest.json", args.timeout_sec
        )
        before = json.loads(before_payload.decode("utf-8"))
        pgm_payload = fetch(
            f"{base_url}/lidar_nav_map_latest.pgm", args.timeout_sec
        )
        yaml_payload = fetch(
            f"{base_url}/lidar_nav_map_latest.yaml", args.timeout_sec
        )
        after_payload = fetch(
            f"{base_url}/lidar_nav_map_latest.json", args.timeout_sec
        )
        after = json.loads(after_payload.decode("utf-8"))
        before_revision = (
            before.get("map_updated_at"),
            before.get("width"),
            before.get("height"),
        )
        after_revision = (
            after.get("map_updated_at"),
            after.get("width"),
            after.get("height"),
        )
        raster_size = pgm_size(pgm_payload)
        after_size = (int(after["width"]), int(after["height"]))
        if before_revision == after_revision and raster_size == after_size:
            metadata = after
            expected = after_size
            payloads = {
                "lidar_nav_map_latest.pgm": pgm_payload,
                "lidar_nav_map_latest.yaml": yaml_payload,
                "lidar_nav_map_latest.json": after_payload,
            }
            break
        last_revision_error = (
            "map revision changed during fetch: "
            f"before={before_revision} after={after_revision} PGM={raster_size}"
        )
        if attempt < revision_retries:
            time.sleep(0.05)
    else:
        raise ValueError(last_revision_error or "could not fetch a coherent map revision")
    for name in OPTIONAL_FILES:
        try:
            payload = fetch(f"{base_url}/{name}", args.timeout_sec)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            raise
        if pgm_size(payload) == expected:
            payloads[name] = payload

    output_dir.mkdir(parents=True, exist_ok=True)
    semantic_map_path = semantic_map_path or (
        Path(str(getattr(args, "semantic_map_json", ""))).expanduser().resolve()
        if str(getattr(args, "semantic_map_json", "")).strip()
        else output_dir / "nav_map_latest.json"
    )
    alignment_state_path = alignment_state_path or (
        Path(str(getattr(args, "alignment_state", ""))).expanduser().resolve()
        if str(getattr(args, "alignment_state", "")).strip()
        else output_dir / "lidar_semantic_alignment_samples.json"
    )
    if estimator is None:
        estimator = TrajectoryAlignmentEstimator.load(alignment_state_path)
    if semantic_map_path.exists():
        try:
            semantic_metadata = json.loads(semantic_map_path.read_text(encoding="utf-8"))
            if not isinstance(semantic_metadata, dict):
                raise ValueError("semantic map metadata must be an object")
            estimator.add_metadata_pair(
                semantic_metadata,
                metadata,
                semantic_fallback_stamp=semantic_map_path.stat().st_mtime,
                lidar_fallback_stamp=received_at,
            )
        except (OSError, ValueError, json.JSONDecodeError):
            estimator.latest_pair_status = "semantic_pose_metadata_unreadable"
    else:
        estimator.latest_pair_status = "semantic_pose_file_missing"
    estimator.save(alignment_state_path)
    alignment = estimator.report()
    alignment["source_frame"] = str(metadata.get("frame_id") or "lidar_map")
    alignment["target_frame"] = "dream_semantic_map"
    alignment["semantic_pose_file"] = str(semantic_map_path)
    alignment["state_file"] = str(alignment_state_path)
    alignment["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    metadata["semantic_alignment"] = alignment
    payloads["lidar_nav_map_latest.json"] = (
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    # Publish the image/yaml first and the annotated JSON last.  Consumers that
    # observe the new JSON revision therefore cannot see stale raster files.
    for name, payload in payloads.items():
        if name == "lidar_nav_map_latest.json":
            continue
        atomic_write(output_dir / name, payload)
    atomic_write(
        output_dir / "lidar_nav_map_latest.json",
        payloads["lidar_nav_map_latest.json"],
    )
    return metadata


def main() -> None:
    global RUNNING
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    semantic_map_path = (
        Path(args.semantic_map_json).expanduser().resolve()
        if args.semantic_map_json
        else output_dir / "nav_map_latest.json"
    )
    alignment_state_path = (
        Path(args.alignment_state).expanduser().resolve()
        if args.alignment_state
        else output_dir / "lidar_semantic_alignment_samples.json"
    )
    alignment_config = AlignmentConfig(
        min_samples=max(2, int(args.alignment_min_samples)),
        min_inliers=max(2, int(args.alignment_min_inliers)),
        min_inlier_ratio=float(args.alignment_min_inlier_ratio),
        max_pair_time_skew_sec=float(args.alignment_max_pair_skew_sec),
        min_translation_baseline_m=float(args.alignment_min_translation_m),
        min_yaw_baseline_deg=float(args.alignment_min_yaw_deg),
        position_inlier_threshold_m=float(args.alignment_position_inlier_m),
        yaw_inlier_threshold_deg=float(args.alignment_yaw_inlier_deg),
        max_position_rmse_m=float(args.alignment_max_position_rmse_m),
        max_yaw_rmse_deg=float(args.alignment_max_yaw_rmse_deg),
    )
    estimator = TrajectoryAlignmentEstimator.load(
        alignment_state_path,
        config=alignment_config,
    )

    def stop(_signum: int, _frame: object) -> None:
        global RUNNING
        RUNNING = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    failures = 0
    while RUNNING:
        started = time.monotonic()
        try:
            metadata = sync_once(
                args,
                output_dir,
                estimator,
                alignment_state_path=alignment_state_path,
                semantic_map_path=semantic_map_path,
            )
            failures = 0
            alignment = metadata.get("semantic_alignment")
            alignment = alignment if isinstance(alignment, dict) else {}
            print(
                "[g1-lidar-sync] "
                f"{metadata.get('width')}x{metadata.get('height')} "
                f"resolution={metadata.get('resolution_m')} "
                f"pose_valid={metadata.get('pose_valid')} "
                f"alignment_valid={alignment.get('valid', False)} "
                f"samples={alignment.get('sample_count', 0)} "
                f"reason={alignment.get('reason', 'missing')}",
                flush=True,
            )
            if args.once:
                break
        except (OSError, ValueError, KeyError, json.JSONDecodeError, urllib.error.URLError) as exc:
            failures += 1
            print(f"[g1-lidar-sync] retry={failures}: {exc}", flush=True)
            if args.once:
                raise SystemExit(1) from exc
        delay = max(0.0, args.interval_sec - (time.monotonic() - started))
        time.sleep(delay)


if __name__ == "__main__":
    main()
