#!/usr/bin/env python3
"""Freeze a consistent processed prefix from an interrupted simulation run."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from simulated_world_model_experiment import load_episode_config


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def wrap_angle(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def trajectory_quality(frames: list[dict[str, Any]], max_translation_m: float = 0.5) -> dict[str, Any]:
    positions = np.asarray([frame["base_position"][:3] for frame in frames], dtype=np.float64)
    yaws = np.asarray([frame.get("base_yaw_rad", 0.0) for frame in frames], dtype=np.float64)
    steps = np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1) if len(positions) > 1 else np.asarray([])
    yaw_steps = (
        np.abs([wrap_angle(value) for value in np.diff(yaws)]) * 180.0 / math.pi
        if len(yaws) > 1
        else np.asarray([])
    )

    def stats(values: np.ndarray) -> dict[str, float]:
        if values.size == 0:
            return {"mean": 0.0, "max": 0.0, "p95": 0.0}
        return {
            "mean": float(np.mean(values)),
            "max": float(np.max(values)),
            "p95": float(np.percentile(values, 95)),
        }

    navigation = [frame.get("navigation_execution") or {} for frame in frames]
    fallbacks = sum(item.get("source") == "oracle_random_fallback" for item in navigation)
    return {
        "execution_mode": "recovered_pose_set_at_capture_points",
        "navigation_policy": "dream_frontier_with_oracle_navigation_executor",
        "dream_frontier_policy_connected": True,
        "physical_dynamics_navigation": False,
        "step_distance_m": stats(steps),
        "step_yaw_deg": stats(np.asarray(yaw_steps)),
        "travelled_m": float(np.sum(steps)),
        "unique_xy_1cm": len({(round(float(x), 2), round(float(y), 2)) for x, y in positions[:, :2]}),
        "max_allowed_keyframe_translation_m": float(max_translation_m),
        "keyframe_spacing_pass": bool(not steps.size or float(np.max(steps)) <= max_translation_m),
        "navigation_command_steps": max(0, len(frames) - 1),
        "oracle_random_fallback_steps": int(fallbacks),
        "oracle_random_fallback_ratio": float(fallbacks / max(1, len(frames) - 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    episode = Path(args.episode_dir).expanduser().resolve()
    manifest_path = episode / "episode_manifest.json"
    manifest = load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(manifest_path)
    paths = {key: Path(value) for key, value in manifest.get("paths", {}).items()}
    capture = paths.get("capture", episode / "01_capture")
    mapping = paths.get("mapping", episode / "02_mapping")
    live_status = load_json(mapping / "live_status.json", {})
    existing_mapping_summary = load_json(mapping / "run_summary.json", {})
    finalized_map_exists = (mapping / "semantic_map.pkl").is_file()
    if (
        finalized_map_exists
        and isinstance(existing_mapping_summary, dict)
        and int(existing_mapping_summary.get("processed_frames", 0)) > 0
    ):
        processed_frames = int(existing_mapping_summary.get("processed_frames", 0))
        prefix_source = "gracefully_finalized_semantic_map"
        selected_checkpoint = None
    else:
        checkpoints = sorted((mapping / "semantic_map_checkpoints").glob("semantic_map_frame_*.pkl"))
        checkpoint_frames = []
        for checkpoint in checkpoints:
            try:
                checkpoint_frames.append(int(checkpoint.stem.rsplit("_", 1)[-1]))
            except ValueError:
                continue
        if checkpoint_frames and (mapping / "semantic_map_live.pkl").is_file():
            processed_frames = max(checkpoint_frames)
            prefix_source = "latest_persisted_semantic_checkpoint"
            selected_checkpoint = mapping / "semantic_map_checkpoints" / (
                f"semantic_map_frame_{processed_frames:06d}.pkl"
            )
        else:
            processed_frames = int(live_status.get("processed_frames", 0))
            prefix_source = "live_status_without_checkpoint_evidence"
            selected_checkpoint = None
    if processed_frames <= 0:
        raise RuntimeError("live_status.json does not contain any processed frames")

    marker_paths = sorted((capture / "live_frames").glob("*.json"))
    markers = [load_json(path) for path in marker_paths]
    markers = [item for item in markers if isinstance(item, dict)]
    markers.sort(key=lambda item: int(item.get("image_id", -1)))
    frames = [item for item in markers if int(item.get("image_id", -1)) < processed_frames]
    if len(frames) != processed_frames:
        raise RuntimeError(
            f"processed prefix is incomplete: status={processed_frames}, recovered_markers={len(frames)}"
        )

    frames_path = capture / "frames.json"
    summary_path = capture / "summary.json"
    mapping_summary_path = mapping / "run_summary.json"
    for output in (frames_path, summary_path):
        if output.exists() and not args.force:
            raise FileExistsError(f"refusing to overwrite existing recovery output: {output}")

    # Final graph extraction must consume exactly the same semantic prefix as
    # frames.json. semantic_map_live.pkl may be newer than the last complete
    # checkpoint if interruption happened between its two checkpoint writes.
    if selected_checkpoint is not None:
        recovered_map = mapping / "semantic_map.pkl"
        temporary_map = recovered_map.with_suffix(".pkl.tmp")
        shutil.copy2(selected_checkpoint, temporary_map)
        temporary_map.replace(recovered_map)

    config, config_used = load_episode_config(episode, manifest)
    simulation = config.get("simulation") or {}
    sensor = config.get("sensor") or {}
    taxonomy = config.get("taxonomy") or {}
    sensor_config = load_json(capture / "sim_sensor_config.json", {})
    quality = trajectory_quality(frames)
    write_json(
        frames_path,
        {
            "frames": frames,
            "recovered_from_interrupted_episode": True,
            "processed_prefix_frames": processed_frames,
            "processed_prefix_source": prefix_source,
            "captured_frames_available": len(markers),
            "unprocessed_frames_excluded": max(0, len(markers) - processed_frames),
        },
    )
    write_json(
        summary_path,
        {
            "scene": simulation.get("scene", manifest.get("scene")),
            "quick_load": bool(simulation.get("quick_load", False)),
            "output_dir": str(capture),
            "num_frames": processed_frames,
            "captured_frames_available": len(markers),
            "unprocessed_frames_excluded": max(0, len(markers) - processed_frames),
            "image_width": int(sensor.get("width", frames[0].get("width", 0))),
            "image_height": int(sensor.get("height", frames[0].get("height", 0))),
            "camera_height": float(sensor.get("camera_height_m", 0.0)),
            "trajectory_mode": simulation.get("trajectory_mode"),
            "robot_model": simulation.get("robot_model"),
            "sensor_profile": sensor.get("profile"),
            "stop_requested": True,
            "stop_payload": {"source": "recovered_after_interrupt", "original_failure": manifest.get("failure_reason")},
            "sensor_provenance": sensor_config.get("data_provenance"),
            "trajectory_quality": quality,
            "lidar_enabled": bool((sensor.get("lidar") or {}).get("enabled", False)),
            "hide_proxy_robot": bool(simulation.get("hide_proxy_robot", True)),
            "visual_robot_import": sensor_config.get("embodiment", {}).get("visible_robot_import"),
            "config_used_for_recovery": str(config_used),
            "recovered_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    )
    mapping_metrics = live_status.get("mapping_metrics") or {}
    visited = load_json(mapping / "visited_fixtures.json", {})
    if not mapping_summary_path.is_file():
        write_json(
            mapping_summary_path,
            {
                "processed_frames": processed_frames,
                "expected_frames": live_status.get("expected_frames"),
                "semantic_points": live_status.get("semantic_points"),
                "explored_cells": mapping_metrics.get("explored_cells"),
                "free_cells": mapping_metrics.get("free_cells"),
                "frontier_cells": mapping_metrics.get("frontier_cells"),
                "pose_protocol": live_status.get("pose_protocol"),
                "fixture_classes": taxonomy.get("fixture_classes", []),
                "visited_fixtures": visited.get("visited", []),
                "seconds_total": live_status.get("seconds_total"),
                "stop_reason": "interrupted_prefix_recovered",
                "navigation_map_source": live_status.get("navigation_map_source"),
                "lidar_metrics": live_status.get("lidar_metrics"),
                "latest_navigation_command": live_status.get("navigation_command"),
                "pending_fixture_count": mapping_metrics.get("pending_fixture_count"),
                "recovered_from_live_status": True,
                "processed_prefix_source": prefix_source,
                "selected_semantic_checkpoint": (
                    str(selected_checkpoint) if selected_checkpoint is not None else None
                ),
            },
        )
    manifest["recovery"] = {
        "original_status": manifest.get("status"),
        "original_failure_reason": manifest.get("failure_reason"),
        "processed_prefix_frames": processed_frames,
        "processed_prefix_source": prefix_source,
        "selected_semantic_checkpoint": (
            str(selected_checkpoint) if selected_checkpoint is not None else None
        ),
        "captured_frames_available": len(markers),
        "unprocessed_frames_excluded": max(0, len(markers) - processed_frames),
        "recovered_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    manifest["status"] = "recovered_prefix"
    write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "ok": True,
                "episode": str(episode),
                "processed_prefix_frames": processed_frames,
                "processed_prefix_source": prefix_source,
                "selected_semantic_checkpoint": (
                    str(selected_checkpoint) if selected_checkpoint is not None else None
                ),
                "captured_frames_available": len(markers),
                "unprocessed_frames_excluded": max(0, len(markers) - processed_frames),
                "frames_json": str(frames_path),
                "capture_summary": str(summary_path),
                "mapping_summary": str(mapping_summary_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
