from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_frame_path(episode: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = episode / path
    return path.resolve()


def _relative_or_absolute(path: Path, episode: Path) -> str:
    try:
        return str(path.relative_to(episode))
    except ValueError:
        return str(path)


@dataclass(frozen=True)
class EpisodeProtocol:
    episode_dir: Path
    output_dir: Path
    frame_manifest: Path
    observation_stream: Path
    conceptgraphs_root: Path
    conceptgraphs_config: Path
    protocol_manifest: Path


def load_episode_frames(
    episode_dir: Path,
    *,
    max_frames: int | None = None,
) -> list[dict[str, Any]]:
    episode = episode_dir.expanduser().resolve()
    payload = _read_json(episode / "01_capture" / "frames.json")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"episode has no frames: {episode}")
    required = ("rgb_path", "depth_path", "intrinsics_path", "camera_pose_path")
    normalized: list[dict[str, Any]] = []
    for index, source in enumerate(frames):
        if not isinstance(source, dict):
            raise ValueError(f"invalid frame {index}")
        missing = [key for key in required if not source.get(key)]
        if missing:
            raise ValueError(f"frame {index} missing {missing}")
        item = {
            "frame_index": index,
            "image_id": int(source.get("image_id", index)),
            "width": int(source["width"]),
            "height": int(source["height"]),
            "camera_params": [float(v) for v in source["camera_params"][:4]],
        }
        for key in required:
            path = _resolve_frame_path(episode, str(source[key]))
            if not path.is_file():
                raise FileNotFoundError(path)
            item[key] = _relative_or_absolute(path, episode)
        if source.get("base_pose_path"):
            path = _resolve_frame_path(episode, str(source["base_pose_path"]))
            if path.is_file():
                item["base_pose_path"] = _relative_or_absolute(path, episode)
        normalized.append(item)
    if max_frames is not None:
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        normalized = normalized[:max_frames]
    return normalized


def _write_observation_stream(
    episode: Path,
    destination: Path,
    *,
    max_frame_index: int | None = None,
) -> dict[str, Any]:
    raw_snapshots = sorted((episode / "02_mapping").glob("fixture_candidates_frame_*.json"))
    if raw_snapshots:
        lines: list[str] = []
        observation_count = 0
        for path in raw_snapshots:
            payload = _read_json(path)
            frame = int(payload.get("frame", 0))
            if max_frame_index is not None and frame > max_frame_index:
                continue
            observations = []
            for index, node in enumerate(payload.get("observed_candidates") or []):
                observations.append(
                    {
                        "source_node_id": f"frame_{frame:06d}_proposal_{index:04d}",
                        "class_name": str(node.get("class_name", "unknown")),
                        "center": node.get("center"),
                        "bbox_min": node.get("bbox_min"),
                        "bbox_max": node.get("bbox_max"),
                        "confidence": float(node.get("confidence", 0.0)),
                        "parent_id": "floor_0",
                        "parent_relation": "on",
                    }
                )
            lines.append(json.dumps({"frame": frame, "observations": observations}, ensure_ascii=False))
            observation_count += len(observations)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {
            "snapshots": len(lines),
            "observations": observation_count,
            "source": "raw_fixture_candidates",
        }

    snapshots = sorted((episode / "02_mapping").glob("fixture_scene_graph_frame_*.json"))
    previous_frame = -1
    lines: list[str] = []
    observation_count = 0
    for path in snapshots:
        graph = _read_json(path)
        frame = int(graph.get("frame", previous_frame + 1))
        if max_frame_index is not None and frame > max_frame_index:
            continue
        observations: list[dict[str, Any]] = []
        for node_id, node in (graph.get("nodes") or {}).items():
            if node_id == "floor_0" or str(node.get("class_name", "")).lower() == "floor":
                continue
            last_seen = int(node.get("last_seen_frame", frame))
            if last_seen <= previous_frame or last_seen > frame:
                continue
            observations.append(
                {
                    "source_node_id": str(node_id),
                    "class_name": str(node.get("class_name", "unknown")),
                    "center": node.get("center"),
                    "bbox_min": node.get("bbox_min"),
                    "bbox_max": node.get("bbox_max"),
                    "confidence": float(node.get("confidence", 0.0)),
                    "parent_id": node.get("parent_id") or "floor_0",
                    "parent_relation": node.get("parent_relation") or "on",
                }
            )
        lines.append(json.dumps({"frame": frame, "observations": observations}, ensure_ascii=False))
        observation_count += len(observations)
        previous_frame = frame
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "snapshots": len(lines),
        "observations": observation_count,
        "source": "confirmed_track_deltas_legacy_fallback",
    }


def _safe_link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    try:
        destination.symlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def _export_conceptgraphs(episode: Path, frames: list[dict[str, Any]], root: Path) -> Path:
    scene = root / "scene"
    for subdir in ("rgb", "depth", "poses"):
        (scene / subdir).mkdir(parents=True, exist_ok=True)
    conversion = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    for item in frames:
        index = int(item["frame_index"])
        rgb = episode / item["rgb_path"] if not Path(item["rgb_path"]).is_absolute() else Path(item["rgb_path"])
        depth = episode / item["depth_path"] if not Path(item["depth_path"]).is_absolute() else Path(item["depth_path"])
        pose_path = episode / item["camera_pose_path"] if not Path(item["camera_pose_path"]).is_absolute() else Path(item["camera_pose_path"])
        # The upstream RealsenseDataset globs *.jpg but OpenCV decodes by file
        # signature, so linking the lossless PNG avoids an unnecessary JPEG pass.
        _safe_link(rgb, scene / "rgb" / f"{index:06d}.jpg")
        _safe_link(depth, scene / "depth" / f"{index:06d}.png")
        c2w = np.asarray(np.load(pose_path), dtype=np.float32).reshape(4, 4)
        # RealsenseDataset applies P @ pose @ P.T when loading. Pre-convert so
        # its returned pose equals the canonical DREAM camera-to-world matrix.
        np.save(scene / "poses" / f"{index:06d}.npy", conversion @ c2w @ conversion.T)
    first = frames[0]
    fx, fy, cx, cy = first["camera_params"]
    config = {
        "dataset_name": "realsense",
        "camera_params": {
            "image_width": int(first["width"]),
            "image_height": int(first["height"]),
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(cx),
            "cy": float(cy),
            "png_depth_scale": 1000.0,
        },
    }
    config_path = root / "dream_realsense_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def prepare_episode_protocol(
    episode_dir: Path,
    *,
    output_dir: Path | None = None,
    export_conceptgraphs: bool = True,
    max_frames: int | None = None,
) -> EpisodeProtocol:
    episode = episode_dir.expanduser().resolve()
    output = (output_dir or episode / "08_paper_baselines").expanduser().resolve()
    protocol_dir = output / "protocol"
    frames = load_episode_frames(episode, max_frames=max_frames)
    frame_manifest = protocol_dir / "frames.json"
    _atomic_json(
        frame_manifest,
        {
            "schema_version": "pbd-ag/baseline-input/v1",
            "episode_dir": str(episode),
            "ground_truth_exposed_to_algorithm": False,
            "frames": frames,
        },
    )
    observation_stream = protocol_dir / "fixture_observations.jsonl"
    observation_stats = _write_observation_stream(
        episode,
        observation_stream,
        max_frame_index=len(frames) - 1 if max_frames is not None else None,
    )
    conceptgraphs_root = protocol_dir / "conceptgraphs_dataset"
    conceptgraphs_config = conceptgraphs_root / "dream_realsense_config.yaml"
    if export_conceptgraphs:
        conceptgraphs_config = _export_conceptgraphs(episode, frames, conceptgraphs_root)
    manifest_path = protocol_dir / "protocol_manifest.json"
    _atomic_json(
        manifest_path,
        {
            "schema_version": "pbd-ag/baseline-protocol/v1",
            "episode_dir": str(episode),
            "frame_count": len(frames),
            "max_frames_requested": max_frames,
            "observation_stream": observation_stats,
            "input_sha256": {
                "frames": _sha256(frame_manifest),
                "fixture_observations": _sha256(observation_stream),
            },
            "fairness": {
                "posed_rgbd_shared": True,
                "ground_truth_used_by_algorithms": False,
                "active_policy_requires_fresh_simulation_rollout": True,
            },
        },
    )
    return EpisodeProtocol(
        episode_dir=episode,
        output_dir=output,
        frame_manifest=frame_manifest,
        observation_stream=observation_stream,
        conceptgraphs_root=conceptgraphs_root,
        conceptgraphs_config=conceptgraphs_config,
        protocol_manifest=manifest_path,
    )
