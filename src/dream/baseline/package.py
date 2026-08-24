from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml


BASELINE_SCHEMA_VERSION = "dream_baseline_package/v1"
REQUIRED_ROLES = ("semantic_map", "scene_graph", "nav_map_yaml", "nav_map_pgm")
ROLE_DESTINATIONS = {
    "semantic_map": "semantic/semantic_map.pkl",
    "scene_graph": "scene_graph/total_scene_graph_latest.json",
    "object_registry": "scene_graph/object_registry.json",
    "nav_map_yaml": "navigation/map.yaml",
    "nav_map_pgm": "navigation/map.pgm",
    "lidar_map": "lidar/lidar_map.pcd",
    "lidar_trajectory": "lidar/optimized_trajectory.json",
    "alignment": "calibration/T_lidar_map_from_colmap_world.json",
    "camera_extrinsics": "calibration/T_base_camera.yaml",
    "qa_report": "qa/alignment_report.json",
    "colmap_frames": "colmap/frames.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_fine_grained(node_id: str, node: Any) -> bool:
    return "::local::" in node_id or (
        isinstance(node, dict) and node.get("source") == "local_fine_grained_image"
    )


def strip_fine_grained_graph(payload: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    result = json.loads(json.dumps(payload))
    nodes = result.get("nodes") if isinstance(result.get("nodes"), dict) else {}
    dropped = {
        str(node_id)
        for node_id, node in nodes.items()
        if _is_fine_grained(str(node_id), node)
    }
    result["nodes"] = {
        node_id: node for node_id, node in nodes.items() if str(node_id) not in dropped
    }
    result["edges"] = [
        edge
        for edge in (result.get("edges") or [])
        if str(edge.get("child_id") or edge.get("target") or "") not in dropped
        and str(edge.get("parent_id") or edge.get("source") or "") not in dropped
    ]
    for node in result["nodes"].values():
        if isinstance(node, dict):
            node["children"] = [
                child for child in (node.get("children") or []) if str(child) not in dropped
            ]
    result["inspection_history"] = []
    result["baseline_policy"] = "immutable_fixtures_only_reinspect_dynamic_objects"
    result.setdefault("summary", {})["stripped_fine_grained_objects"] = len(dropped)
    return result, len(dropped)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _copy_asset(role: str, source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if role == "scene_graph":
        payload = json.loads(source.read_text(encoding="utf-8"))
        stripped, _ = strip_fine_grained_graph(payload)
        _atomic_json(destination, stripped)
        return
    if role == "nav_map_yaml":
        metadata = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        metadata["image"] = "map.pgm"
        destination.write_text(
            yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        return
    shutil.copy2(source, destination)


@dataclass(frozen=True)
class BaselineVerification:
    ok: bool
    package_dir: Path
    package_id: str
    checked_files: int
    errors: tuple[str, ...]
    manifest: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "package_dir": str(self.package_dir),
            "package_id": self.package_id,
            "checked_files": self.checked_files,
            "errors": list(self.errors),
        }


def load_baseline_manifest(package_dir: str | Path) -> dict[str, Any]:
    root = Path(package_dir).expanduser().resolve()
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if payload.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(f"unsupported baseline schema: {payload.get('schema_version')}")
    return payload


def verify_baseline_package(package_dir: str | Path) -> BaselineVerification:
    root = Path(package_dir).expanduser().resolve()
    errors: list[str] = []
    try:
        manifest = load_baseline_manifest(root)
    except Exception as exc:
        return BaselineVerification(False, root, "", 0, (repr(exc),), {})
    assets = manifest.get("assets") if isinstance(manifest.get("assets"), dict) else {}
    for role in REQUIRED_ROLES:
        if role not in assets:
            errors.append(f"missing required asset role: {role}")
    checked = 0
    for role, record in assets.items():
        relative = Path(str(record.get("path") or ""))
        if relative.is_absolute() or ".." in relative.parts:
            errors.append(f"unsafe asset path for {role}: {relative}")
            continue
        path = root / relative
        if not path.is_file():
            errors.append(f"missing asset for {role}: {relative}")
            continue
        checked += 1
        digest = sha256_file(path)
        if digest != record.get("sha256"):
            errors.append(f"sha256 mismatch for {role}: {relative}")
        if int(path.stat().st_size) != int(record.get("size_bytes", -1)):
            errors.append(f"size mismatch for {role}: {relative}")
    return BaselineVerification(
        not errors,
        root,
        str(manifest.get("package_id") or ""),
        checked,
        tuple(errors),
        manifest,
    )


def build_baseline_package(
    destination: str | Path,
    *,
    assets: Mapping[str, str | Path],
    map_frame: str = "map",
    source_metadata: Mapping[str, Any] | None = None,
    make_read_only: bool = True,
) -> dict[str, Any]:
    final = Path(destination).expanduser().resolve()
    if final.exists():
        raise FileExistsError(f"baseline package already exists and will not be overwritten: {final}")
    unknown = set(assets) - set(ROLE_DESTINATIONS)
    if unknown:
        raise ValueError(f"unsupported baseline asset roles: {sorted(unknown)}")
    missing = [role for role in REQUIRED_ROLES if role not in assets]
    if missing:
        raise ValueError(f"missing required baseline assets: {missing}")

    temporary = final.with_name(f".{final.name}.{os.getpid()}.building")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    records: dict[str, dict[str, Any]] = {}
    try:
        for role, raw_source in assets.items():
            source = Path(raw_source).expanduser().resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
            relative = Path(ROLE_DESTINATIONS[role])
            if role == "lidar_map" and source.suffix:
                relative = relative.with_suffix(source.suffix.lower())
            target = temporary / relative
            _copy_asset(role, source, target)
            records[role] = {
                "path": relative.as_posix(),
                "sha256": sha256_file(target),
                "size_bytes": int(target.stat().st_size),
                "source_path": str(source),
            }

        scene_graph = json.loads(
            (temporary / ROLE_DESTINATIONS["scene_graph"]).read_text(encoding="utf-8")
        )
        nodes = scene_graph.get("nodes") if isinstance(scene_graph.get("nodes"), dict) else {}
        fixtures = {
            str(node_id): str(node.get("class_name") or "")
            for node_id, node in nodes.items()
            if isinstance(node, dict) and str(node.get("class_name") or "").lower() != "floor"
        }
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        manifest = {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "package_id": final.name,
            "created_at": created_at,
            "immutable": True,
            "map_frame": str(map_frame),
            "assets": records,
            "fixture_summary": {
                "count": len(fixtures),
                "objects": fixtures,
            },
            "source_metadata": dict(source_metadata or {}),
            "usage": {
                "policy": "Never write runtime data into this directory. Create a new incremental session for every test.",
                "verify_command": f"python tools/verify_dream_baseline_package.py --baseline-package {final}",
            },
        }
        _atomic_json(temporary / "manifest.json", manifest)
        (temporary / "BASELINE_READ_ONLY.txt").write_text(
            "This directory is an immutable DREAM baseline. Create a new incremental run instead of editing files here.\n",
            encoding="utf-8",
        )
        os.replace(temporary, final)
        if make_read_only:
            for path in final.rglob("*"):
                if path.is_file():
                    path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        verification = verify_baseline_package(final)
        if not verification.ok:
            raise RuntimeError(f"new baseline package failed verification: {verification.errors}")
        return manifest
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
