"""Operator-reviewed inspection poses in the persistent reviewed-map frame."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA_VERSION = "dream/reviewed-inspection-viewpoints/v1"
NAVIGATION_MAP_SCHEMA_VERSION = "dream/navigation-map-inspection-viewpoints/v2"
DEFAULT_REQUIREMENTS = {"table_1": 1, "table_2": 1}
SAME_SESSION_ALIGNMENT_METHOD = (
    "same_mapping_session_frame_provenance_with_time_corrected_trajectory_crosscheck"
)


def alignment_is_dispatch_approved(value: Mapping[str, Any]) -> bool:
    """Return whether an alignment has one of the two audited approval bases."""

    if value.get("operator_reviewed") is True:
        return True
    return bool(
        value.get("method") == SAME_SESSION_ALIGNMENT_METHOD
        and value.get("same_session_frame_provenance_validated") is True
        and value.get("time_corrected_trajectory_crosscheck_passed") is True
        and value.get("dispatch_alignment_accepted") is True
    )


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_bundle(path: str | Path) -> tuple[Path, dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    value = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"bundle must be a JSON object: {resolved}")
    return resolved, value


def scene_objects_from_bundle(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    artifact = ((bundle.get("artifacts") or {}).get("scene_objects_json") or {}).get(
        "path"
    )
    if not artifact:
        raise ValueError("bundle has no scene_objects_json artifact")
    value = json.loads(
        Path(str(artifact)).expanduser().resolve().read_text(encoding="utf-8")
    )
    objects = value.get("objects") if isinstance(value, dict) else value
    if not isinstance(objects, list):
        raise ValueError("scene_objects artifact does not contain an object list")
    return [dict(item) for item in objects if isinstance(item, dict)]


def new_document(
    bundle_path: str | Path,
    *,
    requirements: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    resolved, bundle = load_bundle(bundle_path)
    required = {
        str(key): max(1, int(value))
        for key, value in (requirements or DEFAULT_REQUIREMENTS).items()
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "frame_id": "reviewed_map",
        "bundle_id": str(bundle.get("bundle_id") or resolved.stem),
        "bundle_path": str(resolved),
        "bundle_sha256": _sha256(resolved),
        "requirements": required,
        "operator_reviewed": False,
        "created_at": _now(),
        "updated_at": _now(),
        "viewpoints": {object_id: [] for object_id in required},
    }


def new_navigation_map_document(
    bundle_path: str | Path,
    *,
    navigation_map: Mapping[str, Any],
    requirements: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Create a pose review bound to one exact approved LiDAR map.

    The persistent semantic scene and a navigation OccupancyGrid are different
    authorities.  This document deliberately stores goals in the latter and
    pins them to its content digest so a later FAST-LIO session cannot silently
    reinterpret the same numbers in a different ``map`` frame.
    """

    resolved, bundle = load_bundle(bundle_path)
    required = {
        str(key): max(1, int(value))
        for key, value in (requirements or DEFAULT_REQUIREMENTS).items()
    }
    content_sha256 = str(navigation_map.get("content_sha256") or "").strip()
    if len(content_sha256) != 64 or any(
        character not in "0CHANGE_ME789abcdefABCDEF"
        for character in content_sha256
    ):
        raise ValueError("navigation map requires a 64-character hexadecimal content_sha256")
    return {
        "schema_version": NAVIGATION_MAP_SCHEMA_VERSION,
        "frame_id": "navigation_map",
        "bundle_id": str(bundle.get("bundle_id") or resolved.stem),
        "bundle_path": str(resolved),
        "bundle_sha256": _sha256(resolved),
        "navigation_map": {
            "map_id": str(navigation_map.get("map_id") or ""),
            "content_sha256": content_sha256,
            "frame_id": str(navigation_map.get("frame_id") or "map"),
            "frame_semantics": str(navigation_map.get("frame_semantics") or ""),
            "yaml": str(navigation_map.get("yaml") or ""),
            "pgm": str(navigation_map.get("pgm") or ""),
            "resolution_m": float(navigation_map.get("resolution_m") or 0.0),
            "origin": [float(value) for value in (navigation_map.get("origin") or [])],
            "mode": str(navigation_map.get("mode") or "trinary"),
            "negate": int(navigation_map.get("negate", 0)),
            "occupied_thresh": float(navigation_map.get("occupied_thresh", 0.65)),
            "free_thresh": float(navigation_map.get("free_thresh", 0.196)),
            "g1map": str(navigation_map.get("g1map") or ""),
            "g1map_sha256": str(navigation_map.get("g1map_sha256") or ""),
            "g1map_format": str(navigation_map.get("g1map_format") or ""),
            "g1map_anchor_pose": [
                float(value)
                for value in (navigation_map.get("g1map_anchor_pose") or [])
            ],
        },
        "requirements": required,
        "operator_reviewed": False,
        "created_at": _now(),
        "updated_at": _now(),
        "viewpoints": {object_id: [] for object_id in required},
    }


def validate_document(
    value: Mapping[str, Any],
    *,
    bundle: Mapping[str, Any] | None = None,
    required_counts: Mapping[str, int] | None = None,
    require_operator_reviewed: bool = True,
) -> list[str]:
    errors: list[str] = []
    schema_version = str(value.get("schema_version") or "")
    navigation_map_document = schema_version == NAVIGATION_MAP_SCHEMA_VERSION
    if schema_version not in {SCHEMA_VERSION, NAVIGATION_MAP_SCHEMA_VERSION}:
        errors.append("unsupported schema_version")
    expected_frame = "navigation_map" if navigation_map_document else "reviewed_map"
    if value.get("frame_id") != expected_frame:
        errors.append(f"frame_id must be {expected_frame}")
    if navigation_map_document:
        map_contract = value.get("navigation_map") or {}
        if not isinstance(map_contract, Mapping):
            errors.append("navigation_map must be an object")
        else:
            digest = str(map_contract.get("content_sha256") or "")
            if len(digest) != 64 or any(
                character not in "0CHANGE_ME789abcdefABCDEF"
                for character in digest
            ):
                errors.append(
                    "navigation_map.content_sha256 must contain 64 hexadecimal characters"
                )
            if str(map_contract.get("frame_id") or "") != "map":
                errors.append("navigation_map.frame_id must be map")
            # Geometry fields were added after the first v2 fixtures.  Keep
            # those documents readable, while requiring the complete group
            # whenever any geometry field is present.  Dispatch-capable fixed
            # map consumers independently require and compare every field.
            geometry_keys = {
                "resolution_m", "origin", "mode", "negate",
                "occupied_thresh", "free_thresh",
            }
            if geometry_keys.intersection(map_contract):
                try:
                    resolution = float(map_contract.get("resolution_m"))
                    origin = [float(number) for number in map_contract.get("origin")]
                    negate = int(map_contract.get("negate", 0))
                    occupied_thresh = float(map_contract.get("occupied_thresh", 0.65))
                    free_thresh = float(map_contract.get("free_thresh", 0.196))
                    if resolution <= 0.0 or len(origin) != 3 or not all(
                        math.isfinite(number) for number in [resolution, *origin, occupied_thresh, free_thresh]
                    ):
                        raise ValueError
                    if negate not in {0, 1} or not (0.0 <= free_thresh < occupied_thresh <= 1.0):
                        raise ValueError
                except (TypeError, ValueError):
                    errors.append("navigation_map geometry/threshold metadata is invalid")
    if require_operator_reviewed and value.get("operator_reviewed") is not True:
        errors.append("operator_reviewed is not true")
    if bundle is not None and str(value.get("bundle_id") or "") != str(
        bundle.get("bundle_id") or ""
    ):
        errors.append("bundle_id does not match the frozen reviewed bundle")
    requirements = {
        str(key): max(0, int(count))
        for key, count in (
            required_counts or value.get("requirements") or DEFAULT_REQUIREMENTS
        ).items()
    }
    viewpoints = value.get("viewpoints") or {}
    if not isinstance(viewpoints, Mapping):
        return errors + ["viewpoints must be an object keyed by object_id"]
    identifiers: set[str] = set()
    for object_id, required in requirements.items():
        items = viewpoints.get(object_id) or []
        if not isinstance(items, list):
            errors.append(f"{object_id}: viewpoints must be a list")
            continue
        if len(items) != required:
            errors.append(
                f"{object_id}: requires exactly {required} reviewed poses, got {len(items)}"
            )
        for index, item in enumerate(items, start=1):
            if not isinstance(item, Mapping):
                errors.append(f"{object_id}[{index}]: pose must be an object")
                continue
            viewpoint_id = str(item.get("viewpoint_id") or "")
            if not viewpoint_id:
                errors.append(f"{object_id}[{index}]: viewpoint_id is missing")
            elif viewpoint_id in identifiers:
                errors.append(f"duplicate viewpoint_id: {viewpoint_id}")
            identifiers.add(viewpoint_id)
            pose_key = (
                "navigation_goal_xyt"
                if navigation_map_document
                else "reviewed_goal_xyt"
            )
            pose = item.get(pose_key)
            try:
                numbers = [float(number) for number in pose]
                if len(numbers) != 3 or not all(math.isfinite(number) for number in numbers):
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(
                    f"{object_id}[{index}]: {pose_key} must be 3 finite numbers"
                )
            if item.get("fixed_orientation") is not True:
                errors.append(f"{object_id}[{index}]: fixed_orientation must be true")
    return sorted(set(errors))


def load_document(
    path: str | Path,
    *,
    bundle: Mapping[str, Any] | None = None,
    required_counts: Mapping[str, int] | None = None,
    require_operator_reviewed: bool = True,
) -> tuple[Path, dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    value = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise ValueError(f"viewpoint review must be a YAML/JSON object: {resolved}")
    errors = validate_document(
        value,
        bundle=bundle,
        required_counts=required_counts,
        require_operator_reviewed=require_operator_reviewed,
    )
    if errors:
        raise ValueError("invalid reviewed inspection viewpoints: " + "; ".join(errors))
    return resolved, value


def atomic_write_document(path: str | Path, value: Mapping[str, Any]) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(value)
    payload["updated_at"] = _now()
    temporary = resolved.with_name(f".{resolved.name}.{os.getpid()}.tmp")
    temporary.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    os.replace(temporary, resolved)
    return resolved


__all__ = [
    "DEFAULT_REQUIREMENTS",
    "SAME_SESSION_ALIGNMENT_METHOD",
    "alignment_is_dispatch_approved",
    "NAVIGATION_MAP_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "atomic_write_document",
    "load_bundle",
    "load_document",
    "new_document",
    "new_navigation_map_document",
    "scene_objects_from_bundle",
    "validate_document",
]
