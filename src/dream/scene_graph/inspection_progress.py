"""Persistent coverage accounting for one-or-many-view fixture inspection."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = "dream/multiview-inspection-progress/v1"


def load_inspection_progress(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser()
    if not source.is_file():
        return {"schema_version": SCHEMA_VERSION, "fixtures": {}}
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported multi-view inspection progress schema")
    if not isinstance(payload.get("fixtures"), dict):
        raise ValueError("inspection progress fixtures must be an object")
    return payload


def completed_viewpoint_ids(
    progress: Mapping[str, Any], fixture_id: str
) -> set[str]:
    fixtures = progress.get("fixtures") if isinstance(progress, Mapping) else {}
    fixture = fixtures.get(fixture_id) if isinstance(fixtures, Mapping) else {}
    values = fixture.get("completed_viewpoint_ids") if isinstance(fixture, Mapping) else []
    return {str(value) for value in values or [] if str(value)}


def register_inspection_view(
    progress: Mapping[str, Any],
    *,
    fixture_id: str,
    multiview_contract: Mapping[str, Any] | None,
    capture_dir: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    result = json.loads(json.dumps(dict(progress)))
    result.setdefault("schema_version", SCHEMA_VERSION)
    fixtures = result.setdefault("fixtures", {})
    if not isinstance(fixtures, dict):
        raise ValueError("inspection progress fixtures must be an object")
    contract = dict(multiview_contract or {})
    viewpoint_id = str(contract.get("viewpoint_id") or "single_view")
    required_coverage = float(contract.get("required_combined_coverage") or 1.0)
    surface_sample_count = int(contract.get("surface_sample_count") or 1)
    visible_indices = {
        int(value)
        for value in contract.get("visible_surface_indices", [0])
        if 0 <= int(value) < max(1, surface_sample_count)
    }
    fixture = fixtures.setdefault(
        fixture_id,
        {
            "completed_viewpoint_ids": [],
            "covered_surface_indices": [],
            "captures": [],
        },
    )
    completed = {str(value) for value in fixture.get("completed_viewpoint_ids") or []}
    covered = {int(value) for value in fixture.get("covered_surface_indices") or []}
    completed.add(viewpoint_id)
    covered.update(visible_indices)
    captures = [
        item for item in fixture.get("captures") or [] if isinstance(item, dict)
    ]
    if not any(str(item.get("viewpoint_id")) == viewpoint_id for item in captures):
        captures.append(
            {
                "viewpoint_id": viewpoint_id,
                "capture_dir": str(capture_dir),
                "registered_at_ns": time.time_ns(),
            }
        )
    coverage = len(covered) / max(1, surface_sample_count)
    required_view_count = max(1, int(contract.get("required_view_count") or 1))
    # A planned view count is not evidence that the corresponding tabletop
    # area was captured.  Completion is therefore driven only by the union of
    # successfully captured view footprints.
    complete = bool(coverage + 1.0e-9 >= required_coverage)
    fixture.update(
        {
            "completed_viewpoint_ids": sorted(completed),
            "covered_surface_indices": sorted(covered),
            "surface_sample_count": surface_sample_count,
            "combined_surface_coverage": coverage,
            "required_combined_coverage": required_coverage,
            "required_view_count": required_view_count,
            "complete": complete,
            "captures": captures,
            "updated_at_ns": time.time_ns(),
        }
    )
    result["updated_at_ns"] = time.time_ns()
    return result, dict(fixture)


def atomic_write_inspection_progress(path: str | Path, payload: Mapping[str, Any]) -> None:
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)


__all__ = [
    "SCHEMA_VERSION",
    "atomic_write_inspection_progress",
    "completed_viewpoint_ids",
    "load_inspection_progress",
    "register_inspection_view",
]
