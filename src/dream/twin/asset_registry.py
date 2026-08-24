"""Asset metadata with an explicit fail-closed production readiness gate."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .frame_conventions import validate_rigid_transform


ASSET_REGISTRY_SCHEMA_VERSION = "dream/object-twin-assets/v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_READINESS = {"pending_geometry", "proxy_only", "production_ready"}


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string identifier")
    result = value
    if not _SAFE_ID.fullmatch(result):
        raise ValueError(f"{name} is not a safe identifier")
    return result


@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    semantic_class: str
    readiness: str
    visual_usd: Path | None
    registration_mesh: Path | None
    collision_mesh: Path | None
    canonical_size_m: tuple[float, float, float] | None
    object_origin: str
    front_axis: str
    up_axis: str
    object_T_asset: np.ndarray
    symmetry: Mapping[str, Any]
    mass_kg: float | None
    provenance: Mapping[str, Any]
    proxy_geometry: Mapping[str, Any] | None = None

    @property
    def missing_files(self) -> tuple[Path, ...]:
        return tuple(
            path
            for path in (self.visual_usd, self.registration_mesh, self.collision_mesh)
            if path is not None and not path.is_file()
        )

    def require_production_ready(self) -> None:
        if self.readiness != "production_ready":
            raise ValueError(
                f"asset {self.asset_id} is {self.readiness}, not production_ready"
            )
        if self.canonical_size_m is None:
            raise ValueError(f"asset {self.asset_id} has no measured canonical_size_m")
        if self.visual_usd is None or self.registration_mesh is None or self.collision_mesh is None:
            raise ValueError(f"asset {self.asset_id} is missing one or more geometry layers")
        if self.missing_files:
            raise FileNotFoundError(
                f"asset {self.asset_id} references missing files: {self.missing_files}"
            )


class AssetRegistry:
    def __init__(self, records: list[AssetRecord], source_path: Path) -> None:
        self.source_path = source_path
        self._records: dict[str, AssetRecord] = {}
        for record in records:
            if record.asset_id in self._records:
                raise ValueError(f"duplicate asset_id: {record.asset_id}")
            self._records[record.asset_id] = record

    def get(self, asset_id: str) -> AssetRecord:
        try:
            return self._records[asset_id]
        except KeyError as exc:
            raise KeyError(f"unknown asset_id: {asset_id}") from exc

    @property
    def records(self) -> tuple[AssetRecord, ...]:
        return tuple(self._records.values())

    @classmethod
    def load(cls, path: str | Path) -> "AssetRegistry":
        source = Path(path).expanduser().resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("asset registry must contain a JSON object")
        if payload.get("schema_version") != ASSET_REGISTRY_SCHEMA_VERSION:
            raise ValueError("unsupported asset registry schema_version")
        raw_assets = payload.get("assets")
        if not isinstance(raw_assets, list):
            raise ValueError("asset registry assets must be a list")
        records = [_parse_record(item, source.parent) for item in raw_assets]
        return cls(records, source)


def _optional_path(value: Any, root: Path, name: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be null or a non-empty path")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve()


def _parse_record(value: Any, root: Path) -> AssetRecord:
    if not isinstance(value, Mapping):
        raise ValueError("every asset entry must be a JSON object")
    readiness = str(value.get("readiness") or "")
    if readiness not in _READINESS:
        raise ValueError(f"unsupported asset readiness: {readiness}")
    size_value = value.get("canonical_size_m")
    canonical_size: tuple[float, float, float] | None = None
    if size_value is not None:
        size = tuple(float(component) for component in size_value)
        if len(size) != 3 or not all(math.isfinite(component) and component > 0.0 for component in size):
            raise ValueError("canonical_size_m must contain three positive finite metres")
        canonical_size = size  # type: ignore[assignment]
    transform = validate_rigid_transform(
        np.asarray(value.get("object_T_asset"), dtype=np.float64),
        "object_T_asset",
    )
    symmetry = value.get("symmetry")
    provenance = value.get("provenance")
    if not isinstance(symmetry, Mapping) or not isinstance(provenance, Mapping):
        raise ValueError("symmetry and provenance must be JSON objects")
    mass_value = value.get("mass_kg")
    mass = None if mass_value is None else float(mass_value)
    if mass is not None and (not math.isfinite(mass) or mass <= 0.0):
        raise ValueError("mass_kg must be null or a positive finite value")
    proxy = value.get("proxy_geometry")
    if proxy is not None and not isinstance(proxy, Mapping):
        raise ValueError("proxy_geometry must be null or a JSON object")
    object_origin = str(value.get("object_origin") or "")
    front_axis = str(value.get("front_axis") or "")
    up_axis = str(value.get("up_axis") or "")
    valid_axes = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}
    if object_origin != "bottom_center":
        raise ValueError("object_origin must be bottom_center for twin v1 assets")
    if front_axis not in valid_axes or up_axis not in valid_axes:
        raise ValueError("front_axis and up_axis must be signed cardinal axes")
    if front_axis[-1] == up_axis[-1]:
        raise ValueError("front_axis and up_axis must be orthogonal")
    return AssetRecord(
        asset_id=_identifier(value.get("asset_id"), "asset_id"),
        semantic_class=_identifier(value.get("semantic_class"), "semantic_class"),
        readiness=readiness,
        visual_usd=_optional_path(value.get("visual_usd"), root, "visual_usd"),
        registration_mesh=_optional_path(
            value.get("registration_mesh"), root, "registration_mesh"
        ),
        collision_mesh=_optional_path(value.get("collision_mesh"), root, "collision_mesh"),
        canonical_size_m=canonical_size,
        object_origin=object_origin,
        front_axis=front_axis,
        up_axis=up_axis,
        object_T_asset=transform,
        symmetry=dict(symmetry),
        mass_kg=mass,
        provenance=dict(provenance),
        proxy_geometry=None if proxy is None else dict(proxy),
    )


__all__ = ["ASSET_REGISTRY_SCHEMA_VERSION", "AssetRecord", "AssetRegistry"]
