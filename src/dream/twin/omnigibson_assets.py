"""Validated bindings from twin object identities to OmniGibson DatasetObjects.

These bindings are visualization / simulation assets.  They are deliberately
separate from :mod:`dream.twin.asset_registry`, whose production-readiness gate
describes metrically registered perception assets (visual USD, registration
mesh, and collision mesh).  A B1K DatasetObject binding must never make an
unregistered real-world object appear production-ready for FoundationPose.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .frame_conventions import validate_rigid_transform


OMNIGIBSON_DATASET_ASSET_SCHEMA_VERSION = "dream/omnigibson-dataset-assets/v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_MODEL = re.compile(r"^[a-z0-9_]{1,64}$")


def _safe_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{name} must be a safe non-empty identifier")
    return value


def _id_tuple(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    result = tuple(_safe_id(item, name) for item in value)
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate identifiers")
    return result


def _optional_scale(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("scale must be null or three positive finite values")
    scale = tuple(float(component) for component in value)
    if len(scale) != 3 or not all(math.isfinite(component) and component > 0.0 for component in scale):
        raise ValueError("scale must be null or three positive finite values")
    return scale  # type: ignore[return-value]


@dataclass(frozen=True)
class OmniGibsonDatasetAsset:
    binding_id: str
    object_ids: tuple[str, ...]
    asset_ids: tuple[str, ...]
    semantic_classes: tuple[str, ...]
    category: str
    model: str
    scale: tuple[float, float, float] | None
    object_T_asset: np.ndarray
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "binding_id", _safe_id(self.binding_id, "binding_id"))
        object.__setattr__(self, "object_ids", _id_tuple(list(self.object_ids), "object_ids"))
        object.__setattr__(self, "asset_ids", _id_tuple(list(self.asset_ids), "asset_ids"))
        object.__setattr__(
            self,
            "semantic_classes",
            _id_tuple(list(self.semantic_classes), "semantic_classes"),
        )
        if not self.object_ids and not self.asset_ids and not self.semantic_classes:
            raise ValueError(f"binding {self.binding_id} has no match keys")
        object.__setattr__(self, "category", _safe_id(self.category, "category"))
        if not isinstance(self.model, str) or not _MODEL.fullmatch(self.model):
            raise ValueError("model must be a lowercase OmniGibson model identifier")
        object.__setattr__(self, "scale", _optional_scale(self.scale))
        object.__setattr__(
            self,
            "object_T_asset",
            validate_rigid_transform(self.object_T_asset, "object_T_asset"),
        )
        if not isinstance(self.provenance, Mapping):
            raise ValueError("provenance must be an object")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OmniGibsonDatasetAsset":
        match = value.get("match")
        if not isinstance(match, Mapping):
            raise ValueError("every dataset binding requires a match object")
        return cls(
            binding_id=str(value["binding_id"]),
            object_ids=_id_tuple(match.get("object_ids"), "object_ids"),
            asset_ids=_id_tuple(match.get("asset_ids"), "asset_ids"),
            semantic_classes=_id_tuple(
                match.get("semantic_classes"), "semantic_classes"
            ),
            category=str(value["category"]),
            model=str(value["model"]),
            scale=_optional_scale(value.get("scale")),
            object_T_asset=np.asarray(
                value.get("object_T_asset", np.eye(4)), dtype=np.float64
            ),
            provenance=dict(value.get("provenance") or {}),
        )

    def to_readback(self) -> dict[str, Any]:
        return {
            "binding_id": self.binding_id,
            "category": self.category,
            "model": self.model,
            "scale": None if self.scale is None else list(self.scale),
            "provenance": dict(self.provenance),
        }


class OmniGibsonDatasetAssetCatalog:
    """Resolve exact object bindings before asset and semantic fallbacks."""

    def __init__(
        self,
        *,
        scene_model: str,
        bindings: Sequence[OmniGibsonDatasetAsset],
        source_path: Path,
    ) -> None:
        self.scene_model = _safe_id(scene_model, "scene_model")
        self.source_path = Path(source_path)
        self.bindings = tuple(bindings)
        if not self.bindings:
            raise ValueError("dataset asset catalog requires at least one binding")
        binding_ids = [item.binding_id for item in self.bindings]
        if len(binding_ids) != len(set(binding_ids)):
            raise ValueError("dataset asset catalog contains duplicate binding_id values")
        self._by_object = self._build_index("object_ids")
        self._by_asset = self._build_index("asset_ids")
        self._by_semantic = self._build_index("semantic_classes")

    def _build_index(self, field: str) -> dict[str, OmniGibsonDatasetAsset]:
        result: dict[str, OmniGibsonDatasetAsset] = {}
        for binding in self.bindings:
            for key in getattr(binding, field):
                if key in result:
                    raise ValueError(
                        f"ambiguous {field} key {key}: "
                        f"{result[key].binding_id} and {binding.binding_id}"
                    )
                result[key] = binding
        return result

    def resolve(
        self,
        *,
        object_id: str,
        asset_id: str | None,
        semantic_class: str | None,
    ) -> OmniGibsonDatasetAsset | None:
        exact = self._by_object.get(str(object_id))
        if exact is not None:
            return exact
        if asset_id is not None:
            asset = self._by_asset.get(str(asset_id))
            if asset is not None:
                return asset
        if semantic_class is not None:
            return self._by_semantic.get(str(semantic_class))
        return None

    @classmethod
    def load(cls, path: str | Path) -> "OmniGibsonDatasetAssetCatalog":
        source = Path(path).expanduser().resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("dataset asset catalog root must be an object")
        if payload.get("schema_version") != OMNIGIBSON_DATASET_ASSET_SCHEMA_VERSION:
            raise ValueError("unsupported OmniGibson dataset asset schema_version")
        raw_bindings = payload.get("bindings")
        if not isinstance(raw_bindings, list):
            raise ValueError("dataset asset catalog bindings must be a list")
        return cls(
            scene_model=str(payload["scene_model"]),
            bindings=tuple(OmniGibsonDatasetAsset.from_dict(item) for item in raw_bindings),
            source_path=source,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "schema_version": OMNIGIBSON_DATASET_ASSET_SCHEMA_VERSION,
            "scene_model": self.scene_model,
            "source_path": str(self.source_path),
            "binding_count": len(self.bindings),
            "object_id_keys": len(self._by_object),
            "asset_id_keys": len(self._by_asset),
            "semantic_class_keys": len(self._by_semantic),
        }


__all__ = [
    "OMNIGIBSON_DATASET_ASSET_SCHEMA_VERSION",
    "OmniGibsonDatasetAsset",
    "OmniGibsonDatasetAssetCatalog",
]
