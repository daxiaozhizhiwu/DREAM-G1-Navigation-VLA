"""OmniGibson main-thread executor for validated object-pool commands."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from .frame_conventions import pose_components, pose_matrix
from .object_pool import ObjectPoolAction, ObjectPoolCommand
from .omnigibson_assets import (
    OmniGibsonDatasetAsset,
    OmniGibsonDatasetAssetCatalog,
)


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _object_name(object_id: str) -> str:
    digest = hashlib.sha1(object_id.encode("utf-8")).hexdigest()[:10]
    return f"dream_twin_{digest}"


def _color(object_id: str) -> tuple[float, float, float, float]:
    digest = hashlib.sha1(object_id.encode("utf-8")).digest()
    return tuple(0.25 + component / 255.0 * 0.7 for component in digest[:3]) + (1.0,)


class OmniGibsonObjectPoolAdapter:
    """Apply mirror commands while perception remains authoritative."""

    def __init__(
        self,
        env: Any,
        og: Any,
        torch_module: Any,
        *,
        collision_enabled: bool = False,
        dataset_collision_enabled: bool = False,
        asset_catalog: OmniGibsonDatasetAssetCatalog | None = None,
        asset_mode: str = "proxy",
        require_calibration: bool = True,
        render_after_command: bool = True,
        dataset_object_cls: Any | None = None,
        primitive_object_cls: Any | None = None,
    ) -> None:
        self.env = env
        self.og = og
        self.th = torch_module
        self.collision_enabled = bool(collision_enabled)
        self.dataset_collision_enabled = bool(dataset_collision_enabled)
        self.asset_catalog = asset_catalog
        if asset_mode not in {"proxy", "dataset_preferred", "dataset_required"}:
            raise ValueError(f"unsupported OmniGibson twin asset mode: {asset_mode}")
        if asset_mode == "dataset_required" and asset_catalog is None:
            raise ValueError("dataset_required mode needs an asset catalog")
        self.asset_mode = asset_mode
        self.require_calibration = bool(require_calibration)
        self.render_after_command = bool(render_after_command)
        self._dataset_object_cls = dataset_object_cls
        self._primitive_object_cls = primitive_object_cls
        self._records: dict[str, dict[str, Any]] = {}
        self._latest_command_seq: int | None = None

    def _require_frame(self, command: ObjectPoolCommand) -> None:
        if not self.require_calibration:
            return
        if command.payload.get("calibration_id") is None:
            raise ValueError("simulator command lacks calibration_id")
        if command.action == ObjectPoolAction.ACTIVATE:
            pose = command.payload.get("pose")
            if not isinstance(pose, Mapping) or pose.get("frame_id") != "sim":
                raise ValueError("ACTIVATE pose must be expressed in sim frame")
        elif command.action in {ObjectPoolAction.UPDATE_POSE, ObjectPoolAction.DETACH}:
            if command.payload.get("frame_id") != "sim":
                raise ValueError(f"{command.action.value} pose must be in sim frame")

    def apply(self, command: ObjectPoolCommand) -> Mapping[str, Any]:
        if self._latest_command_seq is not None and command.seq <= self._latest_command_seq:
            raise ValueError("simulator object-pool command seq must be strictly increasing")
        self._require_frame(command)
        record = self._records.get(command.object_id)
        if command.action == ObjectPoolAction.ACTIVATE:
            if record is not None and record["status"] in {"active", "attached"}:
                raise ValueError(f"object {command.object_id} is already active")
            record = self._activate(command)
        elif record is None:
            raise ValueError(f"cannot update unknown object {command.object_id}")
        elif command.action == ObjectPoolAction.UPDATE_POSE:
            self._set_pose(record, command.payload)
            primitive = command.payload.get("primitive")
            if (
                record["representation"] == "primitive_proxy"
                and isinstance(primitive, Mapping)
                and primitive.get("size_m") is not None
            ):
                record["object"].scale = self.th.tensor(
                    primitive["size_m"], dtype=self.th.float32
                )
            tracking_state = str(command.payload.get("tracking_state", "TRACKING"))
            if tracking_state in {"ATTACHED", "CARRIED"}:
                record["status"] = "attached"
            elif tracking_state == "RELEASE_PENDING":
                record["status"] = "release_pending"
            else:
                record["status"] = "active"
            record["metadata"].update(command.payload)
        elif command.action == ObjectPoolAction.UPDATE_METADATA:
            record["metadata"].update(command.payload)
        elif command.action == ObjectPoolAction.MARK_LOST:
            record["status"] = "lost"
            record["metadata"].update(command.payload)
            # A missed graph observation is not proof of removal. Keep the last
            # pose and visibility rather than moving the object to storage.
            record["object"].visible = True
        elif command.action == ObjectPoolAction.ATTACH:
            record["status"] = "attached"
            record["metadata"].update(command.payload)
        elif command.action == ObjectPoolAction.DETACH:
            self._set_pose(record, command.payload)
            record["status"] = "release_pending"
            record["metadata"].update(command.payload)
        else:
            raise ValueError(f"unsupported object-pool action: {command.action.value}")
        self._latest_command_seq = command.seq
        if self.render_after_command:
            self.og.sim.render()
            self.og.sim.update_handles()
        return self._readback(command.object_id)

    def _activate(self, command: ObjectPoolCommand) -> dict[str, Any]:
        binding = self._resolve_dataset_binding(command)
        if binding is not None:
            return self._activate_dataset(command, binding)
        if self.asset_mode == "dataset_required":
            raise KeyError(
                "no OmniGibson DatasetObject binding for "
                f"object_id={command.object_id!r}, "
                f"asset_id={command.payload.get('asset_id')!r}, "
                f"semantic_class={command.payload.get('semantic_class')!r}"
            )
        return self._activate_proxy(command)

    def _resolve_dataset_binding(
        self, command: ObjectPoolCommand
    ) -> OmniGibsonDatasetAsset | None:
        if self.asset_mode == "proxy" or self.asset_catalog is None:
            return None
        return self.asset_catalog.resolve(
            object_id=command.object_id,
            asset_id=(
                None
                if command.payload.get("asset_id") is None
                else str(command.payload.get("asset_id"))
            ),
            semantic_class=(
                None
                if command.payload.get("semantic_class") is None
                else str(command.payload.get("semantic_class"))
            ),
        )

    def _activate_dataset(
        self,
        command: ObjectPoolCommand,
        binding: OmniGibsonDatasetAsset,
    ) -> dict[str, Any]:
        dataset_cls = self._dataset_object_cls
        if dataset_cls is None:
            from omnigibson.objects import DatasetObject

            dataset_cls = DatasetObject
        name = _object_name(command.object_id)
        collision = self.dataset_collision_enabled
        kwargs: dict[str, Any] = {
            "name": name,
            "relative_prim_path": f"/TwinObjects/{name}",
            "category": binding.category,
            "model": binding.model,
            "visible": True,
            "fixed_base": collision,
            "visual_only": not collision,
            "kinematic_only": True if collision else None,
            "include_default_states": False,
        }
        if binding.scale is not None:
            kwargs["scale"] = list(binding.scale)
        obj = dataset_cls(**kwargs)
        self.env.scene.add_object(obj)
        record = {
            "object": obj,
            "status": "active",
            "metadata": dict(command.payload),
            "protocol_prim_path": command.prim_path,
            "representation": "dataset_object",
            "dataset_binding": binding,
            "object_T_asset": binding.object_T_asset,
        }
        self._records[command.object_id] = record
        self._set_pose(record, command.payload["pose"])
        return record

    def _activate_proxy(self, command: ObjectPoolCommand) -> dict[str, Any]:
        primitive = command.payload.get("primitive")
        if not isinstance(primitive, Mapping) or primitive.get("kind") != "box":
            raise ValueError("OmniGibson proxy MVP currently supports box primitives")
        size = np.asarray(primitive.get("size_m"), dtype=np.float64)
        if size.shape != (3,) or not np.all(np.isfinite(size)) or np.any(size <= 0.0):
            raise ValueError("proxy box size must contain three positive finite metres")
        primitive_cls = self._primitive_object_cls
        if primitive_cls is None:
            from omnigibson.objects import PrimitiveObject

            primitive_cls = PrimitiveObject
        name = _object_name(command.object_id)
        obj = primitive_cls(
            name=name,
            primitive_type="Cube",
            relative_prim_path=f"/TwinObjects/{name}",
            category=str(command.payload.get("semantic_class") or "object"),
            size=1.0,
            scale=size.astype(float).tolist(),
            visible=True,
            fixed_base=self.collision_enabled,
            visual_only=not self.collision_enabled,
            kinematic_only=True if self.collision_enabled else None,
            include_default_states=False,
            rgba=_color(command.object_id),
        )
        self.env.scene.add_object(obj)
        record = {
            "object": obj,
            "status": "active",
            "metadata": dict(command.payload),
            "protocol_prim_path": command.prim_path,
            "representation": "primitive_proxy",
            "dataset_binding": None,
            "object_T_asset": np.eye(4, dtype=np.float64),
        }
        self._records[command.object_id] = record
        self._set_pose(record, command.payload["pose"])
        return record

    def _set_pose(self, record: dict[str, Any], payload: Mapping[str, Any]) -> None:
        position = np.asarray(payload["position_m"], dtype=np.float64)
        quaternion = np.asarray(payload["quaternion_xyzw"], dtype=np.float64)
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError("pose needs position_m[3] and quaternion_xyzw[4]")
        sim_T_object = pose_matrix(position, quaternion)
        sim_T_asset = sim_T_object @ record["object_T_asset"]
        asset_position, asset_quaternion = pose_components(sim_T_asset)
        record["object"].set_position_orientation(
            position=self.th.tensor(asset_position, dtype=self.th.float32),
            orientation=self.th.tensor(asset_quaternion, dtype=self.th.float32),
            frame="world",
        )

    def _readback(self, object_id: str) -> dict[str, Any]:
        record = self._records[object_id]
        asset_position, asset_quaternion = record["object"].get_position_orientation(
            frame="world"
        )
        sim_T_asset = pose_matrix(
            _as_numpy(asset_position), _as_numpy(asset_quaternion)
        )
        sim_T_object = sim_T_asset @ np.linalg.inv(record["object_T_asset"])
        object_position, object_quaternion = pose_components(sim_T_object)
        result = {
            "object_id": object_id,
            "status": record["status"],
            "protocol_prim_path": record["protocol_prim_path"],
            "actual_prim_path": str(record["object"].prim_path),
            "position_m": list(object_position),
            "quaternion_xyzw": list(object_quaternion),
            "asset_root_position_m": _as_numpy(asset_position).astype(float).tolist(),
            "asset_root_quaternion_xyzw": _as_numpy(asset_quaternion).astype(float).tolist(),
            "visible": bool(record["object"].visible),
            "collision_enabled": (
                self.dataset_collision_enabled
                if record["representation"] == "dataset_object"
                else self.collision_enabled
            ),
            "perception_authoritative": True,
            "representation": record["representation"],
        }
        binding = record["dataset_binding"]
        if binding is not None:
            result["dataset_asset"] = binding.to_readback()
        return result

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        representations: dict[str, int] = {}
        for record in self._records.values():
            status = str(record["status"])
            counts[status] = counts.get(status, 0) + 1
            representation = str(record["representation"])
            representations[representation] = representations.get(representation, 0) + 1
        return {
            "total_objects": len(self._records),
            "status_counts": dict(sorted(counts.items())),
            "latest_command_seq": self._latest_command_seq,
            "collision_enabled": self.collision_enabled,
            "dataset_collision_enabled": self.dataset_collision_enabled,
            "require_calibration": self.require_calibration,
            "asset_mode": self.asset_mode,
            "representations": dict(sorted(representations.items())),
            "asset_catalog": (
                None if self.asset_catalog is None else self.asset_catalog.summary()
            ),
        }


__all__ = ["OmniGibsonObjectPoolAdapter"]
