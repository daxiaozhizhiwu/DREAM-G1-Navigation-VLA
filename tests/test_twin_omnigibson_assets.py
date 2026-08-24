from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.object_pool import (  # noqa: E402
    ObjectPoolAction,
    ObjectPoolCommand,
    prim_path_for_object,
)
from dream.twin.omnigibson_assets import (  # noqa: E402
    OmniGibsonDatasetAsset,
    OmniGibsonDatasetAssetCatalog,
)
from dream.twin.omnigibson_pool import OmniGibsonObjectPoolAdapter  # noqa: E402


class FakeTorch:
    float32 = np.float32

    @staticmethod
    def tensor(value, dtype=None):
        return np.asarray(value, dtype=dtype)


class FakeObject:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.name = kwargs["name"]
        self.prim_path = f"/World/scene_0{kwargs['relative_prim_path']}"
        self.visible = bool(kwargs.get("visible", True))
        self.position = np.zeros(3, dtype=np.float32)
        self.quaternion = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    def set_position_orientation(self, *, position, orientation, frame):
        if frame != "world":
            raise AssertionError(frame)
        self.position = np.asarray(position, dtype=np.float32)
        self.quaternion = np.asarray(orientation, dtype=np.float32)

    def get_position_orientation(self, *, frame):
        if frame != "world":
            raise AssertionError(frame)
        return self.position, self.quaternion


class FakeScene:
    def __init__(self):
        self.objects = []

    def add_object(self, obj):
        self.objects.append(obj)


class FakeEnv:
    def __init__(self):
        self.scene = FakeScene()


class FakeSim:
    def render(self):
        pass

    def update_handles(self):
        pass


class FakeOg:
    sim = FakeSim()


def binding(object_id: str = "table_1") -> OmniGibsonDatasetAsset:
    object_T_asset = np.eye(4)
    object_T_asset[0, 3] = 0.1
    return OmniGibsonDatasetAsset(
        binding_id="gates_table",
        object_ids=(object_id,),
        asset_ids=(),
        semantic_classes=(),
        category="coffee_table",
        model="fhqimf",
        scale=(1.0, 1.0, 1.0),
        object_T_asset=object_T_asset,
        provenance={"source": "unit_fixture"},
    )


def command(seq: int, action: ObjectPoolAction, object_id: str = "table_1") -> ObjectPoolCommand:
    if action == ObjectPoolAction.ACTIVATE:
        payload = {
            "pose": {
                "frame_id": "sim",
                "position_m": [1.0, 2.0, 3.0],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            "primitive": {"kind": "box", "size_m": [1.0, 1.0, 1.0]},
            "asset_id": "proxy_table",
            "semantic_class": "table",
            "calibration_id": "fixture",
        }
    else:
        payload = {
            "frame_id": "sim",
            "position_m": [2.0, 2.0, 3.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            "tracking_state": "TRACKING",
            "calibration_id": "fixture",
        }
    return ObjectPoolCommand(
        command_id=f"cmd_{seq}",
        seq=seq,
        stamp_ns=seq,
        action=action,
        object_id=object_id,
        prim_path=prim_path_for_object(object_id),
        payload=payload,
    )


class OmniGibsonDatasetAssetTest(unittest.TestCase):
    def test_frozen_gates_catalog_loads_all_coarse_bindings(self) -> None:
        catalog = OmniGibsonDatasetAssetCatalog.load(
            ROOT / "configs" / "twin" / "gates_bedroom_dataset_assets.json"
        )
        self.assertEqual("gates_bedroom", catalog.scene_model)
        self.assertEqual(8, catalog.summary()["binding_count"])
        table = catalog.resolve(
            object_id="table_1", asset_id="proxy_table", semantic_class="table"
        )
        self.assertIsNotNone(table)
        self.assertEqual(("coffee_table", "fhqimf"), (table.category, table.model))

    def test_dataset_adapter_applies_object_to_asset_offset_and_reads_back_object_pose(self) -> None:
        catalog = OmniGibsonDatasetAssetCatalog(
            scene_model="gates_bedroom",
            bindings=(binding(),),
            source_path=Path("/tmp/unit_catalog.json"),
        )
        env = FakeEnv()
        adapter = OmniGibsonObjectPoolAdapter(
            env,
            FakeOg(),
            FakeTorch(),
            asset_catalog=catalog,
            asset_mode="dataset_required",
            dataset_collision_enabled=True,
            dataset_object_cls=FakeObject,
            render_after_command=False,
        )
        first = adapter.apply(command(0, ObjectPoolAction.ACTIVATE))
        self.assertEqual("dataset_object", first["representation"])
        self.assertEqual("fhqimf", first["dataset_asset"]["model"])
        np.testing.assert_allclose(first["position_m"], [1.0, 2.0, 3.0], atol=1.0e-6)
        np.testing.assert_allclose(
            first["asset_root_position_m"], [1.1, 2.0, 3.0], atol=1.0e-6
        )
        created = env.scene.objects[0]
        self.assertTrue(created.kwargs["fixed_base"])
        self.assertFalse(created.kwargs["visual_only"])

        second = adapter.apply(command(1, ObjectPoolAction.UPDATE_POSE))
        np.testing.assert_allclose(second["position_m"], [2.0, 2.0, 3.0], atol=1.0e-6)
        self.assertEqual({"dataset_object": 1}, adapter.summary()["representations"])

    def test_dataset_required_fails_closed_when_object_has_no_binding(self) -> None:
        catalog = OmniGibsonDatasetAssetCatalog(
            scene_model="gates_bedroom",
            bindings=(binding(),),
            source_path=Path("/tmp/unit_catalog.json"),
        )
        adapter = OmniGibsonObjectPoolAdapter(
            FakeEnv(),
            FakeOg(),
            FakeTorch(),
            asset_catalog=catalog,
            asset_mode="dataset_required",
            dataset_object_cls=FakeObject,
            render_after_command=False,
        )
        with self.assertRaisesRegex(KeyError, "no OmniGibson DatasetObject binding"):
            adapter.apply(command(0, ObjectPoolAction.ACTIVATE, object_id="unknown_1"))


if __name__ == "__main__":
    unittest.main()
