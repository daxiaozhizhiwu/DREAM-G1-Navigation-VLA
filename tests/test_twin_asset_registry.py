from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402


class TwinAssetRegistryTest(unittest.TestCase):
    def test_shipped_pending_asset_does_not_invent_measurements(self) -> None:
        registry = AssetRegistry.load(ROOT / "configs" / "twin" / "assets.example.json")
        asset = registry.get("coke_can_v1")
        self.assertEqual("pending_geometry", asset.readiness)
        self.assertIsNone(asset.canonical_size_m)
        self.assertIsNone(asset.visual_usd)
        with self.assertRaisesRegex(ValueError, "not production_ready"):
            asset.require_production_ready()

    def test_production_asset_fails_if_declared_files_are_missing(self) -> None:
        payload = json.loads(
            (ROOT / "configs" / "twin" / "assets.example.json").read_text(
                encoding="utf-8"
            )
        )
        asset = payload["assets"][0]
        asset.update(
            {
                "readiness": "production_ready",
                "canonical_size_m": [0.06, 0.06, 0.12],
                "visual_usd": "missing.usd",
                "registration_mesh": "missing.obj",
                "collision_mesh": "missing_collision.obj",
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "assets.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                AssetRegistry.load(path).get("coke_can_v1").require_production_ready()


if __name__ == "__main__":
    unittest.main()
