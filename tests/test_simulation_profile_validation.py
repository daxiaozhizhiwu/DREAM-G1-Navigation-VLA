from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dream.simulation import load_experiment_config  # noqa: E402
SPEC = importlib.util.spec_from_file_location(
    "validate_simulation_scene_profiles",
    ROOT / "tools" / "validate_simulation_scene_profiles.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class SimulationProfileValidationTest(unittest.TestCase):
    def test_restaurant_mainline_lidar_clearance_covers_forward_camera(self) -> None:
        config = load_experiment_config(
            ROOT / "configs/simulation/restaurant_brunch_full_pipeline.yaml"
        )
        sensor = config["sensor"]
        inflation = float(sensor["lidar"]["planning_obstacle_inflation_m"])
        camera_offset = float(sensor["camera_forward_offset_m"])

        self.assertEqual(640, sensor["width"])
        self.assertEqual(360, sensor["height"])
        self.assertGreaterEqual(inflation, camera_offset + 0.15)

    def _profile(
        self,
        root: Path,
        class_override: str,
        projected_area_override: str = "nightstand=0.06",
    ) -> tuple[Path, Path]:
        scene_root = root / "scenes"
        scene_file = scene_root / "test_scene/json/test_scene_best.json"
        scene_file.parent.mkdir(parents=True)
        scene_file.write_text(
            json.dumps({"objects_info": {"init_info": {}}}),
            encoding="utf-8",
        )
        class_file = root / "classes.txt"
        class_file.write_text("bed\nnightstand\nshelf\n", encoding="utf-8")
        profile = root / "profile.yaml"
        profile.write_text(
            "\n".join(
                [
                    "simulation:",
                    "  scene: test_scene",
                    "taxonomy:",
                    f"  class_file: {class_file}",
                    "  fixture_classes: [bed, nightstand, shelf]",
                    "mapping:",
                    "  queries: [bed, nightstand, shelf]",
                    "inspection:",
                    "  target_fixture_classes: [bed, nightstand, shelf]",
                    "  min_projected_support_area_ratio: 0.08",
                    (
                        "  class_min_projected_support_area_ratio: "
                        + projected_area_override
                    ),
                    "  min_depth_consistent_surface_ratio: 0.35",
                    "  class_min_depth_consistent_surface_ratio: " + class_override,
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return profile, scene_root

    def test_valid_fixture_depth_overrides_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            profile, scene_root = self._profile(
                Path(temporary),
                "shelf=0.20,nightstand=0.80",
            )
            result = MODULE.validate_profile(profile, scene_root)

        self.assertTrue(result["ok"])
        self.assertEqual(
            {
                "global_default": 0.35,
                "class_overrides": {"nightstand": 0.8, "shelf": 0.2},
            },
            result["inspection_depth_consistency_thresholds"],
        )
        self.assertEqual(
            {
                "global_default": 0.08,
                "class_overrides": {"nightstand": 0.06},
            },
            result["inspection_projected_area_thresholds"],
        )

    def test_override_for_non_target_fixture_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            profile, scene_root = self._profile(Path(temporary), "desk=0.20")
            result = MODULE.validate_profile(profile, scene_root)

        self.assertFalse(result["ok"])
        self.assertTrue(
            any("active target_fixture_classes" in error for error in result["errors"])
        )

    def test_projected_area_override_for_non_target_fixture_is_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            profile, scene_root = self._profile(
                Path(temporary),
                "shelf=0.20",
                projected_area_override="desk=0.06",
            )
            result = MODULE.validate_profile(profile, scene_root)

        self.assertFalse(result["ok"])
        self.assertTrue(
            any(
                "class_min_projected_support_area_ratio" in error
                and "active target_fixture_classes" in error
                for error in result["errors"]
            )
        )


if __name__ == "__main__":
    unittest.main()
