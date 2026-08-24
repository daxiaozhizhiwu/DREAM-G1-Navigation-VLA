from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "calibrate_g1_rgbd_ground_extrinsic",
    ROOT / "tools" / "calibrate_g1_rgbd_ground_extrinsic.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def optical_level_rotation() -> np.ndarray:
    return np.asarray(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )


def synthetic_floor_depth(
    *,
    width: int,
    height: int,
    intrinsics: np.ndarray,
    normal_camera: np.ndarray,
    camera_height_m: float,
) -> np.ndarray:
    rows, columns = np.mgrid[0:height, 0:width]
    ray_x = (columns - intrinsics[0, 2]) / intrinsics[0, 0]
    ray_y = (rows - intrinsics[1, 2]) / intrinsics[1, 1]
    denominator = (
        normal_camera[0] * ray_x
        + normal_camera[1] * ray_y
        + normal_camera[2]
    )
    depth = np.zeros((height, width), dtype=np.float64)
    visible = denominator < -1.0e-6
    depth[visible] = -float(camera_height_m) / denominator[visible]
    depth[(depth < 0.25) | (depth > 5.0)] = 0.0
    return np.rint(depth * 1000.0).astype(np.uint16)


class G1GroundExtrinsicCalibrationTest(unittest.TestCase):
    def test_mapping_frame_ids_are_namespaced_across_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "same_name" / "run"
            second = root / "other" / "run"
            for output in (first, second):
                (output / "depth").mkdir(parents=True)
                (output / "intrinsics").mkdir()
                cv2.imwrite(
                    str(output / "depth" / "000001.png"),
                    np.ones((2, 2), dtype=np.uint16),
                )
                np.save(output / "intrinsics" / "000001.npy", np.eye(3))

            first_frames = MODULE.collect_mapping_frames(first)
            second_frames = MODULE.collect_mapping_frames(second)

            self.assertEqual(1, len(first_frames))
            self.assertEqual(1, len(second_frames))
            self.assertNotEqual(
                first_frames[0].run_namespace,
                second_frames[0].run_namespace,
            )
            self.assertNotEqual(
                first_frames[0].frame_id,
                second_frames[0].frame_id,
            )
            self.assertTrue(first_frames[0].frame_id.endswith(":000001"))
            self.assertEqual(first.resolve(), first_frames[0].source_output_dir)

    def test_pose_diversity_is_never_faked_across_map_origins(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def make_frame(
                namespace: str,
                index: int,
                x_value: float,
            ) -> object:
                pose = np.eye(4, dtype=np.float64)
                pose[0, 3] = x_value
                pose_path = root / f"{namespace}_{index}.npy"
                np.save(pose_path, pose)
                return MODULE.FrameInput(
                    frame_id=f"{namespace}:{index}",
                    source_kind="unit_test",
                    depth_path=Path("depth.png"),
                    intrinsics_path=Path("intrinsics.npy"),
                    run_namespace=namespace,
                    source_output_dir=root / namespace,
                    base_pose_path=pose_path,
                )

            # The two map origins are 100 m apart, while neither run moves
            # enough locally. A naive pooled check would incorrectly pass.
            frames = [
                *[
                    make_frame("run_a", index, 0.02 * index)
                    for index in range(3)
                ],
                *[
                    make_frame("run_b", index, 100.0 + 0.02 * index)
                    for index in range(3)
                ],
            ]
            result = MODULE.assess_pose_diversity_by_run(
                frames,
                minimum_translation_span_m=0.20,
                minimum_yaw_span_deg=15.0,
                cluster_translation_m=0.01,
                cluster_yaw_deg=8.0,
                minimum_clusters=3,
            )

            self.assertFalse(result["passed"])
            self.assertEqual([], result["qualifying_runs"])
            self.assertFalse(result["per_run"]["run_a"]["passed"])
            self.assertFalse(result["per_run"]["run_b"]["passed"])

            # One run independently spanning the threshold is admissible.
            independent_frames = [
                make_frame("run_c", 0, 0.0),
                make_frame("run_c", 1, 0.11),
                make_frame("run_c", 2, 0.24),
                *frames[:3],
            ]
            independent = MODULE.assess_pose_diversity_by_run(
                independent_frames,
                minimum_translation_span_m=0.20,
                minimum_yaw_span_deg=15.0,
                cluster_translation_m=0.05,
                cluster_yaw_deg=8.0,
                minimum_clusters=3,
            )
            self.assertTrue(independent["passed"])
            self.assertEqual(["run_c"], independent["qualifying_runs"])

    def test_train_validation_split_is_stratified_by_run(self) -> None:
        frames: list[object] = []
        for namespace in ("run_a", "run_b"):
            for index in range(6):
                frames.append(
                    MODULE.FrameInput(
                        frame_id=f"{namespace}:{index}",
                        source_kind="unit_test",
                        depth_path=Path("depth.png"),
                        intrinsics_path=Path("intrinsics.npy"),
                        run_namespace=namespace,
                    )
                )

        training, validation = MODULE.stratified_train_validation_split(
            frames,
            validation_every=3,
        )
        training_by_run = MODULE.group_frames_by_run(training)
        validation_by_run = MODULE.group_frames_by_run(validation)

        self.assertEqual({"run_a", "run_b"}, set(validation_by_run))
        self.assertEqual(4, len(training_by_run["run_a"]))
        self.assertEqual(4, len(training_by_run["run_b"]))
        self.assertEqual(2, len(validation_by_run["run_a"]))
        self.assertEqual(2, len(validation_by_run["run_b"]))
        self.assertTrue(
            set(frame.frame_id for frame in training).isdisjoint(
                frame.frame_id for frame in validation
            )
        )

    def test_multirun_aggregate_weights_runs_not_frame_counts(self) -> None:
        normal_a = MODULE.normalize(np.asarray([0.0, -0.5, -0.866]))
        normal_b = MODULE.normalize(np.asarray([0.0, -0.7, -0.714]))
        estimates = []
        for namespace, count, normal, height in (
            ("long_run", 10, normal_a, 1.0),
            ("short_run", 3, normal_b, 1.4),
        ):
            for index in range(count):
                frame = MODULE.FrameInput(
                    frame_id=f"{namespace}:{index}",
                    source_kind="unit_test",
                    depth_path=Path("depth.png"),
                    intrinsics_path=Path("intrinsics.npy"),
                    run_namespace=namespace,
                )
                estimates.append(
                    MODULE.PlaneEstimate(
                        frame=frame,
                        normal_camera=normal,
                        height_m=height,
                        inlier_ratio=1.0,
                        inlier_count=10,
                        candidate_point_count=10,
                        rms_m=0.001,
                        normal_prior_deviation_deg=0.0,
                        inlier_points_camera=np.zeros((10, 3)),
                    )
                )

        aggregate_normal, aggregate_height, robust, metrics = (
            MODULE.robust_aggregate_training_planes_by_run(
                estimates,
                minimum_total_frames=6,
                minimum_frames_per_run=3,
                maximum_normal_deviation_deg=30.0,
                maximum_height_deviation_m=1.0,
            )
        )

        # Equal run weighting makes the mean normal the angular bisector and
        # the height the median of run medians, despite a 10:3 frame ratio.
        self.assertAlmostEqual(
            MODULE.angle_degrees(aggregate_normal, normal_a),
            MODULE.angle_degrees(aggregate_normal, normal_b),
            places=8,
        )
        self.assertAlmostEqual(1.2, aggregate_height, places=8)
        self.assertEqual(13, len(robust))
        self.assertEqual(
            "robust aggregate within each run, then equal-weight run aggregates",
            metrics["aggregation_policy"],
        )
        self.assertAlmostEqual(
            0.4,
            metrics["cross_run_uncertainty"][
                "height_pairwise_difference_m_max"
            ],
            places=8,
        )

    def test_floor_fit_recovers_camera_gravity_and_height(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            width, height = 320, 180
            intrinsics = np.asarray(
                [
                    [220.0, 0.0, width / 2.0],
                    [0.0, 220.0, height / 2.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            tilt_rad = np.deg2rad(42.0)
            normal = MODULE.normalize(
                np.asarray(
                    [0.03, -np.cos(tilt_rad), -np.sin(tilt_rad)]
                )
            )
            expected_height = 1.22
            depth_path = root / "depth.png"
            intrinsics_path = root / "intrinsics.npy"
            cv2.imwrite(
                str(depth_path),
                synthetic_floor_depth(
                    width=width,
                    height=height,
                    intrinsics=intrinsics,
                    normal_camera=normal,
                    camera_height_m=expected_height,
                ),
            )
            np.save(intrinsics_path, intrinsics)
            frame = MODULE.FrameInput(
                frame_id="synthetic",
                source_kind="unit_test",
                depth_path=depth_path,
                intrinsics_path=intrinsics_path,
            )
            nominal_rotation = optical_level_rotation()
            estimate = MODULE.fit_ground_plane(
                frame,
                nominal_up_camera=nominal_rotation.T
                @ np.asarray([0.0, 0.0, 1.0]),
                settings=MODULE.GroundFitSettings(
                    max_depth_m=5.0,
                    pixel_stride=2,
                    max_ransac_points=8000,
                    ransac_iterations=250,
                    minimum_candidate_points=300,
                    minimum_inlier_ratio=0.50,
                    maximum_normal_prior_deviation_deg=65.0,
                ),
                random_seed=7,
            )

            self.assertLess(
                MODULE.angle_degrees(estimate.normal_camera, normal),
                0.25,
            )
            self.assertAlmostEqual(expected_height, estimate.height_m, places=2)
            self.assertGreater(estimate.inlier_ratio, 0.90)

    def test_candidate_changes_only_observable_height_and_tilt(self) -> None:
        nominal = np.eye(4, dtype=np.float64)
        nominal[:3, :3] = optical_level_rotation()
        nominal[:3, 3] = [0.25, -0.04, 1.10]
        tilt_rad = np.deg2rad(38.0)
        normal = MODULE.normalize(
            np.asarray([0.02, -np.cos(tilt_rad), -np.sin(tilt_rad)])
        )

        candidate, correction = MODULE.candidate_extrinsic_from_ground(
            nominal,
            normal,
            np.asarray([0.0, 0.0, 1.0]),
            1.24,
        )

        np.testing.assert_allclose(candidate[:2, 3], nominal[:2, 3])
        self.assertAlmostEqual(1.24, candidate[2, 3], places=8)
        np.testing.assert_allclose(
            candidate[:3, :3] @ normal,
            [0.0, 0.0, 1.0],
            atol=1.0e-8,
        )
        self.assertAlmostEqual(np.linalg.det(candidate[:3, :3]), 1.0, places=8)
        correction_axis_effect = correction @ (
            nominal[:3, :3] @ normal
        )
        np.testing.assert_allclose(
            correction_axis_effect,
            [0.0, 0.0, 1.0],
            atol=1.0e-8,
        )

    def test_base_camera_z_subtracts_map_to_base_robot_center_height(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_pose = np.eye(4, dtype=np.float64)
            base_pose[2, 3] = 0.732
            base_pose_path = root / "base_pose.npy"
            np.save(base_pose_path, base_pose)
            frame = MODULE.FrameInput(
                frame_id="height_equation",
                source_kind="unit_test",
                depth_path=Path("depth.png"),
                intrinsics_path=Path("intrinsics.npy"),
                base_pose_path=base_pose_path,
            )
            estimate = MODULE.PlaneEstimate(
                frame=frame,
                normal_camera=np.asarray([0.0, -0.5, -0.866]),
                height_m=1.292,
                inlier_ratio=1.0,
                inlier_count=3,
                candidate_point_count=3,
                rms_m=0.0,
                normal_prior_deviation_deg=0.0,
                inlier_points_camera=np.zeros((3, 3)),
            )
            nominal = np.eye(4, dtype=np.float64)
            nominal[:3, 3] = [0.25, 0.0, 1.10]

            solved_z, rows = MODULE.solve_base_camera_z_from_planes(
                [estimate],
                nominal,
                minimum_frames=1,
            )

            self.assertAlmostEqual(0.560, solved_z, places=6)
            self.assertAlmostEqual(
                0.732,
                rows[0]["map_to_base_translation_z_m"],
                places=6,
            )

    def test_world_frame_validation_uses_map_to_base_pose(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            normal = MODULE.normalize(
                np.asarray([0.0, -0.5, -0.866])
            )
            observed_camera_height = 1.292
            base_pose = np.eye(4, dtype=np.float64)
            base_pose[2, 3] = 0.732
            base_pose_path = root / "base_pose.npy"
            np.save(base_pose_path, base_pose)
            frame = MODULE.FrameInput(
                frame_id="world_check",
                source_kind="unit_test",
                depth_path=Path("depth.png"),
                intrinsics_path=Path("intrinsics.npy"),
                base_pose_path=base_pose_path,
            )
            floor_center = -observed_camera_height * normal
            tangent_one = MODULE.normalize(
                np.cross(normal, [1.0, 0.0, 0.0])
            )
            tangent_two = np.cross(normal, tangent_one)
            points = np.asarray(
                [
                    floor_center + x * tangent_one + y * tangent_two
                    for x in (-0.4, 0.0, 0.4)
                    for y in (-0.4, 0.0, 0.4)
                ]
            )
            estimate = MODULE.PlaneEstimate(
                frame=frame,
                normal_camera=normal,
                height_m=observed_camera_height,
                inlier_ratio=1.0,
                inlier_count=len(points),
                candidate_point_count=len(points),
                rms_m=0.0,
                normal_prior_deviation_deg=0.0,
                inlier_points_camera=points,
            )
            nominal = np.eye(4, dtype=np.float64)
            nominal[:3, :3] = optical_level_rotation()
            candidate, _ = MODULE.candidate_extrinsic_from_ground(
                nominal,
                normal,
                np.asarray([0.0, 0.0, 1.0]),
                0.560,
            )

            validation = MODULE.validate_candidate(
                [estimate],
                candidate,
                minimum_frames=1,
                maximum_normal_error_deg=0.1,
                maximum_height_error_m=0.001,
                maximum_ground_rms_m=0.001,
            )

            self.assertTrue(validation["passed"])
            self.assertAlmostEqual(
                0.0,
                validation["frames"][0]["ground_z_median"],
                places=8,
            )
            self.assertAlmostEqual(
                observed_camera_height,
                validation["frames"][0][
                    "predicted_camera_height_above_map_ground_m"
                ],
                places=8,
            )

    def test_held_out_validation_rejects_inconsistent_plane(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nominal = np.eye(4, dtype=np.float64)
            nominal[:3, :3] = optical_level_rotation()
            candidate_normal = np.asarray([0.0, -0.8, -0.6])
            candidate, _ = MODULE.candidate_extrinsic_from_ground(
                nominal,
                candidate_normal,
                np.asarray([0.0, 0.0, 1.0]),
                1.2,
            )
            inconsistent_normal = MODULE.normalize(
                np.asarray([0.0, -0.5, -0.866])
            )
            point = -1.35 * inconsistent_normal
            tangent_one = MODULE.normalize(
                np.cross(inconsistent_normal, [1.0, 0.0, 0.0])
            )
            tangent_two = np.cross(inconsistent_normal, tangent_one)
            points = np.asarray(
                [
                    point + x * tangent_one + y * tangent_two
                    for x in (-0.4, 0.0, 0.4)
                    for y in (-0.4, 0.0, 0.4)
                ]
            )
            base_pose_path = root / "base_pose.npy"
            np.save(base_pose_path, np.eye(4, dtype=np.float64))
            dummy = MODULE.FrameInput(
                frame_id="held_out",
                source_kind="unit_test",
                depth_path=Path("depth.png"),
                intrinsics_path=Path("intrinsics.npy"),
                base_pose_path=base_pose_path,
            )
            estimate = MODULE.PlaneEstimate(
                frame=dummy,
                normal_camera=inconsistent_normal,
                height_m=1.35,
                inlier_ratio=1.0,
                inlier_count=len(points),
                candidate_point_count=len(points),
                rms_m=0.0,
                normal_prior_deviation_deg=0.0,
                inlier_points_camera=points,
            )

            validation = MODULE.validate_candidate(
                [estimate],
                candidate,
                minimum_frames=1,
                maximum_normal_error_deg=3.0,
                maximum_height_error_m=0.05,
                maximum_ground_rms_m=0.03,
            )

        self.assertFalse(validation["passed"])
        self.assertFalse(validation["frames"][0]["passed"])

    def test_outputs_are_candidate_only_and_do_not_modify_nominal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "robot.yaml"
            nominal = np.eye(4, dtype=np.float64)
            nominal[:3, :3] = optical_level_rotation()
            nominal[:3, 3] = [0.25, 0.0, 1.10]
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "extrinsics": {
                            "base_to_camera": {
                                "matrix": nominal.tolist(),
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            before = config_path.read_bytes()
            candidate = nominal.copy()
            candidate[2, 3] = 1.23
            audit = {
                "created_at": "2026-07-31T00:00:00",
                "validation": {"passed": True},
            }

            candidate_path, audit_path = MODULE.write_outputs(
                root / "result",
                audit=audit,
                candidate_matrix=candidate,
                nominal_matrix=nominal,
                nominal_config_path=config_path,
            )

            self.assertEqual(before, config_path.read_bytes())
            payload = yaml.safe_load(
                candidate_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                "offline_validated_candidate_not_applied",
                payload["status"],
            )
            self.assertFalse(
                payload["application"]["automatic_apply_performed"]
            )
            self.assertFalse(payload["application"]["input_config_modified"])
            self.assertEqual(
                MODULE.file_sha256(audit_path),
                payload["audit_json_sha256"],
            )
            audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertTrue(audit_payload["validation"]["passed"])


if __name__ == "__main__":
    unittest.main()
