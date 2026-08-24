from __future__ import annotations

import json
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import finalize_interrupted_simulation_episode as SAFE_FINALIZER  # noqa: E402
from finalize_interrupted_simulation_episode import (  # noqa: E402
    ONLINE_FIXTURE_GRAPH_SCHEMA,
    safe_finalize_environment,
    safe_inspection_recovery_mode,
    safe_online_fixture_graph,
)


class SimulationInterruptRecoveryTest(unittest.TestCase):
    def test_safe_finalize_matches_normal_coarse_graph_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            episode = Path(temporary) / "episode"
            mapping_dir = episode / "02_mapping"
            mapping_dir.mkdir(parents=True)
            paths = {
                "capture": str(episode / "01_capture"),
                "mapping": str(mapping_dir),
                "scene_graph": str(episode / "03_scene_graph"),
                "incremental_runs": str(episode / "07_incremental_runs"),
                "logs": str(episode / "logs"),
            }
            (episode / "episode_manifest.json").write_text(
                json.dumps(
                    {
                        "paths": paths,
                        "recovery": {"processed_prefix_frames": 40},
                    }
                ),
                encoding="utf-8",
            )
            safe_snapshot = mapping_dir / "fixture_scene_graph_frame_000040.json"
            safe_snapshot.write_text(
                json.dumps(
                    {
                        "schema_version": ONLINE_FIXTURE_GRAPH_SCHEMA,
                        "frame": 40,
                        "ground_truth_used": False,
                        "nodes": {"floor_0": {"class_name": "floor"}},
                    }
                ),
                encoding="utf-8",
            )
            # This mutable alias represents work newer than the recovered map
            # and must not be reconciled into the frame-40 batch graph.
            (mapping_dir / "fixture_scene_graph_latest.json").write_text(
                json.dumps(
                    {
                        "schema_version": ONLINE_FIXTURE_GRAPH_SCHEMA,
                        "frame": 60,
                        "ground_truth_used": False,
                        "nodes": {"floor_0": {"class_name": "floor"}},
                    }
                ),
                encoding="utf-8",
            )
            config = {
                "sensor": {"lidar": {"enabled": False}},
                "mapping": {
                    "queries": "floor,bed,desk",
                    # Recovery must remain local even if normal execution was
                    # configured to verify objects through an external model.
                    "use_mllm_verify_when_available": True,
                },
                "taxonomy": {"fixture_classes": ["bed", "desk"]},
                "evaluation": {"prefix_benchmark": True},
            }

            with mock.patch.object(
                SAFE_FINALIZER,
                "load_episode_config",
                return_value=(config, episode / "config.yaml"),
            ), mock.patch.object(SAFE_FINALIZER, "run_logged") as run_logged, mock.patch.object(
                sys,
                "argv",
                [
                    "finalize_interrupted_simulation_episode.py",
                    "--episode-dir",
                    str(episode),
                ],
            ):
                SAFE_FINALIZER.main()

            commands = [call.args[0] for call in run_logged.call_args_list]
            final_command = next(
                command
                for command in commands
                if "finalize_g1_live_mapping_run.py" in " ".join(command)
            )
            prefix_command = next(
                command
                for command in commands
                if "build_simulated_prefix_scene_graphs.py" in " ".join(command)
            )

            def value_after(command: list[str], flag: str) -> str:
                return command[command.index(flag) + 1]

            self.assertEqual(
                "floor,bed,desk",
                value_after(final_command, "--competition-class-names"),
            )
            self.assertIn("--reconcile-online-fixtures", final_command)
            self.assertEqual(
                str(safe_snapshot.resolve()),
                value_after(final_command, "--online-fixture-graph"),
            )
            self.assertEqual(
                "bed,desk",
                value_after(final_command, "--online-fixture-classes"),
            )
            self.assertEqual(
                "floor,bed,desk",
                value_after(prefix_command, "--competition-class-names"),
            )
            self.assertNotIn("--use-mllm-verify", final_command)
            self.assertTrue(all("--execute" not in command for command in commands))

            normal_runner = (
                ROOT / "tools/run_simulated_world_model_experiment.sh"
            ).read_text(encoding="utf-8")
            normal_final_block = normal_runner.split(
                "python tools/finalize_g1_live_mapping_run.py", 1
            )[1].split('if [[ "$SIM_PREFIX_BENCHMARK" -eq 1 ]]', 1)[0]
            for flag in (
                "--competition-class-names",
                "--reconcile-online-fixtures",
                "--online-fixture-graph",
                "--online-fixture-classes",
            ):
                self.assertIn(flag, normal_final_block)
                self.assertIn(flag, final_command)

    def test_safe_fixture_reconciliation_fails_closed_until_graph_is_proven(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mapping_dir = Path(temporary)
            (mapping_dir / "fixture_scene_graph_frame_000040.json").write_text(
                json.dumps(
                    {
                        "schema_version": ONLINE_FIXTURE_GRAPH_SCHEMA,
                        "frame": 40,
                        "ground_truth_used": True,
                        "nodes": {},
                    }
                ),
                encoding="utf-8",
            )
            (mapping_dir / "fixture_scene_graph_latest.json").write_text(
                json.dumps(
                    {
                        "schema_version": ONLINE_FIXTURE_GRAPH_SCHEMA,
                        "frame": 60,
                        "ground_truth_used": False,
                        "nodes": {},
                    }
                ),
                encoding="utf-8",
            )

            self.assertIsNone(
                safe_online_fixture_graph(mapping_dir, max_frame=None)
            )
            self.assertIsNone(
                safe_online_fixture_graph(mapping_dir, max_frame=40)
            )

            safe_path = mapping_dir / "fixture_scene_graph_frame_000020.json"
            safe_path.write_text(
                json.dumps(
                    {
                        "schema_version": ONLINE_FIXTURE_GRAPH_SCHEMA,
                        "frame": 20,
                        "ground_truth_used": False,
                        "nodes": {},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                safe_path.resolve(),
                safe_online_fixture_graph(mapping_dir, max_frame=40),
            )

    def test_safe_finalize_command_reconciles_and_never_executes_online_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            episode = Path(temporary) / "episode"
            fine_output = episode / "07_incremental_runs/fine_inspection"
            fine_output.mkdir(parents=True)
            (fine_output / "online_fine_inspection_state.json").write_text(
                json.dumps({"records": {"capture_1": {"status": "completed"}}}),
                encoding="utf-8",
            )
            paths = {
                "capture": str(episode / "01_capture"),
                "mapping": str(episode / "02_mapping"),
                "scene_graph": str(episode / "03_scene_graph"),
                "incremental_runs": str(episode / "07_incremental_runs"),
                "logs": str(episode / "logs"),
            }
            (episode / "episode_manifest.json").write_text(
                json.dumps({"paths": paths}),
                encoding="utf-8",
            )
            config = {
                "sensor": {"lidar": {"enabled": False}},
                "taxonomy": {"fixture_classes": ["bed"]},
                "inspection": {"target_fixture_classes": ["bed"]},
            }

            with mock.patch.object(
                SAFE_FINALIZER,
                "load_episode_config",
                return_value=(config, episode / "config.yaml"),
            ), mock.patch.object(SAFE_FINALIZER, "run_logged") as run_logged, mock.patch.object(
                sys,
                "argv",
                [
                    "finalize_interrupted_simulation_episode.py",
                    "--episode-dir",
                    str(episode),
                    "--execute-inspections",
                ],
            ):
                SAFE_FINALIZER.main()

            inspection_commands = [
                call.args[0]
                for call in run_logged.call_args_list
                if "run_simulated_fine_inspection.py" in " ".join(call.args[0])
            ]
            self.assertEqual(1, len(inspection_commands))
            self.assertIn("--reconcile-online-results", inspection_commands[0])
            self.assertIn("--continue-on-error", inspection_commands[0])
            self.assertNotIn("--execute", inspection_commands[0])

    def test_safe_finalize_reconciles_nonempty_online_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "fine_inspection"
            output.mkdir()
            (output / "online_fine_inspection_state.json").write_text(
                json.dumps(
                    {
                        "records": {
                            "capture_completed": {"status": "completed"},
                            "capture_failed": {"status": "failed"},
                        }
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                "reconcile_online",
                safe_inspection_recovery_mode(output, inspections_requested=False),
            )

    def test_safe_finalize_only_prepares_when_online_ledger_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "fine_inspection"
            output.mkdir()
            (output / "online_fine_inspection_state.json").write_text(
                json.dumps({"records": {}}),
                encoding="utf-8",
            )

            self.assertEqual(
                "prepare_only",
                safe_inspection_recovery_mode(output, inspections_requested=True),
            )
            self.assertIsNone(
                safe_inspection_recovery_mode(output, inspections_requested=False)
            )

    def test_safe_finalize_fails_closed_on_invalid_online_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "fine_inspection"
            output.mkdir()
            (output / "online_fine_inspection_state.json").write_text(
                "{not-valid-json",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
                safe_inspection_recovery_mode(output, inspections_requested=True)

    def test_safe_finalize_child_environment_removes_api_credentials(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "DASHSCOPE_API_KEY": "test-only-secret",
                "DEEPSEEK_API_KEY": "test-only-secret",
                "LLM_API_KEY": "test-only-secret",
                "OPENAI_API_KEY": "test-only-secret",
                "SAFE_UNRELATED_VALUE": "preserved",
            },
        ):
            environment = safe_finalize_environment()

        self.assertNotIn("DASHSCOPE_API_KEY", environment)
        self.assertNotIn("DEEPSEEK_API_KEY", environment)
        self.assertNotIn("LLM_API_KEY", environment)
        self.assertNotIn("OPENAI_API_KEY", environment)
        self.assertEqual("preserved", environment["SAFE_UNRELATED_VALUE"])

    def test_recovery_uses_last_complete_checkpoint_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            episode = Path(temporary) / "episode"
            capture = episode / "01_capture"
            mapping = episode / "02_mapping"
            markers = capture / "live_frames"
            checkpoints = mapping / "semantic_map_checkpoints"
            markers.mkdir(parents=True)
            checkpoints.mkdir(parents=True)

            config_path = episode / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "simulation": {"scene": "test", "robot_model": "proxy"},
                        "sensor": {"width": 320, "height": 240},
                        "taxonomy": {"fixture_classes": ["desk"]},
                    }
                ),
                encoding="utf-8",
            )
            config_snapshot = episode / "config_snapshot.yaml"
            config_snapshot.write_text(
                yaml.safe_dump(
                    {
                        "simulation": {"scene": "test", "robot_model": "proxy"},
                        "sensor": {"width": 640, "height": 480},
                        "taxonomy": {"fixture_classes": ["desk"]},
                    }
                ),
                encoding="utf-8",
            )
            for index in range(10):
                (markers / f"{index:06d}.json").write_text(
                    json.dumps(
                        {
                            "image_id": index,
                            "base_position": [0.1 * index, 0.0, 0.0],
                            "base_yaw_rad": 0.0,
                        }
                    ),
                    encoding="utf-8",
                )
            checkpoint = checkpoints / "semantic_map_frame_000008.pkl"
            checkpoint.write_bytes(b"complete-checkpoint-8")
            (mapping / "semantic_map_live.pkl").write_bytes(b"possibly-newer-live-map")
            (mapping / "live_status.json").write_text(
                json.dumps({"processed_frames": 10, "expected_frames": 100}),
                encoding="utf-8",
            )
            (episode / "episode_manifest.json").write_text(
                json.dumps(
                    {
                        "status": "running",
                        "config_path": str(config_path),
                        "config_snapshot_path": str(config_snapshot),
                        "config_snapshot_sha256": hashlib.sha256(
                            config_snapshot.read_bytes()
                        ).hexdigest(),
                        "paths": {"capture": str(capture), "mapping": str(mapping)},
                    }
                ),
                encoding="utf-8",
            )

            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/recover_interrupted_simulation_episode.py"),
                    "--episode-dir",
                    str(episode),
                ],
                cwd=ROOT,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

            frames = json.loads((capture / "frames.json").read_text(encoding="utf-8"))
            self.assertEqual(8, len(frames["frames"]))
            self.assertEqual("latest_persisted_semantic_checkpoint", frames["processed_prefix_source"])
            summary = json.loads((capture / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(640, summary["image_width"])
            self.assertEqual(str(config_snapshot), summary["config_used_for_recovery"])
            self.assertEqual(b"complete-checkpoint-8", (mapping / "semantic_map.pkl").read_bytes())
            recovery = json.loads(
                (episode / "episode_manifest.json").read_text(encoding="utf-8")
            )["recovery"]
            self.assertEqual(2, recovery["unprocessed_frames_excluded"])
            self.assertEqual(str(checkpoint), recovery["selected_semantic_checkpoint"])


if __name__ == "__main__":
    unittest.main()
