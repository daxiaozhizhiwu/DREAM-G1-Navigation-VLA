#!/usr/bin/env python3
"""Materialize resumable PBD-AG multi-scene experiment scripts."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.simulation import load_experiment_config, merge_config  # noqa: E402


def resolve(value: Any, parent: Path) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (parent / path).resolve()


def stage_episode(record: dict[str, Any], stage: str) -> tuple[str, Path]:
    episode_id = f"{record['episode_id']}_{stage}"
    episode_dir = Path(record["output_root"]) / record["simulation_scene"] / episode_id
    return episode_id, episode_dir


def shell_command(record: dict[str, Any], runner_flag: str, stage: str) -> list[str]:
    episode_id_raw, episode_dir = stage_episode(record, stage)
    summary = shlex.quote(str(episode_dir / "06_evaluation/experiment_summary.json"))
    config = shlex.quote(record["config"])
    episode_id = shlex.quote(episode_id_raw)
    command = (
        f"bash tools/run_simulated_world_model_experiment.sh --config {config} "
        f"--episode-id {episode_id}{runner_flag}"
    )
    return [
        f"if [[ -f {summary} ]]; then",
        f"  echo '[matrix] skip complete: {episode_id_raw}'",
        "else",
        f"  {command}",
        "fi",
        "",
    ]


def write_script(
    path: Path,
    records: list[dict[str, Any]],
    runner_flag: str,
    stage: str,
) -> None:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", f"cd {shlex.quote(str(ROOT))}", ""]
    for record in records:
        lines.extend(shell_command(record, runner_flag, stage))
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix",
        default=str(ROOT / "configs/simulation/pbd_ag_multiscene_matrix.yaml"),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tag", default="paper_v1")
    args = parser.parse_args()
    matrix_path = Path(args.matrix).expanduser().resolve()
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    config_dir = output / "resolved_configs"
    config_dir.mkdir()
    seeds = [int(seed) for seed in matrix.get("seeds", [7])]
    variants = matrix.get("variants") or {"ours": {}}
    records: list[dict[str, Any]] = []
    for scene_name, scene_spec in (matrix.get("scenes") or {}).items():
        profile_path = resolve(scene_spec["config"], ROOT)
        profile = load_experiment_config(profile_path)
        for variant_name, variant_spec in variants.items():
            override = variant_spec.get("override") if isinstance(variant_spec, dict) else variant_spec
            for seed in seeds:
                config = merge_config(profile, override or {})
                config.setdefault("simulation", {})["seed"] = seed
                config.setdefault("evaluation", {})["pose_seed"] = seed
                episode_id = f"{scene_name}_{variant_name}_seed{seed:03d}_{args.tag}"
                config_path = config_dir / f"{episode_id}.yaml"
                config_path.write_text(
                    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                output_root = Path(config["experiment"]["output_root"]).expanduser().resolve()
                records.append(
                    {
                        "scene": scene_name,
                        "variant": variant_name,
                        "seed": seed,
                        "episode_id": episode_id,
                        "config": str(config_path),
                        "source_profile": str(profile_path),
                        "output_root": str(output_root),
                        "simulation_scene": config["simulation"]["scene"],
                        "run_fine_inspection": bool(
                            isinstance(variant_spec, dict)
                            and variant_spec.get("run_fine_inspection", False)
                        ),
                    }
                )
    primary = [record for record in records if record["variant"] == "ours"]
    fine = [record for record in primary if record["run_fine_inspection"]]
    write_script(output / "run_mapping_evaluation_all.sh", records, "", "mapping")
    write_script(
        output / "run_capture_contract_primary.sh",
        primary,
        " --prepare-inspections",
        "capture_contract",
    )
    write_script(
        output / "run_full_vlm_primary.sh",
        fine,
        " --run-fine-inspection",
        "full_vlm",
    )
    manifest = {
        "schema_version": "pbd-ag/multiscene-matrix/v1",
        "matrix": str(matrix_path),
        "tag": args.tag,
        "runs": records,
        "episode_suffixes": {
            "mapping_evaluation": "mapping",
            "capture_contract": "capture_contract",
            "full_vlm": "full_vlm",
        },
        "scripts": {
            "mapping_evaluation": str(output / "run_mapping_evaluation_all.sh"),
            "capture_contract": str(output / "run_capture_contract_primary.sh"),
            "full_vlm": str(output / "run_full_vlm_primary.sh"),
        },
    }
    (output / "multiscene_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
