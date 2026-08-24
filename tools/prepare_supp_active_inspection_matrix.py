from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = (
    ROOT
    / "configs/simulation/generated/"
    "hotel_suite_large_active_policy_aaai27_20260728_v2/"
    "hotel_suite_large_pbd_ag_seed007.yaml"
)
DEFAULT_OUTPUT = (
    ROOT
    / "configs/simulation/generated/"
    "aaai27_supp_active_inspection_20260730_v1"
)

POLICIES = {
    "combined": {
        "fixture_target_policy": "dream",
        "fixture_priority_enabled": True,
        "definition": "0.8 graph-state uncertainty + 0.2 proximity",
    },
    "uncertainty_only": {
        "fixture_target_policy": "uncertainty_only",
        "fixture_priority_enabled": True,
        "definition": "graph-state uncertainty only",
    },
    "proximity_only": {
        "fixture_target_policy": "geometry_only",
        "fixture_priority_enabled": True,
        "definition": "proximity only",
    },
    "frontier_only": {
        "fixture_target_policy": "geometry_only",
        "fixture_priority_enabled": False,
        "definition": "standard frontier exploration; fixture inspection disabled",
    },
}

FORMAL_SEEDS = (37, 47, 57, 67, 77)
SMOKE_SEED = 31


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolved_config(
    base: dict[str, Any],
    *,
    policy: str,
    seed: int,
    frames: int,
    path_cap_m: float,
    phase: str,
) -> dict[str, Any]:
    spec = POLICIES[policy]
    config = deepcopy(base)
    episode_phase = "smoke_r2" if phase == "smoke" else phase
    config["experiment"]["name"] = (
        f"aaai27_supp_active_v1_{episode_phase}_{policy}_seed{seed:03d}"
    )
    config["simulation"]["seed"] = int(seed)
    config["simulation"]["num_frames"] = int(frames)
    config["exploration"]["fixture_priority_enabled"] = bool(
        spec["fixture_priority_enabled"]
    )
    # Unknown-space exploration is identical for every method.  The separate
    # field below changes only the already-discovered fixture queue.
    config["exploration"]["baseline_policy"] = "frontier"
    config["exploration"]["fixture_target_policy"] = str(
        spec["fixture_target_policy"]
    )
    config["exploration"]["baseline_random_seed"] = int(seed)
    config["exploration"]["max_path_length_m"] = float(path_cap_m)

    # Coarse verification stays disabled so the only remote-model work is the
    # fine inventory/verification pipeline shared by the inspection policies.
    config["exploration"]["online_fixture_vlm_verify"] = False
    config["exploration"]["max_vlfm_calls"] = 0

    # The runner interprets zero as unlimited.  A common positive cap makes the
    # number of attempted fine-inspection transactions explicit and bounded.
    config["inspection"]["max_targets"] = 6
    config["benchmark"]["method"] = policy
    config["benchmark"]["seed"] = int(seed)
    config["benchmark"]["fresh_rollout_required"] = True
    config["benchmark"]["ground_truth_visible_to_algorithm"] = False
    config["benchmark"]["budgets"] = {
        "frames": int(frames),
        "path_length_m": float(path_cap_m),
        "navigation_goals": None,
        "coarse_vlm_calls": 0,
        "fine_inspection_transactions": 6,
    }
    config["benchmark"]["online_fixture_vlm"] = "disabled"
    config["benchmark"]["fine_worker"] = "qwen_grounded_sam2"
    config["benchmark"]["phase"] = phase
    config["benchmark"]["policy_definition"] = spec["definition"]
    return config


def normalized_fairness_view(config: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(config)
    payload["experiment"]["name"] = "<varies>"
    payload["simulation"]["seed"] = "<paired-seed>"
    payload["exploration"]["fixture_priority_enabled"] = "<policy>"
    payload["exploration"]["fixture_target_policy"] = "<policy>"
    payload["exploration"]["baseline_random_seed"] = "<paired-seed>"
    payload["benchmark"]["method"] = "<policy>"
    payload["benchmark"]["seed"] = "<paired-seed>"
    payload["benchmark"]["policy_definition"] = "<policy>"
    return payload


def write_run_script(
    path: Path,
    records: list[dict[str, Any]],
    *,
    execute_fine: bool,
) -> None:
    mode = "--run-fine-inspection" if execute_fine else "--prepare-inspections"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'cd "{ROOT}"',
        "",
    ]
    for record in records:
        episode_id = record["episode_id"]
        config = record["config"]
        lines.extend(
            [
                f'EPISODE_DIR="simulated experiments/hotel_suite_large/{episode_id}"',
                'if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && '
                "python - \"$EPISODE_DIR/episode_manifest.json\" <<'PY'",
                "import json, sys",
                "raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') "
                "== 'finalized' else 1)",
                "PY",
                "then",
                f'  echo "[supp-active] skip finalized {episode_id}"',
                "else",
                f'  echo "[supp-active] run {episode_id}"',
                "  bash tools/run_simulated_world_model_experiment.sh "
                f'--config "{config}" --episode-id "{episode_id}" {mode}',
                "fi",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze the AAAI-27 supplementary active-inspection matrix."
    )
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    base_path = args.base_config.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    fairness_hashes: dict[str, set[str]] = {"smoke": set(), "formal": set()}
    for phase, seeds, frames, path_cap in (
        ("smoke", (SMOKE_SEED,), 180, 45.0),
        ("formal", FORMAL_SEEDS, 300, 75.0),
    ):
        for seed in seeds:
            for policy in POLICIES:
                config = resolved_config(
                    base,
                    policy=policy,
                    seed=seed,
                    frames=frames,
                    path_cap_m=path_cap,
                    phase=phase,
                )
                filename = (
                    f"hotel_suite_large_{phase}_{policy}_seed{seed:03d}.yaml"
                )
                config_path = output_dir / filename
                config_path.write_text(
                    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                normalized = json.dumps(
                    normalized_fairness_view(config),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                fairness_hash = hashlib.sha256(normalized).hexdigest()
                fairness_hashes[phase].add(fairness_hash)
                records.append(
                    {
                        "phase": phase,
                        "scene": "hotel_suite_large",
                        "policy": policy,
                        "seed": seed,
                        "episode_id": (
                            f"aaai27_supp_active_v1_"
                            f"{'smoke_r2' if phase == 'smoke' else phase}_"
                            f"hotel_suite_large_{policy}_seed{seed:03d}"
                        ),
                        "config": str(config_path),
                        "config_sha256": sha256(config_path),
                        "normalized_fairness_sha256": fairness_hash,
                    }
                )

    if any(len(values) != 1 for values in fairness_hashes.values()):
        raise RuntimeError(
            f"normalized fairness mismatch across policies: {fairness_hashes}"
        )

    matrix = {
        "schema_version": "dream/supp-active-inspection-matrix/v1",
        "scene": "hotel_suite_large",
        "development_smoke_seed": SMOKE_SEED,
        "formal_held_out_seeds": list(FORMAL_SEEDS),
        "policies": POLICIES,
        "formal_budgets": {
            "semantic_keyframes": 300,
            "path_length_m": 75.0,
            "coarse_vlm_calls": 0,
            "fine_inspection_transactions": 6,
        },
        "base_config": str(base_path),
        "base_config_sha256": sha256(base_path),
        "source_sha256": {
            "live_mapper": sha256(ROOT / "tools/live_simulated_dream_mapping.py"),
            "runner": sha256(
                ROOT / "tools/run_simulated_world_model_experiment.sh"
            ),
            "fine_worker": sha256(
                ROOT / "tools/run_simulated_fine_inspection.py"
            ),
        },
        "records": records,
    }
    (output_dir / "matrix_manifest.json").write_text(
        json.dumps(matrix, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_run_script(
        output_dir / "run_smoke_prepare.sh",
        [record for record in records if record["phase"] == "smoke"],
        execute_fine=False,
    )
    write_run_script(
        output_dir / "run_smoke_full.sh",
        [
            {
                **record,
                "episode_id": str(record["episode_id"]).replace(
                    "_smoke_r2_",
                    "_smoke_full_r1_",
                ),
            }
            for record in records
            if record["phase"] == "smoke"
            and record["policy"] == "combined"
        ],
        execute_fine=True,
    )
    write_run_script(
        output_dir / "run_formal.sh",
        [record for record in records if record["phase"] == "formal"],
        execute_fine=True,
    )
    print(output_dir / "matrix_manifest.json")


if __name__ == "__main__":
    main()
