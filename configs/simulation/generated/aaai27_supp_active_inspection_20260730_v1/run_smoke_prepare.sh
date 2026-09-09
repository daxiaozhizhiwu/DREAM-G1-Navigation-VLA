#!/usr/bin/env bash
set -euo pipefail
cd "/home/fq/BJHYZJ_FQ/DREAM"

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_smoke_r2_hotel_suite_large_combined_seed031"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_smoke_r2_hotel_suite_large_combined_seed031"
else
  echo "[supp-active] run aaai27_supp_active_v1_smoke_r2_hotel_suite_large_combined_seed031"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_smoke_combined_seed031.yaml" --episode-id "aaai27_supp_active_v1_smoke_r2_hotel_suite_large_combined_seed031" --prepare-inspections
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_smoke_r2_hotel_suite_large_uncertainty_only_seed031"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_smoke_r2_hotel_suite_large_uncertainty_only_seed031"
else
  echo "[supp-active] run aaai27_supp_active_v1_smoke_r2_hotel_suite_large_uncertainty_only_seed031"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_smoke_uncertainty_only_seed031.yaml" --episode-id "aaai27_supp_active_v1_smoke_r2_hotel_suite_large_uncertainty_only_seed031" --prepare-inspections
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_smoke_r2_hotel_suite_large_proximity_only_seed031"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_smoke_r2_hotel_suite_large_proximity_only_seed031"
else
  echo "[supp-active] run aaai27_supp_active_v1_smoke_r2_hotel_suite_large_proximity_only_seed031"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_smoke_proximity_only_seed031.yaml" --episode-id "aaai27_supp_active_v1_smoke_r2_hotel_suite_large_proximity_only_seed031" --prepare-inspections
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_smoke_r2_hotel_suite_large_frontier_only_seed031"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_smoke_r2_hotel_suite_large_frontier_only_seed031"
else
  echo "[supp-active] run aaai27_supp_active_v1_smoke_r2_hotel_suite_large_frontier_only_seed031"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_smoke_frontier_only_seed031.yaml" --episode-id "aaai27_supp_active_v1_smoke_r2_hotel_suite_large_frontier_only_seed031" --prepare-inspections
fi
