#!/usr/bin/env bash
set -euo pipefail
cd "/home/fq/BJHYZJ_FQ/DREAM"

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed037"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed037"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed037"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_combined_seed037.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed037" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed037"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed037"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed037"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_uncertainty_only_seed037.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed037" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed037"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed037"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed037"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_proximity_only_seed037.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed037" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed037"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed037"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed037"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_frontier_only_seed037.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed037" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed047"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed047"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed047"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_combined_seed047.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed047" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed047"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed047"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed047"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_uncertainty_only_seed047.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed047" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed047"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed047"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed047"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_proximity_only_seed047.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed047" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed047"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed047"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed047"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_frontier_only_seed047.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed047" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed057"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed057"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed057"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_combined_seed057.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed057" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed057"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed057"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed057"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_uncertainty_only_seed057.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed057" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed057"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed057"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed057"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_proximity_only_seed057.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed057" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed057"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed057"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed057"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_frontier_only_seed057.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed057" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed067"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed067"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed067"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_combined_seed067.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed067" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed067"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed067"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed067"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_uncertainty_only_seed067.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed067" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed067"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed067"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed067"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_proximity_only_seed067.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed067" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed067"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed067"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed067"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_frontier_only_seed067.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed067" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed077"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed077"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed077"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_combined_seed077.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_combined_seed077" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed077"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed077"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed077"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_uncertainty_only_seed077.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_uncertainty_only_seed077" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed077"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed077"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed077"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_proximity_only_seed077.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_proximity_only_seed077" --run-fine-inspection
fi

EPISODE_DIR="simulated experiments/hotel_suite_large/aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed077"
if [[ -f "$EPISODE_DIR/episode_manifest.json" ]] && python - "$EPISODE_DIR/episode_manifest.json" <<'PY'
import json, sys
raise SystemExit(0 if json.load(open(sys.argv[1])).get('status') == 'finalized' else 1)
PY
then
  echo "[supp-active] skip finalized aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed077"
else
  echo "[supp-active] run aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed077"
  bash tools/run_simulated_world_model_experiment.sh --config "/home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/aaai27_supp_active_inspection_20260730_v1/hotel_suite_large_formal_frontier_only_seed077.yaml" --episode-id "aaai27_supp_active_v1_formal_hotel_suite_large_frontier_only_seed077" --run-fine-inspection
fi
