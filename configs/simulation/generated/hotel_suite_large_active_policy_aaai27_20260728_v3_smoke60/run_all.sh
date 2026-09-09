#!/usr/bin/env bash
set -euo pipefail
cd /home/fq/BJHYZJ_FQ/DREAM

echo '[baseline-matrix] aaai27_active_v3_smoke60_hotel_suite_large_full_guai_seed037'
bash tools/run_simulated_world_model_experiment.sh --config /home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/hotel_suite_large_active_policy_aaai27_20260728_v3_smoke60/hotel_suite_large_full_guai_seed037.yaml --episode-id aaai27_active_v3_smoke60_hotel_suite_large_full_guai_seed037
