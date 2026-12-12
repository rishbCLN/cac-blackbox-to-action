#!/usr/bin/env bash
# CAC v2: refitted-SCM audit and known-SCM synthetic worlds on the v2 artifacts.
# Run after run_v2_phase0.sh (needs its saved plans and models).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
# Thousands of tiny tree predictions: one OpenMP thread per process is ~10x
# faster than a full pool per call. Results do not depend on the thread count.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
PY="${PY:-python}"
OUT="$ROOT/runs/v2"
export CAC_DATA_PROCESSED="$OUT/data/processed" CAC_MODELS_DIR="$OUT/models" \
       CAC_RESULTS_DIR="$OUT/results" CAC_FIGURES_DIR="$OUT/figures" \
       CAC_TABLES_DIR="$OUT/tables" CAC_LOG_DIR="$OUT/logs"
"$PY" experiments/07_decircular_audit.py -a rescore
"$PY" -c "from src.data.preprocess import build_dataset; [build_dataset(d) for d in ('synth_reach', 'synth_block')]"
"$PY" experiments/08_known_scm.py
