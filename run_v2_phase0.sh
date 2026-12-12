#!/usr/bin/env bash
# CAC v2, Phase 0: rerun the main study with the hygiene fixes.
# See docs/PREREGISTRATION_v2.md. All outputs go under runs/v2/, so the v1
# artifacts behind the current manuscript are left untouched.
#
#     bash run_v2_phase0.sh            # full run (many hours; resumable)
#
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
# Thousands of tiny tree predictions: one OpenMP thread per process is ~10x
# faster than a full pool per call. Results do not depend on the thread count.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
PY="${PY:-python}"

OUT="$ROOT/runs/v2"
export CAC_DATA_PROCESSED="$OUT/data/processed"
export CAC_MODELS_DIR="$OUT/models"
export CAC_RESULTS_DIR="$OUT/results"
export CAC_FIGURES_DIR="$OUT/figures"
export CAC_TABLES_DIR="$OUT/tables"
export CAC_LOG_DIR="$OUT/logs"
mkdir -p "$OUT"

step() { echo; echo "===== $(date '+%F %T')  $* ====="; }

step "Pre-registration hash"
sha256sum docs/PREREGISTRATION_v2.md | tee -a "$OUT/preregistration.sha256"
git rev-parse HEAD 2>/dev/null | sed 's/^/git HEAD: /' | tee -a "$OUT/preregistration.sha256" || true

step "1/6  Train black boxes (post-split imputation, train-CV tuning)"
"$PY" experiments/01_train_blackbox.py

step "2/6  Validate structural causal models"
"$PY" -m src.scm.validate_scm

step "3/6  Cost / actionability models"
"$PY" -m src.cost.cost_functions

step "4/6  Main comparison at seed 42"
"$PY" experiments/02_compare_methods.py

step "5/6  Ten-seed significance study (resumable)"
"$PY" experiments/06_significance.py

step "6/6  Objective ablation at seed 42"
"$PY" experiments/03_ablation.py

step "Done"
