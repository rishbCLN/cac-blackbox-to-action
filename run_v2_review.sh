#!/usr/bin/env bash
# CAC v2, exploratory additions (not pre-registered; see docs/DEVIATIONS_v2.md).
#   1. Karimi et al.-style probabilistic recourse ("prob") on the original twin worlds.
#   2. Stress twin worlds: random added edges, polynomial truth equations and a
#      hidden confounder; every method, including "prob".
# Resumable per (dataset, world).
#
#     bash run_v2_review.sh
#
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
PY="${PY:-python}"

OUT="$ROOT/runs/v2"
export CAC_DATA_PROCESSED="$OUT/data/processed"
export CAC_MODELS_DIR="$OUT/models"
export CAC_RESULTS_DIR="$OUT/results"
export CAC_FIGURES_DIR="$OUT/figures"
export CAC_TABLES_DIR="$OUT/tables"
export CAC_LOG_DIR="$OUT/logs"

pids=()
for d in adult german heloc; do
  "$PY" experiments/09_twin_worlds.py -d "$d" --worlds 0 1 2 3 4 -n 60 \
      -m prob --tag _prob > "$OUT/review_prob_$d.log" 2>&1 &
  pids+=($!)
  "$PY" experiments/09_twin_worlds.py -d "$d" --worlds 0 1 2 3 4 -n 60 \
      --stress --tag _stress > "$OUT/review_stress_$d.log" 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "Done (status $status)"
exit $status
