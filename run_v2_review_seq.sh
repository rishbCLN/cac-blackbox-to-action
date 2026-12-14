#!/usr/bin/env bash
# Same as run_v2_review.sh, but one process at a time (low memory). Resumable.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
PY="${PY:-python}"
OUT="$ROOT/runs/v2"
export CAC_DATA_PROCESSED="$OUT/data/processed" CAC_MODELS_DIR="$OUT/models" \
       CAC_RESULTS_DIR="$OUT/results" CAC_FIGURES_DIR="$OUT/figures" \
       CAC_TABLES_DIR="$OUT/tables" CAC_LOG_DIR="$OUT/logs"
for d in adult heloc; do
  echo "$(date '+%T') prob $d"
  "$PY" experiments/09_twin_worlds.py -d "$d" --worlds 0 1 2 3 4 -n 60 -m prob --tag _prob \
      >> "$OUT/review_prob_$d.log" 2>&1 || echo "FAILED prob $d"
done
for d in german heloc adult; do
  for w in 0 1 2 3 4; do
    echo "$(date '+%T') stress $d world $w"
    "$PY" experiments/09_twin_worlds.py -d "$d" --worlds "$w" -n 60 --stress --tag _stress \
        >> "$OUT/review_stress_$d.log" 2>&1 || echo "FAILED stress $d $w"
  done
done
echo "$(date '+%T') all done"
