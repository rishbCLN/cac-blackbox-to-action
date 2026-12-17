#!/usr/bin/env bash
# CAC v2, exploratory analyses E1 (PROBE-style baseline) and E2 (ensemble size and
# delta). Not pre-registered; see docs/DEVIATIONS_v2.md. Resumable.
#
#     bash run_v2_exploratory.sh
#
# Outputs: runs/v2/results/exploratory/. Four processes at a time (~1-2 GB each).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
PY="${PY:-python}"
OUT="$ROOT/runs/v2"
export CAC_DATA_PROCESSED="$OUT/data/processed" CAC_MODELS_DIR="$OUT/models" \
       CAC_RESULTS_DIR="$OUT/results" CAC_FIGURES_DIR="$OUT/figures" \
       CAC_TABLES_DIR="$OUT/tables" CAC_LOG_DIR="$OUT/logs"
LOG="$OUT/exploratory"
mkdir -p "$LOG"

echo "$(date '+%F %T') select lambda_IR on real training applicants"
"$PY" experiments/12_exploratory.py select-lambda >> "$LOG/select_lambda.log" 2>&1 \
  || { echo "lambda selection failed"; exit 1; }

echo "$(date '+%F %T') E2 + E1 on the original twin worlds, and E1 on real data and stress worlds"
pids=()
for d in adult german heloc; do
  "$PY" experiments/12_exploratory.py twin -d "$d" >> "$LOG/twin_$d.log" 2>&1 &
  pids+=($!)
done
( "$PY" experiments/12_exploratory.py real >> "$LOG/real.log" 2>&1
  for d in german heloc adult; do
    "$PY" experiments/12_exploratory.py twin -d "$d" --stress >> "$LOG/stress_$d.log" 2>&1
  done ) &
pids+=($!)
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "$(date '+%F %T') done (status $status)"
exit $status
