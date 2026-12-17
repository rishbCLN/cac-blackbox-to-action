#!/usr/bin/env bash
# CAC v2, exploratory reviewer checks (experiment 13): per-plan scores under the
# single SCM, the search ensemble and an equation-only audit ensemble, plus the
# safety-margin baselines. Not pre-registered; see docs/DEVIATIONS_v2.md.
# Resumable (one output file per dataset and world).
#
#     bash run_v2_review_checks.sh
#
# Outputs: runs/v2/results/review/. Four processes at a time (~1-2 GB each).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PY="${PY:-python}"
OUT="$ROOT/runs/v2"
export CAC_DATA_PROCESSED="$OUT/data/processed" CAC_MODELS_DIR="$OUT/models" \
       CAC_RESULTS_DIR="$OUT/results" CAC_FIGURES_DIR="$OUT/figures" \
       CAC_TABLES_DIR="$OUT/tables" CAC_LOG_DIR="$OUT/logs"
export LOG="$OUT/review"
mkdir -p "$LOG"

jobs=()
for d in adult german heloc; do for w in 0 1 2 3 4; do jobs+=("$d $w"); done; done
for d in adult heloc german; do for w in 0 1 2 3 4; do jobs+=("$d $w --stress"); done; done

echo "$(date '+%F %T') ${#jobs[@]} jobs"
printf '%s\n' "${jobs[@]}" | xargs -P "${JOBS:-4}" -L 1 bash -c \
  'd=$0; w=$1; s=${2:-}; "$PY" experiments/13_review_checks.py -d "$d" --world "$w" $s \
     >> "$LOG/${d}${s:+_stress}_w${w}.log" 2>&1 || echo "failed: $d $w $s"'
status=$?
echo "$(date '+%F %T') done (status $status)"
exit $status
