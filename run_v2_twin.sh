#!/usr/bin/env bash
# CAC v2, Phases 1-2: twin-world ground-truth evaluation and CAC-R.
# See docs/PREREGISTRATION_v2_twin.md. Needs the Phase 0 processed data
# (runs/v2/data/processed). Resumable per (dataset, world).
#
#     bash run_v2_twin.sh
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

echo "===== $(date '+%F %T')  Pre-registration hash"
sha256sum docs/PREREGISTRATION_v2_twin.md | tee -a "$OUT/preregistration_twin.sha256"
git rev-parse HEAD 2>/dev/null | sed 's/^/git HEAD: /' | tee -a "$OUT/preregistration_twin.sha256" || true

echo "===== $(date '+%F %T')  Twin worlds (three datasets in parallel)"
pids=()
for d in adult german heloc; do
  "$PY" experiments/09_twin_worlds.py -d "$d" --worlds 0 1 2 3 4 -n 60 \
      > "$OUT/twin_$d.log" 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done

echo "===== $(date '+%F %T')  Analysis"
"$PY" experiments/10_twin_analysis.py
echo "===== $(date '+%F %T')  Done (status $status)"
exit $status
