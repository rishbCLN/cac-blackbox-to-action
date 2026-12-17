#!/usr/bin/env bash
# Rerun the point-based baselines in the twin and stress worlds under the same
# action rules as CAC (reviewer gap G1), then rebuild the corrected twin tables.
# Needs runs/v2/data/processed and the trained models (CAC_MODELS_DIR).
# About 8 h of 4-core time run serially (HELOC Wachter and CAC-R dominate);
# the per-world jobs are independent and can run in parallel.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-runs/v2_fix/rerun}
export CAC_DATA_PROCESSED=${CAC_DATA_PROCESSED:-runs/v2/data/processed}
export CAC_MODELS_DIR=${CAC_MODELS_DIR:-models}
export CAC_RESULTS_DIR=$OUT OMP_NUM_THREADS=1
for v in "" _stress; do
  flag=""; [ -n "$v" ] && flag="--stress"
  for d in heloc german adult; do
    for w in 0 1 2 3 4; do
      python experiments/09_twin_worlds.py -d "$d" --worlds "$w" -n 60 \
        -m random wachter dice $flag --tag "${v}_w$w"
    done
  done
done
# Exploratory graph-error worlds (strong random added edges, reversed edges).
for d in heloc german adult; do
  for w in 0 1 2 3 4; do
    python experiments/09_twin_worlds.py -d "$d" --worlds "$w" -n 60 \
      -m random dice mint cac cac_d cac_r --graph --tag "_graph_w$w"
  done
done
# Platform check: world 0 with the old rules (CAC_BASELINES_RESPECT_ACTION_RULES=false).
PLAT=${PLAT:-runs/v2_fix/platform_rerun}
mkdir -p runs/v2_fix/results/platform
for v in "" _stress; do
  flag=""; methods="random wachter dice"
  [ -n "$v" ] && { flag="--stress"; methods="wachter"; }
  for d in heloc german adult; do
    CAC_BASELINES_RESPECT_ACTION_RULES=false CAC_RESULTS_DIR=$PLAT \
      python experiments/09_twin_worlds.py -d "$d" --worlds 0 -n 60 -m $methods $flag --tag "${v}_w0"
    cp "$PLAT/twin/plans_${d}${v}_w0.csv" runs/v2_fix/results/platform/
  done
done
python tools/merge_fixed_twin_baselines.py "$OUT/twin"
python tools/merge_fixed_twin_baselines.py --graph "$OUT/twin"
CAC_RESULTS_DIR=runs/v2_fix/results python experiments/10_twin_analysis.py
CAC_RESULTS_DIR=runs/v2_fix/results python experiments/10_twin_analysis.py --tag _stress
CAC_RESULTS_DIR=runs/v2_fix/results python experiments/10_twin_analysis.py --tag _graph
python paper/build_fix_evidence.py
