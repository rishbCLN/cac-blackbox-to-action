#!/usr/bin/env bash
# Rerun the point-based baselines in the twin and stress worlds under the same
# action rules as CAC (reviewer gap G1), rerun HELOC under stricter action rules,
# rerun the real-data baselines on the v2 black boxes, then rebuild the tables.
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
# Sensitivity: HELOC under stricter action rules (counts may only rise,
# PercentTradesNeverDelq not directly settable), every method.
for w in 0 1 2 3 4; do
  CAC_HELOC_STRICT_RULES=true python experiments/09_twin_worlds.py -d heloc --worlds "$w" -n 60 \
    -m random wachter dice mint cac cac_d cac_r prob --tag "_strict_w$w"
  CAC_HELOC_STRICT_RULES=true python experiments/09_twin_worlds.py -d heloc --worlds "$w" -n 60 \
    -m random wachter dice mint cac cac_d cac_r prob --stress --tag "_strict_stress_w$w"
  CAC_HELOC_STRICT_RULES=true python experiments/09_twin_worlds.py -d heloc --worlds "$w" -n 60 \
    -m random dice mint cac cac_d cac_r --graph --tag "_strict_graph_w$w"
done
# Real data: the three baselines with the action rules on the pre-registered
# black boxes (runs/v2/models). One results folder per job; CAC's seed rows are
# copied in first so experiment 06 can run its paired tests.
JOBS=${JOBS:-runs/v2_fix/real_rerun}
for d in heloc adult german; do
  CAC_MODELS_DIR=runs/v2/models CAC_RESULTS_DIR=$JOBS/02_${d}_42/results \
    python experiments/02_compare_methods.py -d "$d" -m random wachter dice
  for s in 42 0 1 2 3 4 5 6 7 8; do
    mkdir -p "$JOBS/06_${d}_$s/results"
    python - "$d" "$s" "$JOBS/06_${d}_$s/results" <<'PY'
import sys, pandas as pd
d, s, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
for f in ("significance_runs", "significance_per_record"):
    t = pd.read_csv(f"runs/v2/results/{f}.csv")
    t[(t.dataset == d) & (t.seed == s) & (t.method == "cac")].to_csv(f"{out}/{f}.csv", index=False)
PY
    CAC_MODELS_DIR=runs/v2/models CAC_RESULTS_DIR=$JOBS/06_${d}_$s/results \
      python experiments/06_significance.py -d "$d" -s "$s" -m random wachter dice cac
  done
done
python tools/merge_fixed_real_baselines.py --jobs "$JOBS"
CAC_RESULTS_DIR=runs/v2_fix/results/real CAC_TABLES_DIR=$JOBS/tables \
  python experiments/06_significance.py --aggregate-only
python tools/merge_fixed_twin_baselines.py "$OUT/twin"
python tools/merge_fixed_twin_baselines.py --graph "$OUT/twin"
python tools/merge_fixed_twin_baselines.py --strict "$OUT/twin"
CAC_RESULTS_DIR=runs/v2_fix/results python experiments/10_twin_analysis.py
CAC_RESULTS_DIR=runs/v2_fix/results python experiments/10_twin_analysis.py --tag _stress
CAC_RESULTS_DIR=runs/v2_fix/results python experiments/10_twin_analysis.py --tag _graph
for t in _strict _strict_stress _strict_graph; do
  CAC_RESULTS_DIR=runs/v2_fix/results python experiments/10_twin_analysis.py --tag $t
done
python paper/build_fix_evidence.py
