"""Merge the per-worker seed results under runs/v2/par/* into runs/v2/results.

    python tools/merge_seed_runs.py

Each worker wrote ``significance_runs.csv`` and ``significance_per_record.csv``
for its own (dataset, seed) cells. Cells are keyed by (dataset, method, seed)
and must not overlap with different values; duplicates must be identical.
Afterwards run ``experiments/06_significance.py --aggregate-only``.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "runs" / "v2" / "results"
PAR = ROOT / "runs" / "v2" / "par"

for name, keys in (("significance_runs", ["dataset", "method", "seed"]),
                   ("significance_per_record", ["dataset", "method", "seed", "record"])):
    frames = [pd.read_csv(RES / f"{name}.csv")]
    frames += [pd.read_csv(p / f"{name}.csv") for p in sorted(PAR.iterdir())
               if (p / f"{name}.csv").exists()]
    allrows = pd.concat(frames, ignore_index=True)
    value_cols = [c for c in allrows.columns if c not in keys and c != "wall_s"]
    dup = allrows[allrows.duplicated(keys, keep=False)]
    if not dup.empty:
        clash = dup.groupby(keys)[value_cols].nunique(dropna=False).max(axis=1)
        if (clash > 1).any():
            raise SystemExit(f"{name}: duplicated cells disagree:\n{clash[clash > 1]}")
    merged = allrows.drop_duplicates(keys, keep="first").sort_values(keys)
    merged.to_csv(RES / f"{name}.csv", index=False)
    print(name, len(merged), "rows;",
          merged.groupby("dataset").seed.nunique().to_dict())
