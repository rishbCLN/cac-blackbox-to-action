"""Merge the real-data baseline rerun (reviewer gap G1) into one results folder.

After review the three point-based baselines (Random, Wachter-style, DiCE-random)
were rerun on real data with ``BASELINES_RESPECT_ACTION_RULES`` on, using the
pre-registered black boxes in ``runs/v2/models``. Every other method keeps its
pre-registered rows. Diabetes was not rerun and keeps all of its v2 rows.

Inputs
------
``JOBS/02_<dataset>_42/results``     experiment 02 for the three baselines
``JOBS/06_<dataset>_<seed>/results`` experiment 06 for the three baselines (CAC rows
                                     were seeded from v2 so the paired tests ran)

Output (``runs/v2_fix/results/real``)
-------------------------------------
The v2 per-plan, per-record and summary tables with the baseline rows of
Adult, German and HELOC replaced, and ``rerun_manifest.json``. Run
``06_significance.py --aggregate-only`` on the folder afterwards for the
aggregate and paired tests.

    python tools/merge_fixed_real_baselines.py --jobs /path/to/jobs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "runs" / "v2" / "results"
OUT = ROOT / "runs" / "v2_fix" / "results" / "real"
DATASETS = ("adult", "german", "heloc")
BASELINES = ("random", "wachter", "dice")
SEEDS = (42, 0, 1, 2, 3, 4, 5, 6, 7, 8)
#: Tables written by experiment 02 that carry one row per (dataset, method, ...).
TABLES_02 = ("counterfactuals", "faithfulness_per_cf", "feasibility_per_cf", "headline",
             "method_comparison", "method_runs", "faithfulness", "feasibility",
             "diversity")
TABLES_06 = ("significance_runs", "significance_per_record")


def replace_rows(old: pd.DataFrame, new: pd.DataFrame, name: str) -> pd.DataFrame:
    hit = old.dataset.isin(DATASETS) & old.method.isin(BASELINES)
    new = new[new.dataset.isin(DATASETS) & new.method.isin(BASELINES)]
    # CAC-only columns (objective terms, generations) are absent for the baselines.
    assert set(new.columns) <= set(old.columns), f"{name}: unexpected columns"
    for (d, m), g in old[hit].groupby(["dataset", "method"]):
        assert ((new.dataset == d) & (new.method == m)).any(), f"{name}: no rerun for {d}/{m}"
    merged = pd.concat([old[~hit], new.reindex(columns=old.columns)], ignore_index=True)
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=Path, required=True)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {"datasets": DATASETS, "methods": BASELINES,
                                   "seeds": SEEDS, "tables": {}}

    for name in TABLES_02:
        if not (V2 / f"{name}.csv").exists():
            continue
        old = pd.read_csv(V2 / f"{name}.csv", low_memory=False)
        if not {"dataset", "method"} <= set(old.columns):
            continue
        new = pd.concat([pd.read_csv(args.jobs / f"02_{d}_42" / "results" / f"{name}.csv",
                                     low_memory=False) for d in DATASETS], ignore_index=True)
        merged = replace_rows(old, new, name)
        merged.to_csv(OUT / f"{name}.csv", index=False)
        manifest["tables"][name] = int(len(merged))

    for name in TABLES_06:
        old = pd.read_csv(V2 / f"{name}.csv", low_memory=False)
        parts = []
        for d in DATASETS:
            for s in SEEDS:
                f = args.jobs / f"06_{d}_{s}" / "results" / f"{name}.csv"
                part = pd.read_csv(f, low_memory=False)
                part = part[part.method.isin(BASELINES)]
                assert set(part.seed.unique()) == {s}, f"{f}: wrong seed"
                assert set(part.method.unique()) == set(BASELINES), f"{f}: missing method"
                parts.append(part)
        merged = replace_rows(old, pd.concat(parts, ignore_index=True), name)
        keys = ["dataset", "method", "seed"] + (["record"] if "record" in old.columns else [])
        assert not merged.duplicated(keys).any(), f"{name}: duplicate rows"
        merged.to_csv(OUT / f"{name}.csv", index=False)
        manifest["tables"][name] = int(len(merged))

    # The seed-42 cell of experiment 06 is experiment 02's computation.
    per = pd.read_csv(OUT / "significance_per_record.csv")
    head = pd.read_csv(OUT / "headline.csv")
    for d in DATASETS:
        for m in BASELINES:
            g = per[(per.dataset == d) & (per.method == m) & (per.seed == 42)]
            h = head[(head.dataset == d) & (head.method == m)].iloc[0]
            assert len(g) == int(h.n_records), f"{d}/{m}: record count differs"
            assert abs(g.usable.mean() - h.usable) < 1e-9, f"{d}/{m}: seed 42 U differs"
    (OUT / "rerun_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(manifest['tables'])} tables to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
