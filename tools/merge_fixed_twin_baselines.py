"""Replace the point-based baselines in the v2 twin results with the reruns.

The v2 twin runs (11-12 Dec 2026) gave Random, Wachter and DiCE-random only
the immutable features, not the 3-action limit and one-way directions that CAC
searches under (reviewer gap G1).  After the fix in ``src/methods/base.py`` the
three baselines were rerun on the same twin worlds and applicants
(``run_fix_twin.sh``).  This script keeps every other method's plans exactly as
committed in ``runs/v2/results/twin`` and swaps in the rerun baseline plans,
writing the combined files to ``runs/v2_fix/results/twin``.  Run
``experiments/10_twin_analysis.py`` on that folder afterwards (with and without
``--tag _stress``).

    python tools/merge_fixed_twin_baselines.py RERUN_DIR
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "v2" / "results" / "twin"
DST = ROOT / "runs" / "v2_fix" / "results" / "twin"
DATASETS = ("adult", "german", "heloc")
BASELINES = ("random", "wachter", "dice")


ALLOWED_MISMATCH = {("adult", "_stress")}


def main(rerun: Path) -> int:
    import json  # noqa: PLC0415

    DST.mkdir(parents=True, exist_ok=True)
    dropped: list[dict] = []
    for sfx in ("", "_stress"):
        for d in DATASETS:
            old = pd.read_csv(SRC / f"plans_{d}{sfx}.csv", low_memory=False)
            parts = sorted(rerun.glob(f"plans_{d}{sfx}_w[0-9].csv"))
            new = pd.concat([pd.read_csv(f, low_memory=False) for f in parts],
                            ignore_index=True)
            new = new[new.method.isin(BASELINES)]
            worlds = sorted(new.world.unique())
            assert worlds == [0, 1, 2, 3, 4], (d, sfx, worlds)
            assert set(new.method) == set(BASELINES), (d, sfx, set(new.method))
            # Same applicants in every world as the committed methods.  On
            # Linux the Adult stress black box rejects a slightly different set
            # (1-2 of 60 per world in 3 of 5 worlds); there every method is
            # restricted to the applicants both runs share, so tests stay paired.
            keep = old[~old.method.isin(BASELINES)]
            for w in worlds:
                ref = set(old[(old.world == w) & (old.method == "cac_r")].record)
                gots = [set(new[(new.world == w) & (new.method == m)].record) for m in BASELINES]
                assert all(g == gots[0] for g in gots), (d, sfx, w)
                if gots[0] != ref:
                    assert (d, sfx) in ALLOWED_MISMATCH, (d, sfx, w)
                    both = ref & gots[0]
                    dropped.append({"dataset": d, "variant": sfx or "orig", "world": int(w),
                                    "dropped_committed": sorted(int(r) for r in ref - both),
                                    "dropped_rerun": sorted(int(r) for r in gots[0] - both)})
                    keep = keep[(keep.world != w) | keep.record.isin(both)]
                    new = new[(new.world != w) | new.record.isin(both)]
            new = new.reindex(columns=old.columns)
            out = pd.concat([keep, new], ignore_index=True)
            out.to_csv(DST / f"plans_{d}{sfx}.csv", index=False)
            shutil.copy(SRC / f"worlds_{d}{sfx}.json", DST / f"worlds_{d}{sfx}.json")
            print(f"{d}{sfx}: kept {len(keep)} rows, {len(new)} rerun baseline rows")
    (DST / "applicants_dropped.json").write_text(json.dumps(dropped, indent=2))
    print("applicants dropped:", dropped)
    return 0


def merge_graph(rerun: Path, variant: str = "_graph", datasets=DATASETS) -> int:
    """Concatenate per-world runs (graph-error, or the strict HELOC rules) into one
    file per dataset; ``variant`` is the tag before ``_w<world>``."""
    import json  # noqa: PLC0415

    DST.mkdir(parents=True, exist_ok=True)
    for d in datasets:
        parts = sorted(rerun.glob(f"plans_{d}{variant}_w[0-9].csv"))
        plans = pd.concat([pd.read_csv(f, low_memory=False) for f in parts], ignore_index=True)
        assert sorted(plans.world.unique()) == [0, 1, 2, 3, 4], (d, sorted(plans.world.unique()))
        plans.to_csv(DST / f"plans_{d}{variant}.csv", index=False)
        info: dict = {}
        for f in sorted(rerun.glob(f"worlds_{d}{variant}_w[0-9].json")):
            info.update(json.loads(f.read_text()))
        (DST / f"worlds_{d}{variant}.json").write_text(json.dumps(info, indent=2))
        print(f"{d}{variant}: {len(plans)} plan rows")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--graph":
        raise SystemExit(merge_graph(Path(sys.argv[2])))
    if sys.argv[1] == "--strict":  # HELOC under CAC_HELOC_STRICT_RULES=true
        for v in ("_strict", "_strict_stress", "_strict_graph"):
            merge_graph(Path(sys.argv[2]), v, ("heloc",))
        raise SystemExit(0)
    raise SystemExit(main(Path(sys.argv[1])))
