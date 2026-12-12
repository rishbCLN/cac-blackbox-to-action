"""Experiment 11 (exploratory) — certificates for real-data plans, and CAC-R on HELOC.

    python experiments/11_real_certificates.py
    python experiments/11_real_certificates.py --cacr heloc -n 500

Not pre-registered; reported as descriptive.

1. Every saved seed-42 plan of experiment 02 gets the twin-world certificate: an
   audit ensemble of 20 bootstrap SCMs (expert graph plus data-supported edges),
   fitted on the real training split. We record how many members the plan works
   in, and the Clopper--Pearson bound.
2. CAC-R (search ensemble of 10, delta = 0.1) is run on the same real
   applicants, scored like experiment 02 (own-SCM replay and action rules), and
   certified with the same audit ensemble.

Outputs under ``CONFIG.RESULTS_DIR / "real_cert"``: ``plans.csv`` and ``summary.csv``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CONFIG, DATASETS  # noqa: E402
from src.cost.cost_functions import get_cost_model  # noqa: E402
from src.data.preprocess import load_dataset  # noqa: E402
from src.methods.base import get_method  # noqa: E402
from src.methods.robust import CACRobustMethod, SCMEnsemble, certify  # noqa: E402
from src.model.blackbox import load_blackbox  # noqa: E402
from src.scm.fcm import get_fcm  # noqa: E402
from src.utils.io import load_joblib  # noqa: E402
from src.utils.logging import get_logger, setup_logging  # noqa: E402

LOGGER = get_logger("experiments.11_real_certificates")
M_AUDIT, M_SEARCH, DELTA = 20, 10, 0.1


def _rows(dataset: str, method: str, record: int, cfs, ctx) -> list[dict]:
    if not cfs:
        return [{"dataset": dataset, "method": method, "record": record, "rank": -1}]
    names = ctx["names"]
    x = np.asarray(cfs[0].x_original, dtype=float)
    X_cf = np.asarray([cf.x_cf for cf in cfs], dtype=float)
    acted = np.asarray([[n in set(cf.changed_features) for n in names] for cf in cfs])
    actions = np.where(acted, X_cf, x)
    own = ctx["snap"](ctx["fcm"].counterfactual(x, X_cf, acted))
    R = ctx["bb"].predict(own) == 1
    succ, lower = certify(ctx["audit"], ctx["bb"], x, X_cf, acted, snap=ctx["snap"])
    cm = ctx["cost"]
    batch = cm.batch(np.repeat(x.reshape(1, -1), len(cfs), 0), actions)
    out = []
    for i, cf in enumerate(cfs):
        A = bool(batch["feasible"][i] and batch["n_changed"][i] <= cm.max_actions
                 and batch["normalised"][i] <= 1.0)
        out.append({"dataset": dataset, "method": method, "record": record, "rank": i,
                    "valid": bool(cf.valid), "R": bool(R[i]), "A": A,
                    "usable": bool(R[i] and A), "cost": float(batch["normalised"][i]),
                    "cert_k": int(succ[i]), "cert_lower": float(lower[i])})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-d", "--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--cacr", nargs="*", default=["heloc"])
    parser.add_argument("-n", type=int, default=None)
    args = parser.parse_args(argv)
    setup_logging("11_real_certificates")
    out_dir = CONFIG.RESULTS_DIR / "real_cert"
    out_dir.mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    rows: list[dict] = []
    for dataset in args.datasets:
        bundle = load_dataset(dataset)
        bb = load_blackbox(dataset, CONFIG.BLACKBOX_TYPE)
        audit = SCMEnsemble.build(dataset, bundle.X_train, M_AUDIT, seed=40_042)
        helper = get_method("random", dataset, model=bb)
        ctx = {"names": list(bundle.feature_names), "fcm": get_fcm(dataset), "bb": bb,
               "audit": audit, "snap": helper.snap, "cost": get_cost_model(dataset)}
        plans = load_joblib(CONFIG.RESULTS_DIR / f"counterfactuals_{dataset}.joblib")
        limiter = threadpool_limits(limits=1)
        for method, per_record in plans.items():
            for record, cfs in per_record.items():
                rows.extend(_rows(dataset, method, int(record), cfs, ctx))
            LOGGER.info("%s/%s certified (%d applicants)", dataset, method, len(per_record))
        if dataset in (args.cacr or []):
            ens = SCMEnsemble.build(dataset, bundle.X_train, M_SEARCH, seed=30_042)
            cacr = CACRobustMethod(dataset, model=bb, fcm=ctx["fcm"], ensemble=ens,
                                   delta=DELTA)
            records = sorted(int(r) for r in plans["cac"])
            if args.n:
                records = records[: args.n]
            started = time.perf_counter()
            for record in records:
                x = bundle.X_test[record]
                try:
                    cfs = cacr.generate(x, y_target=1, k=CONFIG.N_COUNTERFACTUALS)
                except Exception as exc:  # noqa: BLE001 - a crash is a failure
                    LOGGER.warning("cac_r record %d: %s", record, exc)
                    cfs = []
                rows.extend(_rows(dataset, "cac_r", record, cfs, ctx))
            LOGGER.info("%s/cac_r: %d applicants in %.0fs", dataset, len(records),
                        time.perf_counter() - started)
        limiter.restore_original_limits()
        pd.DataFrame(rows).to_csv(out_dir / "plans.csv", index=False)

    p = pd.DataFrame(rows)
    for c in ("valid", "R", "A", "usable"):
        p[c] = p[c].astype("boolean").fillna(False).astype(bool)
    p["full"] = p.usable & (p.cert_k == M_AUDIT)
    p["half"] = p.usable & (p.cert_k >= 0.8 * M_AUDIT)
    g = p.groupby(["dataset", "method", "record"])
    app = g[["usable", "full", "half"]].any().reset_index()
    best = p[p.usable].groupby(["dataset", "method", "record"]).cert_lower.max()
    app = app.merge(best.rename("best_bound").reset_index(), how="left",
                    on=["dataset", "method", "record"])
    summary = app.groupby(["dataset", "method"], sort=False).agg(
        n=("record", "size"), usable=("usable", "mean"), certified_full=("full", "mean"),
        certified_80=("half", "mean"), best_bound=("best_bound", "mean")).reset_index()
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
