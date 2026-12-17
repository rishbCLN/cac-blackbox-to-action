"""Experiment 09 — ground-truth evaluation in semi-synthetic twin worlds.

    python experiments/09_twin_worlds.py -d adult --worlds 0 1 2 3 4 -n 60
    python experiments/09_twin_worlds.py -d german --worlds 900 -n 10   # dev run

For each real dataset and world seed (see :mod:`src.scm.twin`):

* a truth SCM is fitted on the real training rows after perturbing the expert
  graph; training and test applicants are generated from it with stored noise;
* an XGBoost black box is trained on the generated training rows; a second
  ("shifted") box is trained on an independent generated sample with another seed;
* every method sees only the generated training rows, the black box and the
  expert graph.  CAC and MINT use one SCM fitted on the training rows; CAC-D uses
  one SCM whose graph adds the edges the data support; CAC-R uses a search
  ensemble of bootstrap SCMs;
* every plan is replayed through the *true* equations with the applicant's true
  noise.  A plan is truly usable when the black box accepts the true result and
  the actions are admissible (``U_true``).  An independent audit ensemble gives
  each plan a certificate (members where it works, Clopper--Pearson bound).

Outputs (under ``CONFIG.RESULTS_DIR / "twin"``): ``plans_<dataset>.csv``,
``applicants_<dataset>.csv``, ``worlds_<dataset>.json``, ``runs_<dataset>.csv``.
Resumable per (dataset, world).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CONFIG  # noqa: E402
from src.cost.cost_functions import get_cost_model  # noqa: E402
from src.data.preprocess import load_dataset  # noqa: E402
from src.methods.base import get_method  # noqa: E402
from src.methods.cac import CACMethod  # noqa: E402
from src.methods.mint import MINTMethod  # noqa: E402
from src.methods.prob_recourse import ProbRecourseMethod  # noqa: E402
from src.methods.robust import CACRobustMethod, SCMEnsemble, certify  # noqa: E402
from src.model.blackbox import BlackBoxModel  # noqa: E402
from src.scm.fcm import FCM  # noqa: E402
from src.scm.twin import build_twin, discover_edges, with_edges  # noqa: E402
from src.utils.logging import get_logger, setup_logging  # noqa: E402

LOGGER = get_logger("experiments.09_twin_worlds")

METHODS = ("random", "wachter", "dice", "mint", "cac", "cac_d", "cac_r", "prob")
TRAIN_CAP = 10_000
N_TEST = 4_000
M_SEARCH = 10
M_AUDIT = 20
DELTA = 0.1


def _out_dir() -> Path:
    path = CONFIG.RESULTS_DIR / "twin"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _auc(model: BlackBoxModel, X: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    return float(roc_auc_score(y, model.proba_positive(X)))


def _method(name: str, dataset: str, ctx: dict[str, Any], seed: int) -> Any:
    common = {"model": ctx["bb"], "random_state": seed}
    if name == "cac":
        m = CACMethod(dataset, fcm=ctx["fcm"], **common)
    elif name == "cac_d":
        m = CACMethod(dataset, fcm=ctx["fcm_d"], label="cac_d", **common)
    elif name == "cac_r":
        m = CACRobustMethod(dataset, fcm=ctx["fcm"], ensemble=ctx["ens_search"],
                            delta=DELTA, **common)
    elif name == "mint":
        m = MINTMethod(dataset, fcm=ctx["fcm"], **common)
    elif name == "prob":
        m = ProbRecourseMethod(dataset, fcm=ctx["fcm"], ensemble=ctx["ens_prob"],
                               threshold=1.0 - DELTA, **common)
    else:
        m = get_method(name, dataset, **common)
    m._train = (ctx["Xtr"], ctx["ytr"])  # the generated rows, never the real ones
    return m


def _world(dataset: str, seed: int, n_query: int, methods: list[str],
           X_real: np.ndarray, y_real: np.ndarray, stress: bool = False,
           graph: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    world = build_twin(dataset, X_real, y_real, seed, stress=stress, graph=graph)
    rng = np.random.default_rng(10_000 + seed)
    n_train = int(min(X_real.shape[0], TRAIN_CAP))
    Xtr, _, ytr = world.sample(n_train, rng)
    Xte, Ute, yte = world.sample(N_TEST, rng)
    Xsh, _, ysh = world.sample(n_train, rng)

    bb = BlackBoxModel("xgb", dataset=f"twin_{dataset}", n_jobs=1).fit(Xtr, ytr)
    bb_shift = BlackBoxModel("xgb", dataset=f"twin_{dataset}_shift", n_jobs=1,
                             random_state=seed + 7).fit(Xsh, ysh)
    auc, auc_shift = _auc(bb, Xte, yte), _auc(bb_shift, Xte, yte)

    expert = world.expert
    fcm = FCM(dataset, scm=expert).fit(Xtr)
    found = discover_edges(expert, Xtr, np.random.default_rng(20_000 + seed))
    fcm_d = FCM(dataset, scm=with_edges(expert, add=found)).fit(Xtr) if found else fcm
    ens_search = SCMEnsemble.build(dataset, Xtr, M_SEARCH, seed=30_000 + seed)
    ens_audit = SCMEnsemble.build(dataset, Xtr, M_AUDIT, seed=40_000 + seed)
    # Karimi et al.-style baseline: equation uncertainty on the expert graph only.
    ens_prob = (SCMEnsemble.build(dataset, Xtr, M_SEARCH, seed=50_000 + seed,
                                  discover=False) if "prob" in methods else None)

    added = set(world.added)
    removed = set(world.removed)
    info = {
        **world.describe(), "n_train": n_train, "auc": auc, "auc_shift": auc_shift,
        "pos_rate": float(ytr.mean()),
        "discovered": [f"{a}->{b}" for a, b in found],
        "discovered_true": int(sum(e in added for e in found)),
        "search_edge_freq": ens_search.edge_frequency(),
        "audit_edge_freq": ens_audit.edge_frequency(),
        "n_removed_true": len(removed),
        "setup_s": time.perf_counter() - t0,
    }
    LOGGER.info("world %s/%d ready in %.0fs: AUC %.3f (shift %.3f), +%s, found %s",
                dataset, seed, info["setup_s"], auc, auc_shift, info["added"],
                info["discovered"])

    query = np.flatnonzero(bb.predict(Xte) == 0)[:n_query]
    ctx = {"bb": bb, "fcm": fcm, "fcm_d": fcm_d, "ens_search": ens_search,
           "ens_prob": ens_prob, "Xtr": Xtr, "ytr": ytr}
    cost_model = get_cost_model(dataset)
    names = list(world.feature_names)
    snap = _method("random", dataset, ctx, seed).snap

    plans: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    # Thousands of tiny tree predictions: one thread each is ~5x faster than
    # letting OpenMP spin up a pool per call.  Datasets run as parallel processes.
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    limiter = threadpool_limits(limits=1)
    for name in methods:
        method = _method(name, dataset, ctx, seed)
        started = time.perf_counter()
        failed = 0
        for r in query:
            x = Xte[r]
            u = {k: float(v[r]) for k, v in Ute.items()}
            try:
                cfs = method.generate(x, y_target=1, k=CONFIG.N_COUNTERFACTUALS)
            except Exception as exc:  # noqa: BLE001 - a crash is a failure
                LOGGER.warning("%s/%d %s record %d: %s: %s", dataset, seed, name, r,
                               type(exc).__name__, exc)
                cfs, failed = [], failed + 1
            if not cfs:
                plans.append({"dataset": dataset, "world": seed, "method": name,
                              "record": int(r), "rank": -1})
                continue
            X_cf = np.asarray([cf.x_cf for cf in cfs], dtype=float)
            acted = np.asarray([[n in set(cf.changed_features) for n in names]
                                for cf in cfs], dtype=bool)
            actions = np.where(acted, X_cf, x)
            true_rows = world.replay(x, u, X_cf, acted)
            own_rows = snap(fcm.counterfactual(x, X_cf, acted))
            ok_true = bb.predict(snap(true_rows)) == 1
            ok_shift = bb_shift.predict(snap(true_rows)) == 1
            ok_own = bb.predict(own_rows) == 1
            succ, lower = certify(ens_audit, bb, x, X_cf, acted, snap=snap)
            g0 = float(world.outcome_proba(x.reshape(1, -1))[0])
            g1 = world.outcome_proba(true_rows)
            batch = cost_model.batch(np.repeat(x.reshape(1, -1), len(cfs), 0), actions)
            for i, cf in enumerate(cfs):
                actionable = bool(batch["feasible"][i]
                                  and batch["n_changed"][i] <= cost_model.max_actions
                                  and batch["normalised"][i] <= 1.0)
                plans.append({
                    "dataset": dataset, "world": seed, "method": name,
                    "record": int(r), "rank": i,
                    "valid": bool(cf.valid), "actionable": actionable,
                    "n_actions": int(acted[i].sum()),
                    "cost": float(batch["normalised"][i]),
                    "R_own": bool(ok_own[i]), "R_true": bool(ok_true[i]),
                    "R_shift": bool(ok_shift[i]),
                    "cert_k": int(succ[i]), "cert_m": len(ens_audit),
                    "cert_lower": float(lower[i]),
                    "true_gain": float(g1[i] - g0),
                    "n_queries": int(cf.n_queries),
                    "touches_added_edge": bool(any(
                        acted[i][names.index(a)] for a, _ in added)),
                })
        wall = time.perf_counter() - started
        runs.append({"dataset": dataset, "world": seed, "method": name,
                     "n_records": int(query.size), "n_failed": failed,
                     "wall_s": wall})
        LOGGER.info("%s/%d %s: %d records in %.0fs", dataset, seed, name,
                    query.size, wall)
    limiter.restore_original_limits()
    return {"plans": plans, "runs": runs, "info": info}


def _applicants(plans: pd.DataFrame) -> pd.DataFrame:
    p = plans.copy()
    for col in ("valid", "actionable", "R_own", "R_true", "R_shift"):
        p[col] = p[col].fillna(False).astype(bool)
    p["V"] = p["valid"]
    p["U_own"] = p["R_own"] & p["actionable"]
    p["U_true"] = p["R_true"] & p["actionable"]
    p["U_shift"] = p["R_shift"] & p["actionable"]
    p["promised"] = p["valid"] & p["actionable"]
    g = p.groupby(["dataset", "world", "method", "record"], sort=False)
    out = g[["V", "promised", "U_own", "U_true", "U_shift"]].any().reset_index()
    # The plan an applicant would follow first: the top-ranked promised plan.
    first = (p[p["promised"]].sort_values("rank")
             .groupby(["dataset", "world", "method", "record"]).head(1))
    first = first.set_index(["dataset", "world", "method", "record"])
    key = out.set_index(["dataset", "world", "method", "record"]).index
    out["first_true"] = first["U_true"].reindex(key).fillna(False).astype(bool).to_numpy()
    out["first_cost"] = first["cost"].reindex(key).to_numpy()
    out["first_cert"] = first["cert_lower"].reindex(key).to_numpy()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-d", "--datasets", nargs="+", default=["adult", "german", "heloc"])
    parser.add_argument("--worlds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("-n", "--n-query", type=int, default=60)
    parser.add_argument("-m", "--methods", nargs="+", default=list(METHODS),
                        choices=list(METHODS))
    parser.add_argument("--tag", default="", help="suffix for output files")
    parser.add_argument("--stress", action="store_true",
                        help="stress worlds: random added edges, polynomial truth "
                             "equations, one hidden confounder")
    parser.add_argument("--graph", action="store_true",
                        help="graph-error worlds (exploratory): random added edges "
                             "with a fixed effect and reversed expert edges")
    args = parser.parse_args(argv)
    setup_logging("09_twin_worlds")
    out = _out_dir()

    for dataset in args.datasets:
        bundle = load_dataset(dataset)
        X_real, y_real = bundle.X_train, bundle.y_train
        suffix = f"{dataset}{args.tag}"
        plans_path = out / f"plans_{suffix}.csv"
        runs_path = out / f"runs_{suffix}.csv"
        info_path = out / f"worlds_{suffix}.json"
        plans = pd.read_csv(plans_path) if plans_path.exists() else pd.DataFrame()
        runs = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame()
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        for seed in args.worlds:
            if str(seed) in info:
                LOGGER.info("%s/%d already done, skipping", dataset, seed)
                continue
            res = _world(dataset, seed, args.n_query, list(args.methods),
                         X_real, y_real, stress=args.stress, graph=args.graph)
            plans = pd.concat([plans, pd.DataFrame(res["plans"])], ignore_index=True)
            runs = pd.concat([runs, pd.DataFrame(res["runs"])], ignore_index=True)
            info[str(seed)] = res["info"]
            plans.to_csv(plans_path, index=False)
            runs.to_csv(runs_path, index=False)
            info_path.write_text(json.dumps(info, indent=2, default=str))
        if not plans.empty:
            app = _applicants(plans)
            app.to_csv(out / f"applicants_{suffix}.csv", index=False)
            summary = (app.groupby(["dataset", "method"], sort=False)
                       [["V", "promised", "U_own", "U_true", "U_shift"]].mean())
            LOGGER.info("%s summary:\n%s", dataset, summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
