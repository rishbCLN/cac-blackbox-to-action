"""Experiment 13 — reviewer checks on the twin worlds (exploratory).

    python experiments/13_review_checks.py -d heloc --world 0
    python experiments/13_review_checks.py -d heloc --world 0 --stress

Not pre-registered.  Nothing here changes a pre-registered result: outputs go
to ``CONFIG.RESULTS_DIR / "review"``, one file per (dataset, world), and the
worlds, seeds, black boxes, ensembles and applicants are exactly those of
experiment 09, so the methods it re-runs reproduce the stored plans (the
builder checks this).

For every plan it stores, beyond experiment 09's columns:

* ``p_own``: the black box's continuous score of the replayed record under the
  single expert-graph SCM (the method-side ``R`` is ``p_own >= tau``);
* ``audit_bits``: does the plan work in each of the 20 audit members (their sum
  is experiment 09's ``cert_k``);
* ``search_bits``: the same for the 10 search members CAC-R searched with;
* ``eq_bits``: the same for a 20-member equation-only audit ensemble (bootstrap
  equations on the expert graph, no added edges; a fresh seed).

Methods: the seven pre-registered twin-world methods, Prob., and the margin
variants ``mint_m05``, ``mint_m10`` and ``prob_m05`` (every approval check at
``tau + margin``).  Stress worlds run MINT-style, Prob. and their 0.05 variants.
"""

from __future__ import annotations

import argparse
import importlib.util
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
from src.methods.mint import MINTMethod  # noqa: E402
from src.methods.prob_recourse import ProbRecourseMethod  # noqa: E402
from src.methods.robust import SCMEnsemble  # noqa: E402
from src.model.blackbox import BlackBoxModel  # noqa: E402
from src.scm.fcm import FCM  # noqa: E402
from src.scm.twin import build_twin, discover_edges, with_edges  # noqa: E402
from src.utils.logging import get_logger, setup_logging  # noqa: E402

LOGGER = get_logger("experiments.13_review_checks")

_spec = importlib.util.spec_from_file_location("exp09", ROOT / "experiments" / "09_twin_worlds.py")
exp09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp09)

ORIGINAL = ("random", "wachter", "dice", "mint", "cac", "cac_d", "cac_r", "prob",
            "mint_m05", "mint_m10", "prob_m05")
STRESS = ("mint", "prob", "mint_m05", "prob_m05")
MARGINS = {"mint_m05": ("mint", 0.05), "mint_m10": ("mint", 0.10),
           "prob_m05": ("prob", 0.05)}
M_EQ = 20


def out_dir() -> Path:
    path = CONFIG.RESULTS_DIR / "review"
    path.mkdir(parents=True, exist_ok=True)
    return path


def bits(ens: SCMEnsemble, model: Any, x: np.ndarray, X_cf: np.ndarray,
         acted: np.ndarray, snap: Any) -> np.ndarray:
    """``(m, M)`` 0/1: does plan i work in member j."""
    rows = ens.replay(x, X_cf, acted)
    M, m, d = rows.shape
    p = model.proba_positive(snap(rows.reshape(M * m, d)))
    return (p >= CONFIG.DECISION_THRESHOLD).reshape(M, m).T.astype(int)


def _method(name: str, dataset: str, ctx: dict[str, Any], seed: int) -> Any:
    if name not in MARGINS:
        return exp09._method(name, dataset, ctx, seed)
    base, margin = MARGINS[name]
    common = {"model": ctx["bb"], "random_state": seed, "label": name, "margin": margin}
    if base == "mint":
        m = MINTMethod(dataset, fcm=ctx["fcm"], **common)
    else:
        m = ProbRecourseMethod(dataset, fcm=ctx["fcm"], ensemble=ctx["ens_prob"],
                               threshold=1.0 - exp09.DELTA, **common)
    m._train = (ctx["Xtr"], ctx["ytr"])
    return m


def run_world(dataset: str, seed: int, n_query: int, stress: bool,
              X_real: np.ndarray, y_real: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    world = build_twin(dataset, X_real, y_real, seed, stress=stress)
    rng = np.random.default_rng(10_000 + seed)
    n_train = int(min(X_real.shape[0], exp09.TRAIN_CAP))
    Xtr, _, ytr = world.sample(n_train, rng)
    Xte, Ute, _ = world.sample(exp09.N_TEST, rng)
    Xsh, _, ysh = world.sample(n_train, rng)
    bb = BlackBoxModel("xgb", dataset=f"twin_{dataset}", n_jobs=1).fit(Xtr, ytr)
    bb_shift = BlackBoxModel("xgb", dataset=f"twin_{dataset}_shift", n_jobs=1,
                             random_state=seed + 7).fit(Xsh, ysh)
    expert = world.expert
    fcm = FCM(dataset, scm=expert).fit(Xtr)
    found = discover_edges(expert, Xtr, np.random.default_rng(20_000 + seed))
    fcm_d = FCM(dataset, scm=with_edges(expert, add=found)).fit(Xtr) if found else fcm
    ens_search = SCMEnsemble.build(dataset, Xtr, exp09.M_SEARCH, seed=30_000 + seed)
    ens_audit = SCMEnsemble.build(dataset, Xtr, exp09.M_AUDIT, seed=40_000 + seed)
    ens_prob = SCMEnsemble.build(dataset, Xtr, exp09.M_SEARCH, seed=50_000 + seed,
                                 discover=False)
    ens_eq = SCMEnsemble.build(dataset, Xtr, M_EQ, seed=60_000 + seed, discover=False)
    ctx = {"bb": bb, "fcm": fcm, "fcm_d": fcm_d, "ens_search": ens_search,
           "ens_prob": ens_prob, "Xtr": Xtr, "ytr": ytr}
    LOGGER.info("world %s/%d%s ready in %.0fs", dataset, seed, " (stress)" if stress else "",
                time.perf_counter() - t0)

    query = np.flatnonzero(bb.predict(Xte) == 0)[:n_query]
    cost_model = get_cost_model(dataset)
    names = list(world.feature_names)
    snap = exp09._method("random", dataset, ctx, seed).snap
    plans: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for name in (STRESS if stress else ORIGINAL):
        method = _method(name, dataset, ctx, seed)
        started = time.perf_counter()
        failed = 0
        for r in query:
            x = Xte[r]
            u = {k: float(v[r]) for k, v in Ute.items()}
            try:
                cfs = method.generate(x, y_target=1, k=CONFIG.N_COUNTERFACTUALS)
            except Exception as exc:  # noqa: BLE001 - a crash is a failure
                LOGGER.warning("%s/%d %s record %d: %s", dataset, seed, name, r, exc)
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
            p_own = bb.proba_positive(own_rows)
            ok_own = bb.predict(own_rows) == 1
            b_audit = bits(ens_audit, bb, x, X_cf, acted, snap)
            b_search = bits(ens_search, bb, x, X_cf, acted, snap)
            b_eq = bits(ens_eq, bb, x, X_cf, acted, snap)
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
                    "R_shift": bool(ok_shift[i]), "p_own": float(p_own[i]),
                    "audit_bits": "".join(map(str, b_audit[i])),
                    "search_bits": "".join(map(str, b_search[i])),
                    "eq_bits": "".join(map(str, b_eq[i])),
                    "true_gain": float(g1[i] - g0),
                    "n_queries": int(cf.n_queries),
                })
        wall = time.perf_counter() - started
        runs.append({"dataset": dataset, "world": seed, "method": name,
                     "n_records": int(query.size), "n_failed": failed, "wall_s": wall})
        LOGGER.info("%s/%d %s: %d records in %.0fs", dataset, seed, name, query.size, wall)
    return {"plans": plans, "runs": runs}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-d", "--dataset", required=True)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("-n", "--n-query", type=int, default=60)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args(argv)
    setup_logging("13_review_checks")
    tag = "_stress" if args.stress else ""
    path = out_dir() / f"plans_{args.dataset}{tag}_w{args.world}.csv"
    if path.exists():
        LOGGER.info("%s exists, skipping", path.name)
        return 0
    bundle = load_dataset(args.dataset)
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    with threadpool_limits(limits=1):
        res = run_world(args.dataset, args.world, args.n_query, args.stress,
                        bundle.X_train, bundle.y_train)
    pd.DataFrame(res["runs"]).to_csv(
        out_dir() / f"runs_{args.dataset}{tag}_w{args.world}.csv", index=False)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(res["plans"]).to_csv(tmp, index=False)
    tmp.replace(path)
    (out_dir() / f"done_{args.dataset}{tag}_w{args.world}.json").write_text(
        json.dumps({"n_plans": len(res["plans"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
