"""Experiment 12 — exploratory analyses added after the pre-registered study.

Not pre-registered.  Nothing here changes a pre-registered result: every output
goes to ``CONFIG.RESULTS_DIR / "exploratory"`` and the worlds, seeds and
applicants are exactly those of experiment 09.

E1, a PROBE-style baseline (:mod:`src.methods.probe`)::

    python experiments/12_exploratory.py select-lambda          # once, first
    python experiments/12_exploratory.py real                   # real data, seed 42
    python experiments/12_exploratory.py twin  -d german --stress    # stress worlds

E2, ensemble size and delta (original twin worlds; also runs E1 there)::

    python experiments/12_exploratory.py twin  -d german

``select-lambda`` picks ``lambda_IR`` from {1, 5, 10} on rejected *training*
applicants of the real data only: the smallest value whose top plans meet the
target invalidation rate on average, else the one with the lowest rate.

On the original worlds the same methods as experiment 09 are re-run (they are
deterministic, so the builder checks that their outcomes reproduce the stored
ones), together with PROBE-style and CAC-R at several (M, delta).  The search
pool is one 20-member bootstrap ensemble built exactly as in experiment 09, so
its first 10 members *are* the pre-registered search ensemble; M = 5, 10, 20 use
its first M members.  The audit pool has 40 members, built the same way, so its
first 20 *are* the pre-registered audit ensemble; certificates for M' = 10, 20,
40 use its first M' members.  Every plan stores the outcome in each audit member.
Resumable per (dataset, world).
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
from src.methods.probe import ProbeMethod  # noqa: E402
from src.methods.robust import CACRobustMethod, SCMEnsemble  # noqa: E402
from src.model.blackbox import BlackBoxModel, load_blackbox  # noqa: E402
from src.scm.fcm import FCM  # noqa: E402
from src.scm.twin import build_twin, discover_edges, with_edges  # noqa: E402
from src.utils.logging import get_logger, setup_logging  # noqa: E402

LOGGER = get_logger("experiments.12_exploratory")

_spec = importlib.util.spec_from_file_location("exp09", ROOT / "experiments" / "09_twin_worlds.py")
exp09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp09)

LAMBDAS = (1.0, 5.0, 10.0)
N_SELECT = 20
#: (M, delta) grid for CAC-R.  (10, 0.1) is the pre-registered setting.
GRID = ((5, 0.1), (10, 0.0), (10, 0.1), (10, 0.2), (20, 0.1))
SEARCH_POOL = 20
AUDIT_POOL = 40
BASE = ("random", "wachter", "dice", "mint", "cac", "cac_d")


def out_dir() -> Path:
    path = CONFIG.RESULTS_DIR / "exploratory"
    path.mkdir(parents=True, exist_ok=True)
    return path


def lambda_path() -> Path:
    return out_dir() / "probe_lambda.json"


def chosen_lambda(dataset: str) -> float:
    return float(json.loads(lambda_path().read_text())[dataset]["lambda_ir"])


def cr_label(M: int, delta: float) -> str:
    return f"cac_r_M{M}_d{delta:g}"


def subset(ens: SCMEnsemble, m: int) -> SCMEnsemble:
    return SCMEnsemble(ens.dataset, ens.members[:m], ens.edges[:m])


def audit_bits(ens: SCMEnsemble, model: Any, x: np.ndarray, X_cf: np.ndarray,
               acted: np.ndarray, snap: Any) -> np.ndarray:
    """``(m, M')`` 0/1: does plan i work in audit member j."""
    rows = ens.replay(x, X_cf, acted)
    M, m, d = rows.shape
    p = model.proba_positive(snap(rows.reshape(M * m, d)))
    return (p >= CONFIG.DECISION_THRESHOLD).reshape(M, m).T.astype(int)


# --------------------------------------------------------------- lambda
def select_lambda(datasets: list[str]) -> None:
    """Pick lambda_IR per dataset on rejected training applicants (real data)."""
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    path = lambda_path()
    done = json.loads(path.read_text()) if path.exists() else {}
    with threadpool_limits(limits=1):
        for dataset in datasets:
            if dataset in done:
                continue
            bundle = load_dataset(dataset)
            model = load_blackbox(dataset, CONFIG.BLACKBOX_TYPE)
            rejected = np.flatnonzero(model.predict(bundle.X_train) == 0)[:N_SELECT]
            rates = {}
            for lam in LAMBDAS:
                method = ProbeMethod(dataset, model=model, lambda_ir=lam)
                per = []
                for r in rejected:
                    cfs = method.generate(bundle.X_train[r], y_target=1,
                                          k=CONFIG.N_COUNTERFACTUALS)
                    if cfs:
                        per.append(float(method.invalidation_rate(
                            np.asarray(cfs[0].x_cf).reshape(1, -1))[0]))
                    else:
                        per.append(1.0)
                rates[lam] = float(np.mean(per))
                LOGGER.info("%s: lambda_IR=%g, mean invalidation of top plan %.3f",
                            dataset, lam, rates[lam])
            ok = [lam for lam in LAMBDAS if rates[lam] <= ProbeMethod.TARGET_RATE]
            pick = min(ok) if ok else min(LAMBDAS, key=lambda lam: rates[lam])
            done[dataset] = {"lambda_ir": pick, "rates": {str(k): v for k, v in rates.items()},
                             "n_applicants": int(rejected.size)}
            path.write_text(json.dumps(done, indent=2))
            LOGGER.info("%s: chose lambda_IR=%g", dataset, pick)


# ------------------------------------------------------------ real data
def real(datasets: list[str]) -> None:
    """PROBE-style on the real seed-42 applicants, audited like Table 3."""
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    from src.evaluation import feasibility, faithfulness, metrics  # noqa: PLC0415

    heads, runs = [], []
    for dataset in datasets:
        path = out_dir() / f"real_probe_{dataset}.csv"
        if path.exists():
            heads.append(pd.read_csv(path))
            continue
        bundle = load_dataset(dataset)
        model = load_blackbox(dataset, CONFIG.BLACKBOX_TYPE)
        evaluator = metrics.Evaluator.build(dataset, bundle=bundle, model=model)
        records = metrics.query_instances(dataset, model=model, bundle=bundle, n=None,
                                          y_target=1)
        method = ProbeMethod(dataset, model=model, lambda_ir=chosen_lambda(dataset))
        results, failed = {}, 0
        started = time.perf_counter()
        with threadpool_limits(limits=1):
            for i, record in enumerate(records):
                try:
                    results[int(record)] = method.generate(bundle.X_test[record], y_target=1,
                                                           k=CONFIG.N_COUNTERFACTUALS)
                except Exception as exc:  # noqa: BLE001 - a crash is a failure
                    LOGGER.warning("%s/probe record %d: %s", dataset, int(record), exc)
                    results[int(record)], failed = [], failed + 1
                if (i + 1) % 50 == 0:
                    LOGGER.info("%s/probe: %d/%d records, %.0fs", dataset, i + 1,
                                records.size, time.perf_counter() - started)
        frame = evaluator.table(results, method="probe")
        faith = faithfulness.assess(evaluator, results, method="probe")
        feas = feasibility.assess(evaluator, results, method="probe")
        head = feasibility.headline(frame, faith, feas)
        head["n_failed"] = failed
        head["wall_s"] = time.perf_counter() - started
        head["lambda_ir"] = method.lambda_ir
        head.to_csv(path, index=False)
        heads.append(head)
        LOGGER.info("%s/probe headline:\n%s", dataset, head.to_string(index=False))
    if heads:
        pd.concat(heads, ignore_index=True).to_csv(out_dir() / "real_probe.csv", index=False)


# ---------------------------------------------------------- twin worlds
def _world(dataset: str, seed: int, n_query: int, stress: bool,
           X_real: np.ndarray, y_real: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    world = build_twin(dataset, X_real, y_real, seed, stress=stress)
    rng = np.random.default_rng(10_000 + seed)
    n_train = int(min(X_real.shape[0], exp09.TRAIN_CAP))
    Xtr, _, ytr = world.sample(n_train, rng)
    Xte, Ute, yte = world.sample(exp09.N_TEST, rng)
    Xsh, _, ysh = world.sample(n_train, rng)
    bb = BlackBoxModel("xgb", dataset=f"twin_{dataset}", n_jobs=1).fit(Xtr, ytr)
    bb_shift = BlackBoxModel("xgb", dataset=f"twin_{dataset}_shift", n_jobs=1,
                             random_state=seed + 7).fit(Xsh, ysh)
    expert = world.expert
    fcm = FCM(dataset, scm=expert).fit(Xtr)
    ctx: dict[str, Any] = {"bb": bb, "fcm": fcm, "Xtr": Xtr, "ytr": ytr}
    if stress:
        methods = ["probe"]
        audit = SCMEnsemble.build(dataset, Xtr, exp09.M_AUDIT, seed=40_000 + seed)
    else:
        found = discover_edges(expert, Xtr, np.random.default_rng(20_000 + seed))
        ctx["fcm_d"] = FCM(dataset, scm=with_edges(expert, add=found)).fit(Xtr) \
            if found else fcm
        pool = SCMEnsemble.build(dataset, Xtr, SEARCH_POOL, seed=30_000 + seed)
        audit = SCMEnsemble.build(dataset, Xtr, AUDIT_POOL, seed=40_000 + seed)
        methods = [*BASE, "probe", *[cr_label(M, dl) for M, dl in GRID]]
    LOGGER.info("world %s/%d%s ready in %.0fs", dataset, seed, " (stress)" if stress else "",
                time.perf_counter() - t0)

    query = np.flatnonzero(bb.predict(Xte) == 0)[:n_query]
    cost_model = get_cost_model(dataset)
    names = list(world.feature_names)
    snap = exp09._method("random", dataset, ctx, seed).snap
    added = set(world.added)
    plans: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for name in methods:
        if name == "probe":
            method = ProbeMethod(dataset, model=bb, random_state=seed,
                                 lambda_ir=chosen_lambda(dataset))
            method._train = (Xtr, ytr)
        elif name.startswith("cac_r_"):
            M, dl = next((M, dl) for M, dl in GRID if cr_label(M, dl) == name)
            method = CACRobustMethod(dataset, fcm=fcm, ensemble=subset(pool, M), delta=dl,
                                     model=bb, random_state=seed)
            method._train = (Xtr, ytr)
        else:
            method = exp09._method(name, dataset, ctx, seed)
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
            ok_own = bb.predict(own_rows) == 1
            bits = audit_bits(audit, bb, x, X_cf, acted, snap)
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
                    "audit_bits": "".join(map(str, bits[i])),
                    "n_queries": int(cf.n_queries),
                    "touches_added_edge": bool(any(
                        acted[i][names.index(a)] for a, _ in added)),
                })
        wall = time.perf_counter() - started
        runs.append({"dataset": dataset, "world": seed, "method": name,
                     "n_records": int(query.size), "n_failed": failed, "wall_s": wall})
        LOGGER.info("%s/%d %s: %d records in %.0fs", dataset, seed, name, query.size, wall)
    return {"plans": plans, "runs": runs,
            "info": {"setup_and_run_s": time.perf_counter() - t0, "n_query": int(query.size)}}


def twin(datasets: list[str], worlds: list[int], n_query: int, stress: bool) -> None:
    from threadpoolctl import threadpool_limits  # noqa: PLC0415

    tag = "_stress" if stress else ""
    for dataset in datasets:
        bundle = load_dataset(dataset)
        plans_path = out_dir() / f"twin_plans_{dataset}{tag}.csv"
        runs_path = out_dir() / f"twin_runs_{dataset}{tag}.csv"
        info_path = out_dir() / f"twin_worlds_{dataset}{tag}.json"
        plans = pd.read_csv(plans_path, dtype={"audit_bits": str}) \
            if plans_path.exists() else pd.DataFrame()
        runs = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame()
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        for seed in worlds:
            if str(seed) in info:
                LOGGER.info("%s/%d%s already done, skipping", dataset, seed, tag)
                continue
            with threadpool_limits(limits=1):
                res = _world(dataset, seed, n_query, stress, bundle.X_train, bundle.y_train)
            plans = pd.concat([plans, pd.DataFrame(res["plans"])], ignore_index=True)
            runs = pd.concat([runs, pd.DataFrame(res["runs"])], ignore_index=True)
            info[str(seed)] = res["info"]
            plans.to_csv(plans_path, index=False)
            runs.to_csv(runs_path, index=False)
            info_path.write_text(json.dumps(info, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("select-lambda", "real", "twin"))
    parser.add_argument("-d", "--datasets", nargs="+")
    parser.add_argument("--worlds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("-n", "--n-query", type=int, default=60)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args(argv)
    setup_logging("12_exploratory")
    if args.mode == "select-lambda":
        select_lambda(args.datasets or ["adult", "german", "heloc", "diabetes"])
    elif args.mode == "real":
        real(args.datasets or ["adult", "german", "heloc", "diabetes"])
    else:
        twin(args.datasets or ["adult", "german", "heloc"], args.worlds, args.n_query,
             args.stress)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
