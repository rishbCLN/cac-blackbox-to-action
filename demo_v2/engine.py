"""Live engine for demo v2: the real black box, the real SCM, the real cost model.

Nothing here is precomputed text. Every number the page shows comes from one of:
  * ``model.predict_proba``      -- what the bank's model says
  * ``fcm.repair``               -- what the world does after you act
  * ``cost_model.breakdown``     -- whether a person could actually do it
"""

from __future__ import annotations

import json
import math
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CONFIG  # noqa: E402
from src.cost.cost_functions import get_cost_model  # noqa: E402
from src.data.preprocess import load_dataset  # noqa: E402
from src.methods.base import get_method  # noqa: E402
from src.model.blackbox import load_blackbox  # noqa: E402
from src.scm.define_scm import get_scm  # noqa: E402
from src.scm.fcm import get_fcm  # noqa: E402
from src.methods.robust import CACRobustMethod, SCMEnsemble, certify  # noqa: E402

from demo_v2.labels import DATASETS, label_for, level_label  # noqa: E402

THRESHOLD = float(CONFIG.DECISION_THRESHOLD)
TOL = float(CONFIG.CAUSAL_TOLERANCE)
ATOL = 1e-8
METHODS = ("wachter", "dice", "oracle", "cac", "cac_r")
STORED = CONFIG.RESULTS_DIR
CACHE = Path(__file__).resolve().parent / "cache"
TWIN = CONFIG.RESULTS_DIR / "twin"
#: Same ensembles as the paper's real-data certificate study (experiment 11).
AUDIT_MEMBERS, AUDIT_SEED = 20, 40_042
SEARCH_MEMBERS, SEARCH_SEED, DELTA = 10, 30_042, 0.1


def _f(v: float) -> float:
    return float(round(float(v), 6))


class Engine:
    """Everything one dataset needs, loaded once."""

    def __init__(self, ds: str) -> None:
        self.ds = ds
        self.bundle = load_dataset(ds)
        self.model = load_blackbox(ds, CONFIG.BLACKBOX_TYPE)
        self.spec = self.bundle.spec
        self.cost = get_cost_model(ds)
        self.scm = get_scm(ds)
        self.fcm = get_fcm(ds)
        self.names: list[str] = list(self.bundle.feature_names)
        self.idx = {n: j for j, n in enumerate(self.names)}
        self.bounds = np.asarray(self.cost.bounds, dtype=float)
        self.span = np.maximum(self.bounds[:, 1] - self.bounds[:, 0], 1e-12)
        self.admissible = np.asarray(self.cost.admissible, dtype=bool)
        feats = set(self.names)
        self.edges = [(a, b) for a, b in self.scm.edges() if a in feats and b in feats]
        self.children: dict[str, list[str]] = {n: [] for n in self.names}
        for a, b in self.edges:
            self.children[a].append(b)
        self._methods: dict[str, Any] = {}
        self._stored: dict[str, Any] | None = None
        self._ens: dict[str, SCMEnsemble] = {}
        self._cacr: dict[int, list[Any]] | None = None
        self._lock = threading.Lock()
        self._elock = threading.Lock()

    # ------------------------------------------------------------------ basics
    def p(self, x: np.ndarray) -> float:
        return float(self.model.predict_proba(np.asarray(x, float).reshape(1, -1))[0, 1])

    def row(self, record: int) -> np.ndarray:
        return np.asarray(self.bundle.X_test[int(record)], dtype=float).ravel()

    def clip(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(x, float).ravel(), self.bounds[:, 0], self.bounds[:, 1])
        for j, n in enumerate(self.names):
            f = self.spec.get(n)
            if f.levels or f.integer or f.is_discrete:
                x[j] = round(x[j])
        return x

    def world(self, base: np.ndarray, edit: np.ndarray) -> np.ndarray:
        """What actually happens when the person makes the edits in ``edit``."""
        return np.asarray(self.fcm.repair(base.reshape(1, -1), edit.reshape(1, -1)),
                          dtype=float).ravel()

    def depths(self, acted: list[str], moved: list[str]) -> dict[str, int]:
        """Hop distance from the nearest action, along the causal graph."""
        moved_set = set(moved)
        d: dict[str, int] = {a: 0 for a in acted}
        q = deque(acted)
        while q:
            u = q.popleft()
            for v in self.children[u]:
                if v in d:
                    continue
                d[v] = d[u] + 1
                q.append(v)
        return {k: v for k, v in d.items() if k in moved_set}

    def path_edges(self, acted: list[str], moved: list[str]) -> list[list[str]]:
        """Graph edges the ripple actually travelled (both ends moved/acted)."""
        live = set(acted) | set(moved)
        return [[a, b] for a, b in self.edges if a in live and b in moved]

    def pretty(self, name: str, v: float) -> str:
        f = self.spec.get(name)
        if f.levels:
            i = int(np.clip(round(v), 0, len(f.levels) - 1))
            return level_label(f.levels[i])
        meta = label_for(self.ds, name)
        unit = meta.get("unit", "")
        if f.integer or f.is_discrete:
            txt = f"{v:,.0f}"
        else:
            txt = f"{v:,.1f}" if abs(v) >= 10 else f"{v:,.2f}"
        return (meta.get("prefix", "") + txt + unit).strip()

    # -------------------------------------------------------------------- meta
    def meta(self) -> dict[str, Any]:
        cfg = DATASETS[self.ds]
        feats = []
        for j, n in enumerate(self.names):
            f = self.spec.get(n)
            lab = label_for(self.ds, n)
            lo, hi = self.bounds[j]
            hi_ui = float(lab.get("max", hi))
            integer = bool(f.levels or f.integer or f.is_discrete)
            feats.append({
                "name": n,
                "label": lab["label"],
                "unit": lab.get("unit", ""),
                "prefix": lab.get("prefix", ""),
                "kind": "select" if (f.levels and f.kind in ("categorical", "binary")) else
                        ("ordinal" if f.levels else "number"),
                "levels": [level_label(s) for s in f.levels] if f.levels else None,
                "lo": float(lo), "hi": float(hi), "hi_ui": hi_ui,
                "step": 1.0 if integer else float(lab.get("step", 0.1)),
                "locked": not bool(self.admissible[j]),
                "why_locked": lab.get("lock", "fixed"),
                "monotone": self.cost.monotone[j],
                "short": lab.get("short", lab["label"]),
            })
        order = self._layers()
        return {
            "ds": self.ds, "title": cfg["title"], "yes": cfg["yes"], "no": cfg["no"],
            "ask": cfg["ask"], "threshold": THRESHOLD, "features": feats,
            "edges": [[a, b] for a, b in self.edges], "layers": order,
            "featured": cfg.get("featured"),
        }

    def _layers(self) -> dict[str, int]:
        """Longest-path layer of each node, for drawing the graph left->right."""
        layer = {n: 0 for n in self.names}
        for _ in range(len(self.names)):
            changed = False
            for a, b in self.edges:
                if layer[b] < layer[a] + 1:
                    layer[b] = layer[a] + 1
                    changed = True
            if not changed:
                break
        return layer

    # ------------------------------------------------------------- attribution
    def attribute(self, base: np.ndarray, final: np.ndarray) -> dict[str, float]:
        """Exact Shapley split of ``p(final) - p(base)`` over the fields that changed.

        Each changed field gets the average swing it causes in the model's score
        across every order in which the changes could be applied, so the reasons
        always add up to the full move of the meter.
        """
        base = np.asarray(base, float).ravel()
        final = np.asarray(final, float).ravel()
        S = np.flatnonzero(np.abs(final - base) > ATOL)
        n = len(S)
        if n == 0:
            return {}
        if n <= 11:
            masks = np.arange(1 << n)
            bits = ((masks[:, None] >> np.arange(n)) & 1).astype(bool)
            X = np.tile(base, (len(masks), 1))
            for k, j in enumerate(S):
                X[bits[:, k], j] = final[j]
            v = self.model.predict_proba(X)[:, 1]
            sizes = bits.sum(axis=1)
            fact = [math.factorial(i) for i in range(n + 1)]
            w = np.array([fact[t] * fact[n - t - 1] / fact[n] for t in range(n)])
            phi = np.empty(n)
            for k in range(n):
                m0 = masks[~bits[:, k]]
                phi[k] = float(np.sum(w[sizes[m0]] * (v[m0 | (1 << k)] - v[m0])))
        else:  # many changes: sampled orderings (deterministic seed)
            rng = np.random.default_rng(0)
            perms = 300
            rows = []
            orders = [rng.permutation(n) for _ in range(perms)]
            for order in orders:
                x = base.copy()
                rows.append(x.copy())
                for k in order:
                    x[S[k]] = final[S[k]]
                    rows.append(x.copy())
            v = self.model.predict_proba(np.asarray(rows))[:, 1].reshape(perms, n + 1)
            phi = np.zeros(n)
            for r, order in enumerate(orders):
                phi[order] += np.diff(v[r])
            phi /= perms
        return {self.names[j]: _f(phi[k]) for k, j in enumerate(S)}

    # ------------------------------------------------------------------- score
    def score(self, base: np.ndarray, edit: np.ndarray) -> dict[str, Any]:
        """Free-typed what-if: the user moved some sliders."""
        base = np.asarray(base, float).ravel()
        edit = self.clip(edit)
        acted_mask = np.abs(edit - base) > ATOL
        acted = [self.names[j] for j in np.flatnonzero(acted_mask)]
        real = self.world(base, edit) if acted else base.copy()
        moved = [self.names[j] for j in np.flatnonzero(np.abs(real - edit) > ATOL)
                 if self.names[j] not in acted]
        bd = self.cost.breakdown(base, edit)
        viol = {a.feature: a.violation for a in bd.actions if a.violation}
        return {
            "p_base": _f(self.p(base)),
            "p_naive": _f(self.p(edit)),
            "p_real": _f(self.p(real)),
            "world": [_f(v) for v in real],
            "acted": acted,
            "moved": moved,
            "contrib": self.attribute(base, real),
            "depth": self.depths(acted, moved),
            "path": self.path_edges(acted, moved),
            "violations": viol,
            "effort": _f(bd.normalised),
            "n_actions": len(acted),
        }

    # ------------------------------------------------------------------ advise
    def method(self, name: str):
        if name not in self._methods:
            if name == "cac_r":
                self._methods[name] = CACRobustMethod(
                    self.ds, model=self.model, spec=self.spec, scm=self.scm,
                    cost_model=self.cost, fcm=self.fcm,
                    ensemble=self.ensemble("search"), delta=DELTA)
            else:
                self._methods[name] = get_method(name, self.ds, model=self.model,
                                                 spec=self.spec, scm=self.scm,
                                                 cost_model=self.cost)
        return self._methods[name]

    # -------------------------------------------------------------- ensembles
    def ensemble(self, kind: str) -> SCMEnsemble:
        """The audit (certificate) or search (CAC-R) ensemble, cached on disk."""
        with self._elock:
            if kind not in self._ens:
                import joblib  # noqa: PLC0415
                size, seed = ((AUDIT_MEMBERS, AUDIT_SEED) if kind == "audit"
                              else (SEARCH_MEMBERS, SEARCH_SEED))
                CACHE.mkdir(exist_ok=True)
                path = CACHE / f"ens_{kind}_{self.ds}.joblib"
                if path.exists():
                    self._ens[kind] = joblib.load(path)
                else:
                    self._ens[kind] = SCMEnsemble.build(self.ds, self.bundle.X_train,
                                                        size, seed=seed)
                    joblib.dump(self._ens[kind], path)
            return self._ens[kind]

    def certificate(self, base: np.ndarray, do: np.ndarray, acted: np.ndarray
                    ) -> dict[str, Any]:
        """In how many plausible worlds the plan works, and the 95% lower bound."""
        from threadpoolctl import threadpool_limits  # noqa: PLC0415

        ens = self.ensemble("audit")
        with threadpool_limits(limits=1):
            k, lb = certify(ens, self.model, base, do.reshape(1, -1),
                            acted.reshape(1, -1), snap=self.fcm.project)
        return {"k": int(k[0]), "m": len(ens), "lb": _f(lb[0])}

    def cacr_cache(self) -> dict[int, list[Any]]:
        """Pre-computed CAC-R plans (``python -m demo_v2.precompute``)."""
        if self._cacr is None:
            import joblib  # noqa: PLC0415
            path = CACHE / f"cacr_{self.ds}.joblib"
            self._cacr = joblib.load(path) if path.exists() else {}
        return self._cacr

    def stored(self) -> dict[str, Any]:
        if self._stored is None:
            import joblib  # noqa: PLC0415
            path = STORED / f"counterfactuals_{self.ds}.joblib"
            self._stored = joblib.load(path) if path.exists() else {}
        return self._stored

    def plans(self, base: np.ndarray, method: str, record: int | None) -> list[Any]:
        if (method == "cac_r" and record is not None and int(record) in self.cacr_cache()
                and np.allclose(self.row(record), base, atol=1e-9)):
            return list(self.cacr_cache()[int(record)])
        st = self.stored()
        if (record is not None and method in st and int(record) in st[method]
                and np.allclose(self.row(record), base, atol=1e-9)):
            return list(st[method][int(record)])
        with self._lock:  # methods hold RNG state; keep generation serial
            try:
                return list(self.method(method).generate(base, y_target=1, k=5))
            except Exception:  # noqa: BLE001
                return []

    def judge(self, base: np.ndarray, cf: Any, cert: bool = True) -> dict[str, Any]:
        """Replay one plan exactly as a person would carry it out."""
        x_cf = np.asarray(cf.x_cf, float).ravel()
        asked = [n for n in cf.changed_features if n in self.idx]
        acted_mask = np.array([n in set(asked) for n in self.names])
        # The person performs the asked actions only; the SCM decides the rest.
        do = np.where(acted_mask, x_cf, base)
        real = self.world(base, do)
        bd = self.cost.breakdown(base, do)
        promised = self.p(x_cf)
        p_real = self.p(real)
        valid = promised >= THRESHOLD
        survives = p_real >= THRESHOLD
        over_actions = bd.n_changed > self.cost.max_actions
        over_budget = bd.normalised > 1.0
        actionable = bool(bd.feasible and not over_actions and not over_budget)
        usable = bool(survives and actionable)

        moved = [self.names[j] for j in np.flatnonzero(np.abs(real - do) > ATOL)
                 if not acted_mask[j]]
        # What the plan silently assumed would stay put, but didn't.
        assumed = {}
        for n in moved:
            j = self.idx[n]
            if abs(real[j] - x_cf[j]) / self.span[j] > ATOL:
                assumed[n] = _f(x_cf[j])
        contrib = self.attribute(base, real)
        # Culprit: the knock-on that drags the meter down the most.
        culprit, worst = None, 0.0
        if not survives:
            for n in moved:
                if contrib.get(n, 0.0) < worst:
                    worst, culprit = contrib[n], n
        if not survives and culprit is None:
            for n in moved:
                j = self.idx[n]
                probe = x_cf.copy()
                probe[j] = real[j]
                delta = self.p(probe) - promised
                if delta < worst:
                    worst, culprit = delta, n
        if usable:
            verdict = "works"
        elif not actionable:
            verdict = "impossible"
        elif valid:
            verdict = "backfires"
        else:
            verdict = "noflip"
        actions = [{
            "name": a.feature,
            "label": label_for(self.ds, a.feature)["label"],
            "from": _f(a.x_old), "to": _f(a.x_new),
            "from_txt": self.pretty(a.feature, a.x_old),
            "to_txt": self.pretty(a.feature, a.x_new),
            "violation": a.violation,
        } for a in bd.actions]
        for a in actions:  # a real but tiny move must not read "23.3 -> 23.3"
            if a["from_txt"] == a["to_txt"] and abs(a["to"] - a["from"]) > ATOL:
                dp = min(6, max(2, int(np.ceil(-np.log10(abs(a["to"] - a["from"])))) + 1))
                a["from_txt"], a["to_txt"] = f"{a['from']:.{dp}f}", f"{a['to']:.{dp}f}"
        reasons = []
        if over_actions:
            reasons.append(f"{bd.n_changed} changes (max {self.cost.max_actions})")
        if over_budget:
            reasons.append("too much effort")
        return {
            "verdict": verdict, "usable": usable, "valid": bool(valid),
            "survives": bool(survives), "actionable": actionable,
            "promised": _f(promised), "p_real": _f(p_real),
            "actions": actions, "do": [_f(v) for v in do],
            "world": [_f(v) for v in real], "moved": moved, "contrib": contrib,
            "assumed": assumed, "culprit": culprit,
            "depth": self.depths(asked, moved),
            "path": self.path_edges(asked, moved),
            "effort": _f(bd.normalised), "reasons": reasons,
            "cert": self.certificate(base, do, acted_mask) if cert else None,
        }

    def advise(self, base: np.ndarray, method: str, record: int | None) -> dict[str, Any]:
        base = np.asarray(base, float).ravel()
        if self.p(base) >= THRESHOLD:
            return {"method": method, "verdict": "already"}
        plans = self.plans(base, method, record)
        if not plans:
            return {"method": method, "verdict": "none"}
        out = self.judge(base, plans[0])
        out["method"] = method
        return out

    # ------------------------------------------------------------------- crowd
    def crowd(self) -> dict[str, Any]:
        CACHE.mkdir(exist_ok=True)
        path = CACHE / f"crowd_{self.ds}.json"
        src = STORED / f"counterfactuals_{self.ds}.joblib"
        extra = CACHE / f"cacr_{self.ds}.joblib"
        stamp = (int(src.stat().st_size) if src.exists() else 0) \
            + (int(extra.stat().st_size) if extra.exists() else 0)
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get("source_size") == stamp:
                return cached
        st = dict(self.stored())
        if self.cacr_cache():
            st["cac_r"] = self.cacr_cache()
        methods = [m for m in METHODS if m in st]
        records = sorted(st[methods[0]])[:100] if methods else []
        if "cac_r" in st and not all(r in st["cac_r"] for r in records):
            methods.remove("cac_r")
        out: dict[str, Any] = {"records": records, "p": [], "methods": {},
                               "source_size": stamp}
        out["p"] = [_f(self.p(self.row(r))) for r in records]
        for m in methods:
            first, best, promised = [], [], []
            for r in records:
                x = self.row(r)
                cfs = list(st[m].get(r, []))
                if not cfs:
                    first.append("none"); best.append("none"); promised.append(False)
                    continue
                verdicts = [self.judge(x, cf, cert=False)["verdict"] for cf in cfs]
                first.append(verdicts[0])
                best.append("works" if "works" in verdicts else verdicts[0])
                promised.append(self.p(np.asarray(cfs[0].x_cf, float)) >= THRESHOLD)
            out["methods"][m] = {"first": first, "best": best, "promised": promised}
        path.write_text(json.dumps(out))
        return out

    def people(self, n: int = 100) -> list[dict[str, Any]]:
        st = self.stored()
        recs = sorted(next(iter(st.values()))) if st else []
        return [{"record": int(r), "p": _f(self.p(self.row(r)))} for r in recs[:n]]


_ENGINES: dict[str, Engine] = {}
_ELOCK = threading.Lock()


def engine(ds: str) -> Engine:
    if ds not in DATASETS:
        raise KeyError(ds)
    with _ELOCK:
        if ds not in _ENGINES:
            _ENGINES[ds] = Engine(ds)
        return _ENGINES[ds]


# ----------------------------------------------------------------- hidden truth
def truth() -> dict[str, Any]:
    """Twin-world results (the hidden true SCM) and real-data certificates."""
    import pandas as pd  # noqa: PLC0415

    out: dict[str, Any] = {"available": False}
    if not (TWIN / "summary.csv").exists():
        return out
    summ = pd.read_csv(TWIN / "summary.csv")
    cal = pd.read_csv(TWIN / "calibration.csv")
    cert = pd.read_csv(TWIN / "certificate.csv")
    out["available"] = True
    out["summary"] = summ.round(4).to_dict("records")
    out["calibration"] = cal[cal.dataset == "all"].round(4).to_dict("records")
    out["certificate"] = cert.round(4).to_dict("records")
    real = CONFIG.RESULTS_DIR / "real_cert" / "summary.csv"
    if real.exists():
        out["real"] = pd.read_csv(real).round(4).to_dict("records")
    return out
