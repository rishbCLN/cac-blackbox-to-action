"""Semi-synthetic twin worlds: a causal truth we know, fitted to real data.

Every audit on real data has the same weakness: the structural equations used to
*judge* a plan are an estimate, and a causal method that searched against a
similar estimate is partly graded on its own homework.  A twin world removes the
estimate from the judge's seat.

1. **Truth graph.**  Start from the expert graph of a real dataset and perturb it
   the way an expert graph is usually wrong: add a few edges the data support but
   the expert left out, and drop a few expert edges.  Every edge respects the
   expert's topological order, and no immutable root (age, sex, ...) gets a
   parent.
2. **Truth equations.**  Fit the structural equations of that graph on the real
   training rows (gradient-boosted trees, as in :mod:`src.scm.fcm`).  Numeric
   nodes keep their empirical residual pool, so the noise is whatever the data
   say, not a Gaussian.
3. **Sampling.**  Root columns are resampled jointly from real rows; every other
   column is generated from its equation with fresh noise.  The noise of every
   generated row is *stored*, so the true counterfactual of any action is exact:
   no abduction, no estimate.
4. **Outcome.**  ``y ~ Bernoulli(g(x))`` with ``g`` a classifier fitted on the real
   rows.  The black box is then trained on generated rows only.

A method sees what an institution would see: generated training rows, the black
box, and the *expert* graph.  The judge replays each plan's actions through the
true equations with the applicant's true noise.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Sequence

import networkx as nx
import numpy as np

from src.config import CONFIG
from src.scm.define_scm import SCM, get_scm
from src.scm.fcm import FCM
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)

#: Rows used when screening candidate edges (speed; the test is linear).
SCREEN_ROWS = 4_000


# --------------------------------------------------------------------- graphs
def expert_order(scm: SCM) -> list[str]:
    """A fixed topological order of the expert graph's features."""
    sub = scm.graph.subgraph(scm.features)
    return list(nx.lexicographical_topological_sort(sub))


def feature_edges(scm: SCM) -> list[tuple[str, str]]:
    """Expert edges between two features (edges into the target excluded)."""
    return [(a, b) for a, b in scm.graph.edges() if scm.target not in (a, b)]


def candidate_edges(scm: SCM) -> list[tuple[str, str]]:
    """Feature pairs ``a -> b`` absent from the expert graph that keep it acyclic.

    ``a`` must come before ``b`` in the expert order, and ``b`` may not be an
    immutable root: nothing in the data can cause somebody's age.
    """
    order = expert_order(scm)
    pos = {n: i for i, n in enumerate(order)}
    have = set(scm.graph.edges())
    frozen = {n for n in scm.non_manipulable if scm.is_root(n)}
    return [(a, b) for a in order for b in order
            if pos[a] < pos[b] and (a, b) not in have and b not in frozen]


def with_edges(scm: SCM, add: Sequence[tuple[str, str]] = (),
               drop: Sequence[tuple[str, str]] = ()) -> SCM:
    """A copy of ``scm`` with edges added and removed (acyclicity checked)."""
    graph = scm.graph.copy()
    graph.remove_edges_from(list(drop))
    graph.add_edges_from(list(add), type="direct")
    if not nx.is_directed_acyclic_graph(graph):  # pragma: no cover - guarded by order
        raise ValueError(f"{scm.dataset}: edge edit created a cycle")
    return dataclasses.replace(scm, graph=graph)


def _design(X: np.ndarray, cols: Sequence[int], kinds: Sequence[str],
            levels: Sequence[int]) -> np.ndarray:
    blocks = [np.ones((X.shape[0], 1))]
    for j, kind, n in zip(cols, kinds, levels):
        col = X[:, j]
        if kind in ("categorical", "binary") and n > 2:
            codes = np.clip(np.rint(col), 0, n - 1).astype(int)
            onehot = np.zeros((X.shape[0], n))
            onehot[np.arange(X.shape[0]), codes] = 1.0
            blocks.append(onehot[:, 1:])
        else:
            blocks.append(col.reshape(-1, 1))
    return np.hstack(blocks)


def screen_edges(scm: SCM, X: np.ndarray, candidates: Sequence[tuple[str, str]],
                 rng: np.random.Generator | None = None,
                 n_rows: int = SCREEN_ROWS) -> list[dict[str, Any]]:
    """Linear partial-dependence test for each candidate edge ``a -> b``.

    Regress ``b`` on its expert parents, then on the parents plus ``a``
    (one-hot when categorical), and report the F-test p-value and the gain in
    R^2.  Cheap and crude on purpose: it only has to say which missing edges the
    data clearly support.
    """
    from scipy import stats  # noqa: PLC0415

    spec = scm.spec
    names = spec.feature_names
    idx = {n: i for i, n in enumerate(names)}
    if rng is not None and X.shape[0] > n_rows:
        X = X[rng.choice(X.shape[0], n_rows, replace=False)]
    n = X.shape[0]
    out = []
    for a, b in candidates:
        parents = [p for p in scm.graph.predecessors(b) if p != scm.target]
        cols = [idx[p] for p in parents]
        base = _design(X, cols, [spec.get(p).kind for p in parents],
                       [spec.get(p).n_levels for p in parents])
        full = np.hstack([base, _design(X, [idx[a]], [spec.get(a).kind],
                                        [spec.get(a).n_levels])[:, 1:]])
        y = X[:, idx[b]]
        rss0 = float(np.sum((y - base @ np.linalg.lstsq(base, y, rcond=None)[0]) ** 2))
        rss1 = float(np.sum((y - full @ np.linalg.lstsq(full, y, rcond=None)[0]) ** 2))
        df1 = full.shape[1] - base.shape[1]
        df2 = n - full.shape[1]
        tss = float(np.sum((y - y.mean()) ** 2)) or 1.0
        if df1 <= 0 or df2 <= 0 or rss1 <= 0:
            p, f_stat = 1.0, 0.0
        else:
            f_stat = ((rss0 - rss1) / df1) / (rss1 / df2)
            p = float(stats.f.sf(f_stat, df1, df2))
        out.append({"from": a, "to": b, "p": p, "f": float(f_stat),
                    "r2_gain": max(0.0, (rss0 - rss1) / tss)})
    return out


def discover_edges(scm: SCM, X: np.ndarray, rng: np.random.Generator,
                   alpha: float = 1e-3, min_gain: float = 0.005,
                   n_rows: int = SCREEN_ROWS) -> list[tuple[str, str]]:
    """Missing edges the (sub-sampled) data support: small p *and* a real effect."""
    rows = screen_edges(scm, X, candidate_edges(scm), rng=rng, n_rows=n_rows)
    return [(r["from"], r["to"]) for r in rows
            if r["p"] < alpha and r["r2_gain"] >= min_gain]


# ----------------------------------------------------------------- the world
@dataclass
class TwinWorld:
    """One semi-synthetic world with a known SCM and a known outcome model."""

    dataset: str
    seed: int
    expert: SCM
    truth_scm: SCM
    truth: FCM
    added: list[tuple[str, str]]
    removed: list[tuple[str, str]]
    residuals: dict[str, np.ndarray]
    root_pool: np.ndarray
    outcome: Any
    meta: dict[str, Any] = field(default_factory=dict)
    #: Stress worlds only: node -> scale of a hidden confounder shared by the
    #: listed nodes.  It is part of each node's stored noise, so true replay is
    #: exact, but no method's graph or equations know about it.
    confounded: dict[str, float] = field(default_factory=dict)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.truth.feature_names

    # ---------------------------------------------------------------- sample
    def sample(self, n: int, rng: np.random.Generator
               ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """``n`` rows, their true exogenous terms, and their outcomes."""
        truth = self.truth
        X = self.root_pool[rng.integers(0, self.root_pool.shape[0], size=n)].copy()
        noise: dict[str, np.ndarray] = {}
        z = rng.standard_normal(n) if self.confounded else None
        for node in truth.order:
            eq = truth.equations[node]
            if eq.model is None:
                continue
            j = truth.index[node]
            P = X[:, [truth.index[p] for p in eq.parents]]
            if eq.is_discrete:
                u = rng.random(n)
                value = truth._couple(eq, P, u)
            else:
                u = rng.choice(self.residuals[node], size=n, replace=True)
                if node in self.confounded:
                    u = u + self.confounded[node] * z
                value = eq.mean(P) + u
            X[:, j] = truth._project_column(value, j)
            noise[node] = u
        y = (rng.random(n) < self.outcome_proba(X)).astype(int)
        return X, noise, y

    def outcome_proba(self, X: np.ndarray) -> np.ndarray:
        """The true ``P(y = 1 | x)`` of this world."""
        return np.asarray(self.outcome.predict_proba(np.atleast_2d(X))[:, 1], float)

    # -------------------------------------------------------------- replay
    def replay(self, x: np.ndarray, noise_row: dict[str, float],
               values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """The *true* resulting rows of ``m`` actions on one applicant."""
        noise = {k: np.asarray([v], dtype=float) for k, v in noise_row.items()}
        return self.truth.counterfactual(x, values, mask, noise=noise)

    def describe(self) -> dict[str, Any]:
        return {"dataset": self.dataset, "seed": self.seed,
                "added": [f"{a}->{b}" for a, b in self.added],
                "removed": [f"{a}->{b}" for a, b in self.removed], **self.meta}


class SmoothFCM(FCM):
    """Truth equations from another family: degree-2 polynomial ridge / logistic.

    Used only by stress worlds, so the judge's equations are not the
    gradient-boosted trees every method fits.
    """

    def _new_regressor(self) -> Any:
        from sklearn.linear_model import Ridge  # noqa: PLC0415
        from sklearn.pipeline import make_pipeline  # noqa: PLC0415
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler  # noqa: PLC0415

        return make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0))

    def _new_classifier(self) -> Any:
        from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
        from sklearn.pipeline import make_pipeline  # noqa: PLC0415
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler  # noqa: PLC0415

        return make_pipeline(StandardScaler(), PolynomialFeatures(2),
                             LogisticRegression(C=1.0, max_iter=2000))


class ForcedEffect:
    """A fitted regressor plus a fixed linear effect of one parent.

    Used only by graph-error worlds: an added edge ``a -> b`` gets a standardized
    effect ``beta`` (``b`` moves ``beta`` of its standard deviation per standard
    deviation of ``a``), whatever the real data say about the pair, so the
    missing edge always matters.
    """

    def __init__(self, base: Any, col: int, coef: float, center: float) -> None:
        self.base, self.col, self.coef, self.center = base, col, coef, center

    def predict(self, design: np.ndarray) -> np.ndarray:
        design = np.atleast_2d(design)
        return (np.asarray(self.base.predict(design), dtype=float)
                + self.coef * (design[:, self.col] - self.center))


def _design_column(eq: Any, parent: str) -> int:
    """Column of a numeric or binary ``parent`` in ``eq.design``'s output."""
    col = 0
    for name, kind, n in zip(eq.parents, eq.parent_kinds, eq.parent_levels):
        if name == parent:
            return col
        col += n if (kind in ("categorical", "binary") and n > 2) else 1
    raise KeyError(parent)


def _residual_pools(truth: FCM, X: np.ndarray) -> dict[str, np.ndarray]:
    pools = {}
    for node, eq in truth.equations.items():
        if eq.model is None or eq.is_discrete:
            continue
        P = X[:, [truth.index[p] for p in eq.parents]]
        pools[node] = X[:, truth.index[node]] - eq.mean(P)
    return pools


def build_twin(dataset: str, X_real: np.ndarray, y_real: np.ndarray, seed: int,
               add_frac: float = 0.25, drop_frac: float = 0.10,
               stress: bool = False, graph: bool = False,
               effect: float = 0.5) -> TwinWorld:
    """Perturb the expert graph, fit the truth on real rows, return the world.

    ``add_frac`` of the expert feature edges are *added*: drawn at random from the
    top ``2 x`` candidates the real data support most (largest R^2 gain), so the
    missing edges are ones a careful analyst could have found.  ``drop_frac`` of
    the expert feature edges are removed at random.

    ``graph`` builds a graph-error world instead (exploratory): the added edges
    are drawn uniformly from the admissible pairs whose child is continuous and
    whose parent is numeric or binary, and each gets a fixed standardized effect
    ``effect`` on top of the equation fitted on real data; ``drop_frac`` of the
    expert feature edges are *reversed* rather than removed.  Equations stay in
    the same family as the methods' and there is no hidden confounder, so only
    the graph is wrong.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    expert = get_scm(dataset)
    edges = feature_edges(expert)
    n_add = max(1, int(round(add_frac * len(edges))))
    n_drop = int(round(drop_frac * len(edges)))
    spec = expert.spec
    reversed_: list[tuple[str, str]] = []
    if graph:
        def numeric(n: str) -> bool:
            f = spec.get(n)
            return f.kind not in ("categorical", "binary") or (f.n_levels or 2) <= 2
        cands = [(a, b) for a, b in candidate_edges(expert)
                 if numeric(a) and spec.get(b).kind not in ("categorical", "binary")]
        pick = rng.choice(len(cands), size=min(n_add, len(cands)), replace=False)
        added = [cands[i] for i in sorted(pick)]
        frozen = {n for n in expert.non_manipulable if expert.is_root(n)}
        order = list(rng.permutation(len(edges)))
        for i in order:
            if len(reversed_) >= n_drop:
                break
            a, b = edges[i]
            if a in frozen or (b, a) in added:
                continue
            try:
                with_edges(expert, add=[*added, *[(y, x) for x, y in reversed_], (b, a)],
                           drop=[*reversed_, (a, b)])
            except ValueError:
                continue
            reversed_.append((a, b))
    elif stress:
        # Stress test: missing edges drawn uniformly from every admissible pair,
        # not from the ones the data support most (the rule CAC-R's ensemble
        # uses to find edges).
        cands = candidate_edges(expert)
        pick = rng.choice(len(cands), size=min(n_add, len(cands)), replace=False)
        added = [cands[i] for i in sorted(pick)]
    else:
        scored = screen_edges(expert, X_real, candidate_edges(expert), rng=rng)
        scored = [r for r in scored if r["p"] < 1e-3]
        scored.sort(key=lambda r: -r["r2_gain"])
        pool = scored[: 2 * n_add]
        pick = rng.choice(len(pool), size=min(n_add, len(pool)), replace=False) if pool else []
        added = [(pool[i]["from"], pool[i]["to"]) for i in sorted(pick)]
    if graph:
        removed = list(reversed_)
        truth_scm = with_edges(expert, add=[*added, *[(b, a) for a, b in reversed_]],
                               drop=reversed_)
    else:
        drop_idx = rng.choice(len(edges), size=n_drop, replace=False) if n_drop else []
        removed = [edges[i] for i in sorted(drop_idx)]
        truth_scm = with_edges(expert, add=added, drop=removed)
    truth = (SmoothFCM if stress else FCM)(dataset, scm=truth_scm).fit(X_real)
    roots = [n for n in truth.order if truth.equations[n].model is None]
    residuals = _residual_pools(truth, X_real)
    if graph:
        # Fixed effects go on after the residuals are taken, so the noise keeps
        # its real-data spread and the added edges change the generated rows.
        for a, b in added:
            eq = truth.equations[b]
            xa, xb = X_real[:, truth.index[a]], X_real[:, truth.index[b]]
            sd_a = float(np.std(xa)) or 1.0
            eq.model = ForcedEffect(eq.model, _design_column(eq, a),
                                    effect * float(np.std(xb)) / sd_a, float(np.mean(xa)))
    confounded: dict[str, float] = {}
    if stress:
        # A hidden confounder: one latent factor added to the noise of two
        # continuous, non-root nodes, with scale equal to each residual's spread.
        cont = [n for n in truth.order if truth.equations[n].model is not None
                and not truth.equations[n].is_discrete]
        if len(cont) >= 2:
            pair = rng.choice(len(cont), size=2, replace=False)
            confounded = {cont[i]: float(np.std(residuals[cont[i]])) for i in pair}
    outcome = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, min_samples_leaf=20, l2_regularization=1.0,
        random_state=seed).fit(X_real, y_real)
    world = TwinWorld(
        dataset=dataset, seed=seed, expert=expert, truth_scm=truth_scm, truth=truth,
        added=added, removed=removed, residuals=residuals,
        root_pool=np.asarray(X_real, dtype=float), outcome=outcome,
        meta={"roots": roots, "n_real": int(X_real.shape[0]),
              "n_expert_edges": len(edges), "stress": bool(stress),
              "graph": bool(graph), "reversed": [f"{a}->{b}" for a, b in reversed_],
              "confounded": sorted(confounded)},
        confounded=confounded)
    LOGGER.info("twin %s/%d: +%d edges %s, -%d edges %s", dataset, seed, len(added),
                added, len(removed), removed)
    return world


__all__ = [
    "TwinWorld", "build_twin", "candidate_edges", "discover_edges", "expert_order",
    "feature_edges", "screen_edges", "with_edges",
]
