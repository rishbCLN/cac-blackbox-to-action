"""CAC-R: causal recourse that still works when the causal model is wrong.

CAC scores a plan through one fitted SCM.  If that SCM is wrong (a missing edge,
a badly fitted equation), the plan can fail in the real world even though CAC
reported it as valid.  CAC-R scores every plan through an *ensemble* of plausible
SCMs and only accepts a plan that flips the black box in at least ``1 - delta``
of them.

The ensemble is built from the data the institution already has:

* each member is fitted on a bootstrap resample of the training rows, so
  equation uncertainty is represented;
* each member's graph is the expert graph plus the missing edges that a simple
  partial-dependence test finds on *its* bootstrap sample, so graph uncertainty
  is represented too (edges found often appear in many members, borderline
  edges in a few).

**Certificate.**  A second, independent ensemble (the *audit* ensemble) is built
from fresh bootstrap draws.  Because the plan is chosen without looking at it,
the number of audit members in which the plan works is a binomial draw, and the
Clopper--Pearson bound turns it into a one-sided lower confidence bound on
``P(plan works)`` over the ensemble distribution.  The bound is only as good as
the ensemble: if the real world is unlike every member, it can be wrong.  The
twin-world experiment measures exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.config import CONFIG
from src.methods.base import register
from src.methods.cac import CACMethod, _Terms
from src.scm.define_scm import SCM, get_scm
from src.scm.fcm import FCM
from src.scm.twin import discover_edges, with_edges
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


def clopper_pearson_lower(successes: Any, n: int, alpha: float = 0.05) -> np.ndarray:
    """One-sided ``1 - alpha`` lower bound on a binomial success probability."""
    from scipy.stats import beta  # noqa: PLC0415

    k = np.asarray(successes, dtype=float)
    out = np.zeros_like(k)
    pos = k > 0
    out[pos] = beta.ppf(alpha, k[pos], n - k[pos] + 1)
    return out


@dataclass
class SCMEnsemble:
    """A list of fitted SCMs that disagree where the data leave room to."""

    dataset: str
    members: list[FCM]
    edges: list[list[tuple[str, str]]]

    def __len__(self) -> int:
        return len(self.members)

    @classmethod
    def build(cls, dataset: str, X: np.ndarray, size: int, seed: int,
              discover: bool = True, base: SCM | None = None) -> "SCMEnsemble":
        """``size`` members, each on its own bootstrap sample and graph."""
        rng = np.random.default_rng(seed)
        expert = base or get_scm(dataset)
        X = np.asarray(X, dtype=float)
        members, edges = [], []
        for _ in range(int(size)):
            rows = rng.integers(0, X.shape[0], size=X.shape[0])
            Xb = X[rows]
            extra = discover_edges(expert, Xb, rng) if discover else []
            scm = with_edges(expert, add=extra) if extra else expert
            members.append(FCM(dataset, scm=scm).fit(Xb))
            edges.append(extra)
        LOGGER.info("ensemble %s: %d members, %.1f extra edges per member", dataset,
                    len(members), float(np.mean([len(e) for e in edges])) if edges else 0)
        return cls(dataset, members, edges)

    def abduct(self, x: np.ndarray) -> list[dict[str, np.ndarray]]:
        row = np.asarray(x, dtype=float).reshape(1, -1)
        return [m.abduct(row) for m in self.members]

    def replay(self, x: np.ndarray, values: np.ndarray, mask: np.ndarray,
               noises: Sequence[dict[str, np.ndarray]] | None = None) -> np.ndarray:
        """``(M, m, d)``: the resulting rows of ``m`` actions in every member."""
        noises = noises if noises is not None else self.abduct(x)
        return np.stack([f.counterfactual(x, values, mask, noise=nz)
                         for f, nz in zip(self.members, noises)])

    def edge_frequency(self) -> dict[str, float]:
        counts: dict[str, int] = {}
        for extra in self.edges:
            for a, b in extra:
                counts[f"{a}->{b}"] = counts.get(f"{a}->{b}", 0) + 1
        return {k: v / max(1, len(self.edges)) for k, v in sorted(counts.items())}


def certify(ensemble: SCMEnsemble, model: Any, x: np.ndarray, values: np.ndarray,
            mask: np.ndarray, y_target: int = 1, snap: Any = None,
            alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """For each of ``m`` plans: audit members where it works, and the CP bound."""
    values = np.atleast_2d(np.asarray(values, dtype=float))
    mask = np.atleast_2d(np.asarray(mask, dtype=bool))
    rows = ensemble.replay(x, values, mask)
    M, m, d = rows.shape
    flat = rows.reshape(M * m, d)
    if snap is not None:
        flat = snap(flat)
    p = model.proba_positive(flat)
    accept = (p >= CONFIG.DECISION_THRESHOLD).astype(int)
    if int(y_target) == 0:
        accept = 1 - accept
    successes = accept.reshape(M, m).sum(axis=0)
    return successes, clopper_pearson_lower(successes, M, alpha)


@register
class CACRobustMethod(CACMethod):
    """CAC whose validity term and acceptance rule run over an SCM ensemble."""

    name = "cac_r"

    #: Members of the default search ensemble when none is injected.
    DEFAULT_MEMBERS = 10

    def __init__(self, dataset: str, ensemble: SCMEnsemble | None = None,
                 delta: float = 0.1, **kwargs: Any) -> None:
        super().__init__(dataset, **kwargs)
        self._ensemble = ensemble
        self.delta = float(delta)
        self._noises: list[dict[str, np.ndarray]] = []

    @property
    def ensemble(self) -> SCMEnsemble:
        """The search ensemble; built from the training rows on first use."""
        if self._ensemble is None:
            self._ensemble = SCMEnsemble.build(self.dataset, self.X_train,
                                               self.DEFAULT_MEMBERS,
                                               seed=30_000 + self.random_state)
        return self._ensemble

    @property
    def need_members(self) -> int:
        """Plans must work in at least this many members."""
        return int(np.ceil((1.0 - self.delta) * len(self.ensemble) - 1e-9))

    def _propose(self, x: np.ndarray, y_target: int, k: int) -> np.ndarray:
        self._noises = self.ensemble.abduct(x)
        return super()._propose(x, y_target, k)

    def _evaluate(self, x: np.ndarray, values: np.ndarray, mask: np.ndarray,
                  y_target: int, noise: dict[str, np.ndarray]
                  ) -> tuple[np.ndarray, _Terms]:
        rows, terms = super()._evaluate(x, values, mask, y_target, noise)
        n = values.shape[0]
        M = len(self.ensemble)
        stacked = self.snap(self.ensemble.replay(x, values, mask, self._noises)
                            .reshape(M * n, self.d))
        p_target, flipped = self.score(stacked, y_target)
        p_target = p_target.reshape(M, n)
        works = flipped.reshape(M, n).sum(axis=0)
        # The p-value the plan clears in all but delta of the members.
        q = min(int(np.floor(self.delta * M)), M - 1)
        p_low = np.sort(p_target, axis=0)[q]
        need = float(CONFIG.DECISION_THRESHOLD) if int(y_target) == 1 \
            else 1.0 - float(CONFIG.DECISION_THRESHOLD)
        need = min(need + float(CONFIG.CAC_TARGET_MARGIN), 1.0)
        robust = np.maximum(0.0, need - p_low) / need
        total = terms.total + self.lambdas["valid"] * (robust - terms.validity)
        accepted = terms.flipped & (works >= self.need_members)
        return rows, _Terms(total, robust, terms.cost, terms.feasibility,
                            terms.plausibility, p_low, accepted)


__all__ = ["CACRobustMethod", "SCMEnsemble", "certify", "clopper_pearson_lower"]
