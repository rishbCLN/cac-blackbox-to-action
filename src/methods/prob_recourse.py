"""Probabilistic causal recourse in the style of Karimi et al. (NeurIPS 2020).

Karimi et al. treat the causal *graph* as known and the structural *equations*
as uncertain, and return the cheapest action whose probability of success under
that equation uncertainty clears a threshold.  This baseline does the same with
the tools of this repository:

* equation uncertainty is a bootstrap ensemble of FCMs on the **expert graph
  only** (no edge discovery: the graph is taken as given, as in the original);
* the search is MINT's cost-ordered enumeration on the action grid, so the plan
  returned is the cheapest one on the grid that passes;
* a plan passes when the black box accepts its resulting record in the method's
  own SCM *and* in at least ``threshold`` of the ensemble members.

The original uses Gaussian-process or CVAE posteriors over the equations and a
mean-minus-spread criterion; the bootstrap ensemble and the member-share rule
are this repository's stand-ins, chosen so the threshold matches CAC-R's
``1 - delta``.  Differences from CAC-R are therefore (i) the fixed expert graph
and (ii) the cheapest-plan search instead of CAC's objective.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.methods.base import DEDUP_DECIMALS, MOVE_ATOL
from src.methods.mint import MINTMethod
from src.methods.robust import SCMEnsemble


class ProbRecourseMethod(MINTMethod):
    """Cheapest grid action that succeeds in most equation-uncertainty members."""

    name = "prob"
    causal = True

    def __init__(self, dataset: str, ensemble: SCMEnsemble,
                 threshold: float = 0.9, **kwargs: Any) -> None:
        super().__init__(dataset, **kwargs)
        self.ensemble = ensemble
        self.threshold = float(threshold)
        self._member_noise: list[dict[str, np.ndarray]] = []

    def _propose(self, x: np.ndarray, y_target: int, k: int) -> np.ndarray:
        self._member_noise = self.ensemble.abduct(np.asarray(x, dtype=float).ravel())
        return super()._propose(x, y_target, k)

    def _flips(self, rows: list[np.ndarray], costs: list[float],
               y_target: int) -> list[tuple[float, np.ndarray]]:
        point = np.asarray(rows, dtype=float)
        mask = ~np.isclose(point, self._x, rtol=0.0, atol=MOVE_ATOL)
        resulting = self.snap(
            self.fcm.counterfactual(self._x, point, mask, noise=self._noise))
        _, flipped = self.score(resulting, y_target)
        if not flipped.any():
            return []
        idx = np.flatnonzero(flipped)
        members = self.ensemble.replay(self._x, point[idx], mask[idx],
                                       noises=self._member_noise)
        m, n, d = members.shape
        _, ok = self.score(self.snap(members.reshape(m * n, d)), y_target)
        share = ok.reshape(m, n).mean(axis=0)
        out: list[tuple[float, np.ndarray]] = []
        for j, i in enumerate(idx):
            if share[j] < self.threshold:
                continue
            key = tuple(np.round(resulting[i], DEDUP_DECIMALS))
            self._plans.setdefault(key, mask[i].copy())
            out.append((float(costs[i]), resulting[i]))
        return out


__all__ = ["ProbRecourseMethod"]
