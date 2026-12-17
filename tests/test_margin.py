"""The safety-margin option of MINT-style and Prob. (exploratory reviewer check).

Margin 0 must be the pre-registered behaviour; a positive margin may only remove
approvals, never add them, and removes exactly those below ``tau + margin``.
"""

from __future__ import annotations

import numpy as np

from src.config import CONFIG
from src.methods.mint import MINTMethod


class _Box:
    """A stand-in black box whose positive score is the first feature."""

    def proba_positive(self, X):
        return np.asarray(X, dtype=float)[:, 0]


def _approve(margin: float, p: np.ndarray) -> np.ndarray:
    m = MINTMethod.__new__(MINTMethod)
    m.margin = margin
    box = _Box()
    m.proba = lambda X: box.proba_positive(X)  # noqa: E731
    return m._approve(np.c_[p, np.zeros_like(p)], 1)


def test_zero_margin_is_the_plain_threshold() -> None:
    tau = float(CONFIG.DECISION_THRESHOLD)
    p = np.array([tau - 0.01, tau, tau + 0.01, tau + 0.2])
    assert (_approve(0.0, p) == (p >= tau)).all()


def test_margin_only_removes_approvals_below_tau_plus_margin() -> None:
    tau = float(CONFIG.DECISION_THRESHOLD)
    p = np.linspace(tau - 0.1, min(tau + 0.2, 1.0), 61)
    plain, strict = _approve(0.0, p), _approve(0.05, p)
    assert not (strict & ~plain).any()
    assert (strict == (p >= tau + 0.05 - 1e-12)).all()
