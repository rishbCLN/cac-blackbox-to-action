"""PROBE-style probabilistically robust recourse (exploratory baseline, E1).

Pawelczyk et al. (ICLR 2023) let the user fix a target invalidation rate ``r``:
the chance that the recourse stops working when it is implemented with noise,
``x' + eps`` with ``eps ~ N(0, sigma^2 I)``.  Their loss (i) penalises the
estimated invalidation rate above ``r``, (ii) pulls ``x'`` across the decision
boundary like Wachter et al., and (iii) keeps ``x'`` close to ``x``.

No official implementation exists, so this is a black-box re-implementation for
the tree models used here, called "PROBE-style" in the paper:

* the search is the Wachter baseline's L-BFGS-B with finite differences and
  restarts, on the same free (mutable) coordinates;
* the loss adds ``lambda_IR * max(0, IR(x') - r)``.  ``IR`` is a Monte Carlo
  estimate over ``S`` noise draws, ``sigma`` in range-scaled units, with one
  fixed set of draws per applicant (common random numbers); every noisy point
  is snapped to a realisable record, as every proposal is.  Inside the
  optimiser the indicator ``f(x' + eps) = 0`` is replaced by a steep sigmoid of
  the score, because a step function gives a finite-difference gradient of zero
  almost everywhere; acceptance uses the exact (hard) estimate;
* a restart stops escalating Wachter's lambda once the snapped point flips the
  model *and* its hard invalidation rate is at most ``r``.  If no restart meets
  both, flipped points are returned, then near misses, as Wachter does.

It sees the same immutable features as every baseline; direction rules and the
action limit are judged afterwards by the shared actionability check.
"""

from __future__ import annotations

import zlib

import numpy as np

from src.config import CONFIG
from src.methods.baseline_wachter import WachterMethod
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


class ProbeMethod(WachterMethod):
    """Wachter search plus a penalty on the estimated invalidation rate.

    Not in the method registry: it is exploratory and is built directly by
    experiment 12, so the pre-registered method set stays as it was.
    """

    name = "probe"

    #: Target invalidation rate, noise scale (range-scaled units), noise draws.
    TARGET_RATE = 0.1
    SIGMA = 0.05
    N_DRAWS = 100
    #: Temperature of the smooth surrogate of ``f(x' + eps) = 0`` in the loss.
    TEMPERATURE = 0.02

    def __init__(self, dataset: str, lambda_ir: float = 5.0, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.lambda_ir = float(lambda_ir)
        self._eps: np.ndarray | None = None

    # ------------------------------------------------------------- the noise
    def _draws(self, x: np.ndarray) -> np.ndarray:
        """``(S, d)`` noise, zero on immutable coordinates, fixed per applicant."""
        seed = (self.random_state * 1_000_003 + zlib.crc32(np.asarray(x, float).tobytes()))
        rng = np.random.default_rng(seed % (2 ** 32))
        eps = np.zeros((self.N_DRAWS, self.d))
        free = self._free
        eps[:, free] = rng.standard_normal((self.N_DRAWS, free.size)) * (
            self.SIGMA * self.span[free])
        return eps

    def _noisy(self, rows: np.ndarray) -> np.ndarray:
        """``(n * S, d)``: every row under every noise draw, as a realisable record.

        Snapped like every proposal: an implementation is a record somebody could
        end up with, so integer-coded categories are rounded to a level and every
        value is kept inside the box.  Without this the black box would be asked
        about records such as "category 1.57", which it has never seen.
        """
        noisy = rows[:, None, :] + self._eps[None, :, :]
        return self.snap(noisy.reshape(-1, self.d))

    def invalidation_rate(self, rows: np.ndarray, y_target: int = 1) -> np.ndarray:
        """Hard Monte Carlo estimate of ``P(f(x' + eps) != y_target)`` per row."""
        rows = np.atleast_2d(np.asarray(rows, dtype=float))
        _, flipped = self.score(self._noisy(rows), y_target)
        return 1.0 - flipped.reshape(rows.shape[0], self.N_DRAWS).mean(axis=1)

    # -------------------------------------------------------------- the loss
    def _loss(self, Z: np.ndarray, x: np.ndarray, y_target: int,
              lam: float) -> np.ndarray:
        rows = self._embed(Z, x)
        base = super()._loss(Z, x, y_target, lam)
        p_target = self.target_proba(self._noisy(rows), y_target)
        need = float(CONFIG.DECISION_THRESHOLD) if int(y_target) == 1 \
            else 1.0 - float(CONFIG.DECISION_THRESHOLD)
        soft = 1.0 / (1.0 + np.exp(np.clip((p_target - need) / self.TEMPERATURE, -50, 50)))
        rate = soft.reshape(rows.shape[0], self.N_DRAWS).mean(axis=1)
        return base + self.lambda_ir * np.maximum(0.0, rate - self.TARGET_RATE)

    # ------------------------------------------------------------ the search
    def _propose(self, x: np.ndarray, y_target: int, k: int) -> np.ndarray:
        self._eps = self._draws(x)
        lambdas = [float(CONFIG.WACHTER_LAMBDA) * 10.0 ** i
                   for i in range(self.LAMBDA_STEPS)]
        robust: list[np.ndarray] = []
        flipped_only: list[np.ndarray] = []
        near_misses: list[np.ndarray] = []
        for z0 in self._starts(x, int(CONFIG.WACHTER_RESTARTS)):
            for lam in lambdas:
                row = self.snap(self._embed(
                    self._minimise(x, y_target, lam, z0), x))[0]
                _, flipped = self.score(row, y_target)
                if flipped[0]:
                    if self.invalidation_rate(row, y_target)[0] <= self.TARGET_RATE:
                        robust.append(row)
                        break
                    flipped_only.append(row)
                else:
                    near_misses.append(row)
        pool = robust or flipped_only or near_misses
        if not robust:
            LOGGER.info("probe/%s: no restart met the target invalidation rate",
                        self.dataset)
        pool = np.asarray(pool, dtype=float)
        if pool.size == 0:  # pragma: no cover - only if every restart errored
            return np.empty((0, self.d))
        order = np.argsort(self.scaled_l1(pool, x), kind="stable")
        return pool[order[:k]]


__all__ = ["ProbeMethod"]
