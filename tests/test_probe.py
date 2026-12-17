"""The PROBE-style baseline (exploratory E1) keeps its own promises.

Cheap checks on the real German black box, with no full search: the noise is
fixed per applicant and never touches an immutable feature, the invalidation
rate is a proper share, and the robustness term only ever adds to Wachter's loss.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.config import CONFIG
from src.data.preprocess import load_dataset
from src.evaluation.metrics import query_instances
from src.methods.baseline_wachter import WachterMethod
from src.methods.base import available_methods
from src.methods.probe import ProbeMethod
from src.model.blackbox import load_blackbox

DATASET = "german"


@pytest.fixture(scope="module")
def model() -> Any:
    return load_blackbox(DATASET, CONFIG.BLACKBOX_TYPE)


@pytest.fixture(scope="module")
def x(model: Any) -> np.ndarray:
    bundle = load_dataset(DATASET)
    records = query_instances(DATASET, model=model, bundle=bundle, n=1, y_target=1)
    return np.asarray(bundle.X_test[int(records[0])], dtype=float)


def test_probe_is_not_in_the_preregistered_registry() -> None:
    assert "probe" not in available_methods()


def test_noise_is_fixed_per_applicant_and_spares_immutable_features(
        model: Any, x: np.ndarray) -> None:
    method = ProbeMethod(DATASET, model=model)
    first, second = method._draws(x), method._draws(x)
    assert first.shape == (ProbeMethod.N_DRAWS, method.d)
    np.testing.assert_array_equal(first, second)
    assert not np.any(first[:, method.immutable])
    other = x.copy()
    other[method._free[0]] += method.span[method._free[0]] * 0.1
    assert not np.array_equal(first, method._draws(other))


def test_invalidation_rate_is_a_share(model: Any, x: np.ndarray) -> None:
    method = ProbeMethod(DATASET, model=model)
    method._eps = method._draws(x)
    rate = method.invalidation_rate(np.vstack([x, x]))
    assert rate.shape == (2,)
    assert np.all((rate >= 0) & (rate <= 1))
    assert rate[0] == rate[1]
    # The same share, computed by hand from the noisy records the model sees.
    noisy = method.snap(x.reshape(1, -1) + method._eps)
    by_hand = 1.0 - np.mean(model.predict(noisy) == 1)
    assert rate[0] == pytest.approx(by_hand)


def test_noisy_rows_are_realisable_records(model: Any, x: np.ndarray) -> None:
    """Implementation noise never asks the model about, say, category 1.57."""
    method = ProbeMethod(DATASET, model=model)
    method._eps = method._draws(x)
    noisy = method._noisy(x.reshape(1, -1))
    np.testing.assert_array_equal(noisy, method.snap(noisy))


def test_the_robustness_term_only_adds_to_wachters_loss(model: Any, x: np.ndarray) -> None:
    probe = ProbeMethod(DATASET, model=model, lambda_ir=10.0)
    probe._eps = probe._draws(x)
    free = probe._free
    Z = np.vstack([x[free], x[free] + 0.2 * probe.span[free]])
    base = WachterMethod._loss(probe, Z, x, 1, 1.0)
    with_term = probe._loss(Z, x, 1, 1.0)
    assert np.all(with_term >= base - 1e-12)
    zero = ProbeMethod(DATASET, model=model, lambda_ir=0.0)
    zero._eps = probe._eps
    np.testing.assert_allclose(zero._loss(Z, x, 1, 1.0), base)
