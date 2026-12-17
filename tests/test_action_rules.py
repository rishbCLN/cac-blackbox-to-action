"""Baselines search under the same action rules as CAC (reviewer gap G1).

Section IV-A says every method works under the same immutable features, the
same limit of ``MAX_ACTIONS`` changed features and the same one-way directions.
Before ``BASELINES_RESPECT_ACTION_RULES`` existed the baselines were held only
to the immutable features; these tests pin the stronger contract and check that
switching it off gives back the old behaviour.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest

from src.config import CONFIG

DATASET = "german"
BASELINES = ("random", "wachter", "dice")


@pytest.fixture(scope="module")
def setup() -> tuple[Any, Any, np.ndarray]:
    from src.data.preprocess import load_dataset
    from src.evaluation.metrics import query_instances
    from src.model.blackbox import load_blackbox

    try:
        bundle = load_dataset(DATASET)
        model = load_blackbox(DATASET, CONFIG.BLACKBOX_TYPE)
    except Exception as exc:  # pragma: no cover - data or model unavailable
        pytest.skip(f"german data or model not available: {exc}")
    records = query_instances(DATASET, model=model, bundle=bundle, n=3, y_target=1)
    X = np.asarray(bundle.X_test[np.asarray(records, dtype=int)], dtype=float)
    return bundle, model, X


def _method(name: str, model: Any) -> Any:
    from src.methods.base import get_method

    return get_method(name, DATASET, model=model)


def test_switch_is_on_by_default() -> None:
    assert CONFIG.BASELINES_RESPECT_ACTION_RULES is True


@pytest.mark.slow
@pytest.mark.parametrize("name", BASELINES)
def test_baseline_plans_keep_the_action_rules(setup, name: str) -> None:
    _, model, X = setup
    method = _method(name, model)
    cost = method.cost_model
    for x in X:
        for cf in method.generate(x, y_target=1, k=3):
            row = np.asarray(cf.x_cf, dtype=float)
            changed = cost.changed_mask(x[None, :], row[None, :])[0]
            assert changed.sum() <= CONFIG.MAX_ACTIONS, (name, int(changed.sum()))
            lo, hi = method.direction_bounds(x).T
            assert np.all(row >= lo - 1e-9) and np.all(row <= hi + 1e-9), name


def test_cap_actions_keeps_the_largest_moves(setup) -> None:
    _, model, X = setup
    method = _method("random", model)
    x = X[0]
    span = method.bounds[:, 1] - method.bounds[:, 0]
    free = [j for j in method.actionable if span[j] > 0]
    assert len(free) > CONFIG.MAX_ACTIONS
    row = x.copy()
    picks = free[:CONFIG.MAX_ACTIONS + 2]
    for rank, j in enumerate(picks):
        # Larger relative moves for the later features.
        row[j] = np.clip(x[j] + (0.1 + 0.1 * rank) * span[j], *method.bounds[j])
    row = method.snap(row[None, :])[0]
    before = method.cost_model.changed_mask(x[None, :], row[None, :])[0]
    assert before.sum() > CONFIG.MAX_ACTIONS
    capped = method.cap_actions(row[None, :], x)[0]
    changed = method.cost_model.changed_mask(x[None, :], capped[None, :])[0]
    assert changed.sum() == CONFIG.MAX_ACTIONS
    assert set(np.flatnonzero(changed)) <= set(np.flatnonzero(before))
    # The moves that were dropped are reset exactly to the applicant's values.
    dropped = [j for j in np.flatnonzero(before) if not changed[j]]
    np.testing.assert_array_equal(capped[dropped], x[dropped])
    # What is kept are the largest range-normalised moves.
    size = np.abs(row - x) / method.span
    kept = np.flatnonzero(changed)
    assert size[kept].min() >= size[dropped].max() - 1e-12


def test_direction_bounds_follow_the_monotone_rules(setup) -> None:
    _, model, X = setup
    method = _method("random", model)
    x = X[0]
    box = method.direction_bounds(x)
    assert np.all(box[:, 0] <= x + 1e-12) and np.all(x <= box[:, 1] + 1e-12)
    assert np.all(box[:, 0] >= method.bounds[:, 0] - 1e-12)
    assert np.all(box[:, 1] <= method.bounds[:, 1] + 1e-12)


def test_switch_off_leaves_rows_alone(setup, monkeypatch) -> None:
    _, model, X = setup
    method = _method("random", model)
    monkeypatch.setattr("src.methods.base.CONFIG",
                        CONFIG.model_copy(update={"BASELINES_RESPECT_ACTION_RULES": False}))
    rows = np.vstack([X[0], X[0] + 1.0])
    np.testing.assert_array_equal(method.apply_action_rules(rows, X[0]), rows)
