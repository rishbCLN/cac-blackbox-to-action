"""Twin worlds (known truth) and CAC-R's ensemble certificate."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from src.methods.robust import SCMEnsemble, certify, clopper_pearson_lower
from src.scm.define_scm import get_scm
from src.scm.twin import build_twin, candidate_edges, with_edges


def test_clopper_pearson_lower_bounds() -> None:
    lb = clopper_pearson_lower([20, 0, 10], 20, alpha=0.05)
    assert lb[0] == pytest.approx(0.05 ** (1 / 20), rel=1e-6)  # all successes
    assert lb[1] == 0.0
    assert 0.25 < lb[2] < 0.5


def test_candidate_edges_keep_graph_acyclic_and_roots_frozen() -> None:
    scm = get_scm("german")
    cands = candidate_edges(scm)
    assert cands
    frozen = {n for n in scm.non_manipulable if scm.is_root(n)}
    assert not any(b in frozen for _, b in cands)
    bigger = with_edges(scm, add=cands)
    assert nx.is_directed_acyclic_graph(bigger.graph)


@pytest.fixture(scope="module")
def german_world():
    from src.data.preprocess import load_dataset

    try:
        bundle = load_dataset("german")
    except Exception as exc:  # pragma: no cover - data unavailable
        pytest.skip(f"german data not available: {exc}")
    return build_twin("german", bundle.X_train, bundle.y_train, seed=3), bundle


def test_twin_replay_without_action_is_identity(german_world) -> None:
    world, _ = german_world
    X, U, y = world.sample(50, np.random.default_rng(0))
    assert set(np.unique(y)) <= {0, 1}
    for r in range(5):
        u = {k: float(v[r]) for k, v in U.items()}
        out = world.replay(X[r], u, X[r:r + 1], np.zeros((1, X.shape[1]), bool))
        np.testing.assert_allclose(out[0], X[r])


def test_twin_replay_uses_true_noise(german_world) -> None:
    """Changing a node moves its true descendants, with the applicant's own noise."""
    world, _ = german_world
    X, U, _ = world.sample(200, np.random.default_rng(1))
    truth = world.truth
    node = next(n for n in truth.order if truth.scm.downstream(n))
    j = truth.index[node]
    r = 0
    u = {k: float(v[r]) for k, v in U.items()}
    values = X[r:r + 1].copy()
    values[0, j] = truth.bounds[j, 1]
    mask = np.zeros_like(values, dtype=bool)
    mask[0, j] = True
    out = world.replay(X[r], u, values, mask)[0]
    assert out[j] == pytest.approx(truth.bounds[j, 1])
    untouched = [truth.index[n] for n in truth.order
                 if n != node and n not in truth.scm.downstream(node)]
    np.testing.assert_allclose(out[untouched], X[r, untouched])


def test_certificate_counts_members(german_world) -> None:
    world, _ = german_world
    X, _, y = world.sample(400, np.random.default_rng(2))
    ens = SCMEnsemble.build("german", X, size=3, seed=0)

    class Always:
        def proba_positive(self, rows):
            return np.ones(len(rows))

    x = X[0]
    k, lb = certify(ens, Always(), x, X[:2], np.zeros((2, X.shape[1]), bool))
    assert list(k) == [3, 3]
    assert np.all(lb > 0)
