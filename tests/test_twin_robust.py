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


# ------------------------------------------------- added for reviewer gap G12
def test_cac_r_needs_ceil_of_one_minus_delta_members() -> None:
    """CAC-R accepts a plan only if it works in ceil((1 - delta) M) members."""
    from src.methods.robust import CACRobustMethod

    class Stub:
        def __init__(self, members: int, delta: float) -> None:
            self.ensemble = [None] * members
            self.delta = delta

    need = CACRobustMethod.need_members.fget
    assert need(Stub(10, 0.1)) == 9
    assert need(Stub(20, 0.1)) == 18
    assert need(Stub(7, 0.1)) == 7          # 6.3 rounds up
    assert need(Stub(10, 0.0)) == 10
    assert need(Stub(10, 0.25)) == 8        # 7.5 rounds up


def test_certificate_bound_is_the_clopper_pearson_bound(german_world) -> None:
    world, _ = german_world
    X, _, _ = world.sample(300, np.random.default_rng(4))
    ens = SCMEnsemble.build("german", X, size=4, seed=1)

    class Never:
        def proba_positive(self, rows):
            return np.zeros(len(rows))

    class Half:
        """Accepts rows from the first two members' replays only."""
        def proba_positive(self, rows):
            m = len(rows) // len(ens)
            p = np.zeros(len(rows))
            p[: 2 * m] = 1.0
            return p

    values = X[:3]
    mask = np.zeros((3, X.shape[1]), bool)
    k, lb = certify(ens, Never(), X[0], values, mask)
    assert list(k) == [0, 0, 0] and np.all(lb == 0)
    k, lb = certify(ens, Half(), X[0], values, mask)
    assert list(k) == [2, 2, 2]
    np.testing.assert_allclose(lb, clopper_pearson_lower(k, len(ens), alpha=0.05))


def test_ensemble_edges_are_acyclic_candidates(german_world) -> None:
    """Every member's discovered edges are allowed candidates and keep a DAG."""
    import networkx as nx

    world, _ = german_world
    X, _, _ = world.sample(400, np.random.default_rng(5))
    ens = SCMEnsemble.build("german", X, size=3, seed=2)
    expert = get_scm("german")
    allowed = set(candidate_edges(expert))
    assert len(ens) == 3 and len(ens.edges) == 3
    for extra, member in zip(ens.edges, ens.members):
        assert set(extra) <= allowed
        assert nx.is_directed_acyclic_graph(member.scm.graph)
    assert all(0.0 < v <= 1.0 for v in ens.edge_frequency().values())
    plain = SCMEnsemble.build("german", X, size=2, seed=2, discover=False)
    assert all(e == [] for e in plain.edges)


def test_graph_error_world_has_strong_added_and_reversed_edges() -> None:
    """Graph-error worlds: added edges carry a fixed effect, some expert edges flip."""
    from src.data.preprocess import load_dataset
    from src.scm.twin import ForcedEffect

    bundle = load_dataset("german")
    world = build_twin("german", bundle.X_train, bundle.y_train, seed=0, graph=True)
    assert nx.is_directed_acyclic_graph(world.truth_scm.graph)
    assert world.added and world.meta["reversed"]
    for a, b in world.added:
        assert isinstance(world.truth.equations[b].model, ForcedEffect)
        assert world.truth_scm.graph.has_edge(a, b)
    for a, b in world.removed:  # the reversed expert edges
        assert world.truth_scm.graph.has_edge(b, a)
        assert not world.truth_scm.graph.has_edge(a, b)
    X, noise, _ = world.sample(3000, np.random.default_rng(1))
    idx = world.truth.index
    for a, b in world.added:
        assert abs(np.corrcoef(X[:, idx[a]], X[:, idx[b]])[0, 1]) > 0.1
    x = X[0]
    u = {k: float(v[0]) for k, v in noise.items()}
    again = world.replay(x, u, X[:1], np.zeros((1, X.shape[1]), dtype=bool))
    np.testing.assert_allclose(again[0], x)
