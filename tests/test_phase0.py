"""Phase 0 (v2) guarantees: no test statistic or test label reaches training.

* imputation uses training-split medians only;
* the Diabetes fill-value detector reads training labels only;
* model selection never scores the test split;
* the chunked k-NN used by CAC equals the unchunked computation.
"""

from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG
from src.data import load_diabetes
from src.data.preprocess import impute_after_split
from src.data.schema import DatasetSpec, FeatureSpec


def _spec() -> DatasetSpec:
    return DatasetSpec(
        name="toy",
        features=(FeatureSpec("a", "numeric", bounds=(0, 100), integer=True),
                  FeatureSpec("b", "numeric", bounds=(0, 10))),
        target="y", positive_meaning="1", negative_meaning="0",
        source="unit test", citation="", notes=(),
    )


def test_imputation_uses_training_medians_only() -> None:
    frame = pd.DataFrame({
        "a": [1.0, 3.0, np.nan, 99.0, 99.0, np.nan],
        "b": [1.0, np.nan, 2.0, 9.0, 9.0, 9.0],
        "y": [0, 1, 0, 1, 0, 1],
    })
    train_idx = np.array([0, 1, 2])  # rows 3-5 are test rows with extreme values
    out = impute_after_split(frame, _spec(), train_idx)
    assert out.loc[2, "a"] == 2 and out.loc[5, "a"] == 2  # median of {1, 3}
    assert out.loc[1, "b"] == pytest.approx(1.5)  # median of {1, 2}
    assert out["a"].dtype == np.int64
    assert not out[["a", "b"]].isna().any().any()


def test_diabetes_detector_never_reads_test_labels() -> None:
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame({name: rng.integers(10, 60, n).astype(float)
                          for name in load_diabetes.ZERO_IS_MISSING})
    frame[load_diabetes.TARGET] = rng.integers(0, 2, n)
    train_idx = np.arange(0, 300)
    base = load_diabetes.clean_after_split(frame, train_idx)

    flipped = frame.copy()  # change every test label; the result must not move
    flipped.loc[300:, load_diabetes.TARGET] = 1 - flipped.loc[300:, load_diabetes.TARGET]
    again = load_diabetes.clean_after_split(flipped, train_idx)
    cols = list(load_diabetes.ZERO_IS_MISSING)
    pd.testing.assert_frame_equal(base[cols], again[cols])


def test_model_selection_does_not_score_the_test_split(monkeypatch) -> None:
    from src.model import train as train_mod

    assert CONFIG.TUNE_ALWAYS
    X_train, y_train = np.zeros((6, 2)), np.array([0, 1, 0, 1, 0, 1])
    X_test, y_test = np.ones((4, 2)), np.array([0, 1, 0, 1])
    bundle = types.SimpleNamespace(
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        transformer=None, feature_names=["f0", "f1"], is_synthetic=False, name="toy")
    events: list[str] = []

    class FakeModel:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def fit(self, X, y):
            return self

        def proba_positive(self, X):
            events.append("test" if X is X_test else "train")
            return np.full(len(X), 0.5)

        def save(self, path):
            return CONFIG.PROJECT_ROOT / "models" / "toy.joblib"

    def fake_tune(b, model_type):
        events.append("tune")
        return {}, 0.6, 0.7

    monkeypatch.setattr(train_mod, "build_dataset", lambda *a, **k: bundle)
    monkeypatch.setattr(train_mod, "BlackBoxModel", FakeModel)
    monkeypatch.setattr(train_mod, "_tune", fake_tune)
    monkeypatch.setattr(train_mod, "update_json", lambda *a, **k: None)
    monkeypatch.setattr(train_mod, "model_path", lambda *a, **k: None)

    report = train_mod.train_dataset("toy", "xgb")
    assert events.index("tune") < events.index("test")  # tuning decided first
    assert events.count("test") == 1  # the test split is scored exactly once
    assert report["model_selection"]["uses_test_split"] is False


def test_chunked_knn_matches_unchunked() -> None:
    from src.methods.cac import CACMethod

    rng = np.random.default_rng(1)
    X, R = rng.random((37, 5)), rng.random((53, 5))
    fake = types.SimpleNamespace(span=np.full(5, 0.7), KNN_CHUNK_ELEMENTS=5 * 53 * 4)
    got = CACMethod._knn(fake, X, R)
    D = (np.abs(X[:, None, :] - R[None, :, :]) / fake.span).sum(axis=2)
    want = np.sort(D, axis=1)[:, :CONFIG.KNN_K].mean(axis=1)
    np.testing.assert_allclose(got, want)
    got_self = CACMethod._knn(fake, X, R, drop_self=True)
    want_self = np.sort(D, axis=1)[:, 1:CONFIG.KNN_K + 1].mean(axis=1)
    np.testing.assert_allclose(got_self, want_self)


def test_diabetes_detector_finds_all_five_fill_values_from_training_rows() -> None:
    """On the real Pima file, the training split alone must expose every artefact."""
    from sklearn.model_selection import train_test_split

    try:
        frame, _ = load_diabetes.load_diabetes()
    except Exception as exc:  # pragma: no cover - raw data unavailable offline
        pytest.skip(f"Pima source not available: {exc}")
    if len(frame) != 768:
        pytest.skip("not the 768-row Pima file")
    y = frame[load_diabetes.TARGET].to_numpy()
    train_idx, _ = train_test_split(np.arange(len(frame)), test_size=CONFIG.test_size("diabetes"),
                                    random_state=CONFIG.RANDOM_STATE, stratify=y)
    cleaned = load_diabetes.clean_after_split(frame, np.sort(train_idx))
    for column, value in (("BloodPressure", 74.5), ("SkinThickness", 27), ("SkinThickness", 32),
                          ("Insulin", 102.5), ("Insulin", 169.5)):
        assert not (cleaned[column] == value).any(), (column, value)
