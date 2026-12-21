# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest
from rfmsu.random_forest_msu import (
    RandomForestMSU,
    RandomForestMSUClassifier,
    RandomForestClassifierMSU,
)
from rfmsu.random_forest import RandomForest
from rfmsu.random_tree_msu import TreeClassifierMSU


@pytest.fixture
def data():
    X = np.array(
        [
            [0.0],
            [0.0],
            [0.0],
            [0.0],
            [1.0],
            [1.0],
            [1.0],
            [1.0],
            [2.0],
            [2.0],
            [2.0],
            [2.0],
        ]
    )
    y = np.array([0] * 4 + [1] * 8)
    return X, y


def mk(**kw):
    return RandomForestMSU(
        debug=False,
        numIterations=5,
        kValue=1,
        seed=21,
        rediscretize_msu_per_node=False,
        **kw,
    )


def test_inheritance_and_aliases():
    assert issubclass(RandomForestMSU, RandomForest)
    assert RandomForestMSUClassifier is RandomForestMSU
    assert RandomForestClassifierMSU is RandomForestMSU
    assert isinstance(mk()._make_tree(7), TreeClassifierMSU)


@pytest.mark.parametrize("mode", ["sample", "weighted"])
def test_modes_fit_bootstrap_and_shapes(data, mode):
    X, y = data
    f = mk(bootstrap_mode=mode).fit(X, y, feature_types=["numeric"])
    assert len(f.estimators_) == 5
    assert all(isinstance(t, TreeClassifierMSU) for t in f.estimators_)
    assert all(len(idx) == len(X) for idx in f.bootstrap_indices_)
    assert all(np.sum(c) == len(X) for c in f.bootstrap_counts_)
    assert f.predict_proba(X).shape == (len(X), 2)
    assert f.predict(X).shape == (len(X),)
    assert all(
        np.array_equal(np.bincount(idx, minlength=len(X)), counts)
        for idx, counts in zip(f.bootstrap_indices_, f.bootstrap_counts_)
    )


def test_reproducible_bootstrap(data):
    X, y = data
    f = mk().fit(X, y)
    g = mk().fit(X, y)
    assert all(
        np.array_equal(a, b) for a, b in zip(f.bootstrap_indices_, g.bootstrap_indices_)
    )
    np.testing.assert_allclose(f.predict_proba(X), g.predict_proba(X))


def test_global_cache(data):
    X, y = data
    f = mk().fit(X, y, feature_types=["numeric"])
    assert f.X_msu_discrete_ is not None
    assert f.X_msu_discrete_.shape == X.shape


def test_provided_discrete_matrix(data):
    X, y = data
    Z = X.astype(np.int64)
    f = mk().fit(X, y, X_msu_discrete=Z, feature_types=["numeric"])
    np.testing.assert_array_equal(f.X_msu_discrete_, Z)


def test_bad_bootstrap_mode():
    with pytest.raises(ValueError):
        mk(bootstrap_mode="broken")


def test_invalid_discrete_shape(data):
    X, y = data
    with pytest.raises(ValueError):
        mk().fit(X, y, X_msu_discrete=np.zeros((len(y), 2), dtype=int))


def test_invalid_weights(data):
    X, y = data
    with pytest.raises(ValueError):
        mk().fit(X, y, sample_weight=np.ones(len(y) - 1))
    with pytest.raises(ValueError):
        mk().fit(X, y, sample_weight=np.ones((len(y), 1)))


def test_params_and_summary(data):
    f = mk()
    assert f.get_params()["bootstrap_mode"] == "sample"
    assert f.set_params(bootstrap_mode="weighted") is f
    assert "RandomForestMSU" in f.to_string()
    with pytest.raises(ValueError):
        f.set_params(unknown_argument=1)
    X, y = data
    f.fit(X, y)
    assert "RandomForestMSU" in str(f)


def test_oob_shapes(data):
    X, y = data
    f = RandomForestMSU(
        debug=False,
        numIterations=15,
        seed=3,
        kValue=1,
        rediscretize_msu_per_node=False,
        calcOutOfBag=True,
    ).fit(X, y)
    assert f.oob_decision_function_.shape == (len(y), 2)
    assert np.isnan(f.oob_score_) or 0 <= f.oob_score_ <= 1


def test_parallel_equivalence_threading(data):
    X, y = data
    f = mk().fit(X, y)
    g = RandomForestMSU(
        debug=False,
        numIterations=5,
        kValue=1,
        seed=21,
        rediscretize_msu_per_node=False,
        n_jobs=2,
        parallel_backend="threading",
    ).fit(X, y)
    np.testing.assert_allclose(f.predict_proba(X), g.predict_proba(X))
    assert all(
        np.array_equal(i, j) for i, j in zip(f.bootstrap_indices_, g.bootstrap_indices_)
    )


@pytest.mark.parametrize("mode", ["sample", "weighted"])
def test_unseen_category_probabilities(mode):
    X = np.array([["a"]] * 8 + [["b"]] * 8, dtype=object)
    y = np.array([0] * 8 + [1] * 8)
    f = mk(bootstrap_mode=mode).fit(X, y, feature_types=["categorical"])
    probabilities = f.predict_proba([["unknown"]])
    assert probabilities.shape == (1, 2)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
