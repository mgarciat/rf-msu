# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast2 scientific regressions relative to the unchanged Fast implementation."""

import pickle
import numpy as np
import pytest
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.base import clone
from sklearn.pipeline import make_pipeline

import rfmsu
import rfmsu.sklearn as adapters
from rfmsu import disc_utils
from rfmsu import random_tree_msu_opt_cy as cy
from rfmsu.disc_utils_fast2 import numeric_cutpoints, discretize_numeric
from rfmsu.random_tree_msu_opt_cy_fast2 import (
    _NumericRows,
    _NodeDiscretizationFast2,
    _ordered_ranks,
    _ordered_histogram,
)
from test_rfmsuopt_cython import signature, walk

compiled = pytest.mark.skipif(not rfmsu.CYTHON_AVAILABLE, reason="Optional Cython")


def test_discretizer_cutpoints_and_encodings():
    rng = np.random.default_rng(42)
    for i in range(240):
        n = int(rng.integers(1, 150))
        y = rng.integers(0, int(rng.integers(1, 8)), n, dtype=np.int64)
        # Repeated values, distinct values, informative and random labels.
        x = rng.normal(size=n) if i % 2 else rng.integers(-5, 6, n).astype(float)
        if i % 3 == 0:
            y = (x > 0).astype(np.int64)
        c = int(y.max()) + 1
        cache = {}
        for data in (x, x * 2 + 3, x * 5 - 8):
            ref = disc_utils.FayyadIranisDiscretization(data[:, None], y)
            cuts = numeric_cutpoints(data, y, c, np.argsort(data), cache)
            np.testing.assert_array_equal(cuts, ref.model.cut_points[0])
            actual = discretize_numeric(data, y, c, cache=cache)
            np.testing.assert_array_equal(
                actual, ref.model.transform(data[:, None])[:, 0]
            )


def test_radix_histogram_lexicographic_order():
    rng = np.random.default_rng(21)
    for _ in range(240):
        n, k = int(rng.integers(1, 150)), int(rng.integers(0, 9))
        columns = [rng.integers(0, 5, n, dtype=np.int64) for _ in range(k)]
        col = rng.integers(0, int(rng.integers(1, 15)), n, dtype=np.int64)
        y = rng.integers(0, 4, n, dtype=np.int64)
        ranks = _ordered_ranks(columns, n)
        arr = np.column_stack([*columns, col, y])
        expected = np.unique(arr, axis=0, return_counts=True)[1]
        np.testing.assert_array_equal(expected, _ordered_histogram(ranks, col, y, 4))


@compiled
def test_cached_msu_scores_with_repeated_and_constant_columns():
    rng = np.random.default_rng(49)
    for n in (3, 10, 50, 100):
        X = rng.normal(size=(n, 8))
        X[:, 0] = 4
        X[:, 1] = X[:, 2]
        y = (X[:, 2] > 0).astype(np.int64)
        params = dict(n_classes=int(y.max()) + 1, feature_types=["numeric"] * 8)
        a = cy._NodeDiscretizationOPTCY(cy.TreeMSUOPTCYFast(**params), X, y)
        b = _NodeDiscretizationFast2(
            rfmsu.TreeMSUOPTCYFast2(**params), _NumericRows(X), y
        )
        for prefix in ([], [0], [1, 1], [1, 0, 1], [2, 1, 3]):
            for candidate in range(8):
                sub = np.array(prefix + [candidate])
                assert a.score(y, sub) == b.score(y, sub)
        for j in range(8):
            np.testing.assert_array_equal(a.column(j), b.column(j))


def test_row_view_preserves_order_duplicates_and_shared_storage():
    X = np.arange(60, dtype=float).reshape(10, 6)
    view = _NumericRows(X)[np.array([4, 2, 4, 7])]
    child = view[np.array([2, 0, 1])]
    assert child.values is X
    np.testing.assert_array_equal(child.rows, [4, 4, 2])
    np.testing.assert_array_equal(child[:, 3], X[[4, 4, 2], 3])
    np.testing.assert_array_equal(np.asarray(child), X[[4, 4, 2]])


def assert_forests_equal(a, b, X):
    np.testing.assert_array_equal(a.classes_, b.classes_)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    np.testing.assert_array_equal(a.oob_decision_function_, b.oob_decision_function_)
    np.testing.assert_equal(a.oob_score_, b.oob_score_)
    for e, f in zip(a.estimators_, b.estimators_):
        assert signature(e.tree) == signature(f.tree)
        np.testing.assert_array_equal(e.impurityDecreasees, f.impurityDecreasees)
        for node in walk(f.tree):
            assert not any(isinstance(v, _NumericRows) for v in vars(node).values())
    for i, j in zip(a.bootstrap_indices_, b.bootstrap_indices_):
        np.testing.assert_array_equal(i, j)
    for i, j in zip(a.bootstrap_counts_, b.bootstrap_counts_):
        np.testing.assert_array_equal(i, j)


@compiled
@pytest.mark.parametrize("loader", [load_iris, load_wine, load_breast_cancer])
@pytest.mark.parametrize("mode", ["sample", "weighted"])
@pytest.mark.parametrize("weighted", [False, True])
def test_numeric_forests(loader, mode, weighted):
    X, y = loader(return_X_y=True)
    rng = np.random.default_rng(321)
    w = rng.uniform(0.05, 2.0, len(y)) if weighted else None
    if w is not None:
        w[::7] = 0
    params = dict(
        numIterations=3,
        seed=5,
        kValue=3,
        maxDepth=4,
        bootstrap_mode=mode,
        n_jobs=1,
        calcOutOfBag=True,
        computeAttributeImportance=True,
    )
    a = rfmsu.RandomForestMSUOPTCYFast(**params).fit(X, y, sample_weight=w)
    b = rfmsu.RandomForestMSUOPTCYFast2(**params).fit(X, y, sample_weight=w)
    assert b.fast2_numeric_path_
    assert all(t.fast2_numeric_path_ for t in b.estimators_)
    assert_forests_equal(a, b, X)
    restored = pickle.loads(pickle.dumps(b))
    np.testing.assert_array_equal(a.predict_proba(X), restored.predict_proba(X))


@compiled
@pytest.mark.parametrize(
    "case", ["missing", "mixed", "global", "object", "categorical"]
)
def test_reference_fallback(case):
    X, y = load_iris(return_X_y=True)
    X, y = X[::3].copy(), y[::3]
    kinds = ["numeric"] * X.shape[1]
    if case == "missing":
        X[::7, 0] = np.nan
    elif case == "mixed":
        X = X.astype(object)
        X[:, 0] = np.where(np.asarray(X[:, 1], float) > 3, "a", "b")
        kinds[0] = "categorical"
    elif case == "object":
        X = X.astype(object)
    elif case == "categorical":
        kinds[0] = "categorical"
    params = dict(
        numIterations=2,
        seed=1,
        kValue=2,
        maxDepth=3,
        bootstrap_mode="weighted",
        n_jobs=1,
        calcOutOfBag=True,
        computeAttributeImportance=True,
        rediscretize_msu_per_node=case != "global",
    )
    a = rfmsu.RandomForestMSUOPTCYFast(**params).fit(X, y, feature_types=kinds)
    b = rfmsu.RandomForestMSUOPTCYFast2(**params).fit(X, y, feature_types=kinds)
    assert not b.fast2_numeric_path_
    assert_forests_equal(a, b, X)


@compiled
@pytest.mark.parametrize("mode", ["sample", "weighted"])
def test_adapter_pipeline_and_parallel(mode):
    X, y = load_iris(return_X_y=True)
    params = dict(
        numIterations=3,
        seed=1,
        kValue=3,
        maxDepth=3,
        bootstrap_mode=mode,
        calcOutOfBag=True,
        computeAttributeImportance=True,
    )
    ref = adapters.RandomForestMSUOPTCYFast(**params).fit(X, y)
    model = clone(adapters.RandomForestMSUOPTCYFast2(**params, n_jobs=2))
    pipe = make_pipeline(model).fit(X, y)
    assert_forests_equal(ref.native_estimator_, model.native_estimator_, X)
    np.testing.assert_array_equal(ref.predict_proba(X), pipe.predict_proba(X))
    tree_params = dict(seed=1, kValue=3, maxDepth=4)
    t1 = adapters.TreeClassifierMSUOPTCYFast(**tree_params).fit(X, y)
    t2 = clone(adapters.TreeClassifierMSUOPTCYFast2(**tree_params)).fit(X, y)
    assert signature(t1.native_estimator_.tree) == signature(t2.native_estimator_.tree)
    np.testing.assert_array_equal(t1.predict_proba(X), t2.predict_proba(X))


def test_alias_and_missing_extension(monkeypatch):
    assert rfmsu.RFMSUOPTCYFast2Classifier is adapters.RandomForestMSUOPTCYFast2
    monkeypatch.setattr(cy, "CYTHON_AVAILABLE", False)
    X, y = load_iris(return_X_y=True)
    for cls in (rfmsu.RandomForestMSUOPTCYFast2, rfmsu.TreeClassifierMSUOPTCYFast2):
        with pytest.raises(ImportError, match="build_opt_kernels"):
            cls().fit(X, y)


@compiled
@pytest.mark.parametrize("mode", ["sample", "weighted"])
@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_training_does_not_materialize_rows(monkeypatch, mode, dtype):
    rng = np.random.default_rng(42)
    X = rng.integers(-10, 11, (48, 30)).astype(dtype)
    y = (X[:, 0] + X[:, 2] > 0).astype(np.int64)
    params = dict(numIterations=2, seed=3, kValue=5, maxDepth=4, bootstrap_mode=mode)
    ref = rfmsu.RandomForestMSUOPTCYFast(**params).fit(X, y)

    def unexpected_array(*args, **kwargs):
        raise AssertionError("Fast2 materialized the training matrix inside fit")

    with monkeypatch.context() as m:
        m.setattr(_NumericRows, "__array__", unexpected_array)
        model = rfmsu.RandomForestMSUOPTCYFast2(**params).fit(X, y)
    assert model.fast2_numeric_path_
    assert any(e.tree.num_nodes() > 1 for e in model.estimators_)
    np.testing.assert_array_equal(ref.predict_proba(X), model.predict_proba(X))
    for a, b in zip(ref.estimators_, model.estimators_):
        assert signature(a.tree) == signature(b.tree)
