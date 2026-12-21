# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests unitarios de random_forest (pytest)."""

import numpy as np
import pytest
from rfmsu import random_forest as rf


def data():
    X = np.array(
        [
            [0, "a"],
            [0, "a"],
            [0, "b"],
            [1, "a"],
            [1, "b"],
            [1, "b"],
            [1, "a"],
            [0, "b"],
        ],
        dtype=object,
    )
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    return X, y


def model(**kw):
    return rf.RandomForest(numIterations=9, kValue=2, seed=42, **kw)


@pytest.mark.parametrize(
    "args", [{"numIterations": 0}, {"bagSizePercent": 0}, {"parallel_backend": "fake"}]
)
def test_invalid_constructor(args):
    with pytest.raises(ValueError):
        rf.RandomForest(**args)


def test_alias_and_params():
    assert rf.RandomForestClassifier is rf.RandomForest
    m = model()
    assert m.set_params(numIterations=5) is m
    assert m.get_params()["numIterations"] == 5
    with pytest.raises(ValueError):
        m.set_params(unknown=5)


def test_untrained_errors():
    m = model()
    with pytest.raises(ValueError):
        m.predict_proba([[0, "a"]])
    with pytest.raises(ValueError):
        m.compute_average_impurity_decrease_per_attribute()
    assert m.compute_average_metrics() is None
    assert m.to_string() == "RandomForest: No model built yet."


@pytest.mark.parametrize(
    "X,y",
    [
        (np.zeros(4), np.zeros(4)),
        (np.zeros((3, 2)), np.zeros((3, 1))),
        (np.zeros((4, 2)), np.zeros(3)),
    ],
)
def test_bad_training_shapes(X, y):
    with pytest.raises(ValueError):
        model().fit(X, y)


def test_invalid_sample_weights():
    X, y = data()
    with pytest.raises(ValueError):
        model().fit(X, y, sample_weight=np.ones(len(y) - 1))


def test_bootstrap_and_probabilities():
    X, y = data()
    m = model().fit(X, y, feature_types=["categorical"] * 2)
    assert len(m.estimators_) == 9
    assert len(m.bootstrap_indices_) == len(m.bootstrap_counts_) == 9
    for indices, counts in zip(m.bootstrap_indices_, m.bootstrap_counts_):
        assert len(indices) == len(y)
        assert counts.sum() == len(y)
        np.testing.assert_array_equal(counts, np.bincount(indices, minlength=len(y)))
    assert m.predict_proba(X).shape == (len(y), 2)
    assert set(m.predict(X)).issubset(set(y))
    np.testing.assert_allclose(m.predict_proba(X).sum(axis=1), 1, atol=1e-12)
    np.testing.assert_array_equal(
        m.predict(X), m.classes_[np.argmax(m.predict_proba(X), axis=1)]
    )
    assert len(m.get_estimators()) == len(m.getClassifiers()) == 9
    np.testing.assert_allclose(
        m.distribution_for_instance(X[0]), m.predict_proba(X[:1])[0]
    )
    assert "Number of trees: 9" in str(m)


@pytest.mark.parametrize("vote", [False, True])
def test_vote_or_mean(vote):
    X, y = data()
    m = model(majority_vote=vote).fit(X, y, feature_types=["categorical"] * 2)
    P = m.predict_proba(X)
    np.testing.assert_allclose(P.sum(axis=1), 1)
    if vote:
        np.testing.assert_allclose(
            P * len(m.estimators_), np.round(P * len(m.estimators_))
        )


def test_oob():
    X, y = data()
    m = model(calcOutOfBag=True).fit(X, y, feature_types=["categorical"] * 2)
    assert m.oob_decision_function_.shape == (len(y), 2)
    assert m.oob_score_ is not None
    assert np.isnan(m.oob_score_) or 0 <= m.oob_score_ <= 1
    assert "Out-of-bag score" in m.to_string()


def test_importance_and_metrics():
    X, y = data()
    m = model(computeAttributeImportance=True).fit(
        X, y, feature_types=["categorical"] * 2
    )
    a, n = m.compute_average_impurity_decrease_per_attribute()
    assert a.shape == n.shape == (2,)
    assert np.all(n >= 0)
    dest = np.zeros(2)
    np.testing.assert_allclose(m.computeAverageImpurityDecreasePerAttribute(dest), a)
    np.testing.assert_allclose(dest, n)
    metrics = m.compute_average_metrics()
    assert metrics["tree_size_mean"] >= metrics["leaves_mean"] >= 1
    assert m.computeAverageMetrics().shape == (6,)
    assert "Attribute importance" in m.to_string()
    assert "Tree 1" in m.to_string(print_classifiers=True)


def test_importance_disabled():
    X, y = data()
    m = model(computeAttributeImportance=False).fit(
        X, y, feature_types=["categorical"] * 2
    )
    with pytest.raises(ValueError):
        m.compute_average_impurity_decrease_per_attribute()


def test_prediction_shape_errors():
    X, y = data()
    m = model().fit(X, y, feature_types=["categorical"] * 2)
    with pytest.raises(ValueError):
        m.predict_proba([[0]])
    with pytest.raises(ValueError):
        m.predict_proba([0, "a"])
    with pytest.raises(ValueError):
        m.distribution_for_instance([[0, "a"]])


def test_repeatable_seed():
    X, y = data()
    a = model().fit(X, y, feature_types=["categorical"] * 2)
    b = model().fit(X, y, feature_types=["categorical"] * 2)
    for ac, bc in zip(a.bootstrap_counts_, b.bootstrap_counts_):
        np.testing.assert_array_equal(ac, bc)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))


def test_custom_weights_and_bag_size():
    X, y = data()
    m = model(bagSizePercent=50).fit(
        X, y, feature_types=["categorical"] * 2, sample_weight=np.arange(1, len(y) + 1)
    )
    assert all(len(idx) == 4 for idx in m.bootstrap_indices_)


@pytest.mark.parametrize("backend", ["threading", "loky"])
def test_parallel_equals_sequential(backend):
    X, y = data()
    a = model(n_jobs=1, calcOutOfBag=True).fit(X, y, feature_types=["categorical"] * 2)
    b = model(n_jobs=2, parallel_backend=backend, calcOutOfBag=True).fit(
        X, y, feature_types=["categorical"] * 2
    )
    for ia, ib in zip(a.bootstrap_indices_, b.bootstrap_indices_):
        np.testing.assert_array_equal(ia, ib)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))
    np.testing.assert_allclose(
        a.oob_decision_function_, b.oob_decision_function_, equal_nan=True
    )


def test_missing_category_known_globally_but_empty_in_tree():
    # A rare category is absent from some bags but known to the full forest.
    X = np.array([["a"]] * 12 + [["b"]] * 11 + [["rare"]], dtype=object)
    y = np.array([0] * 12 + [1] * 12)
    forest = rf.RandomForest(numIterations=30, seed=42, kValue=1).fit(
        X, y, feature_types=["categorical"]
    )
    assert any(counts[-1] == 0 for counts in forest.bootstrap_counts_)
    probabilities = forest.predict_proba([["rare"], [None]])
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


@pytest.mark.parametrize("majority_vote", [False, True])
def test_globally_unseen_category_has_normalized_probabilities(
    majority_vote,
):
    X = np.array([["a"]] * 12 + [["b"]] * 12, dtype=object)
    y = np.array([0] * 12 + [1] * 12)

    forest = rf.RandomForest(
        numIterations=30,
        seed=42,
        kValue=1,
        majority_vote=majority_vote,
    ).fit(X, y, feature_types=["categorical"])

    expected_by_tree = []

    for tree, counts in zip(
        forest.estimators_, forest.bootstrap_counts_
    ):
        expected = np.bincount(y, weights=counts, minlength=2)
        expected = expected / expected.sum()

        np.testing.assert_allclose(
            tree.predict_proba([["unknown"]])[0],
            expected,
        )

        expected_by_tree.append(expected)

    if majority_vote:
        votes = np.argmax(expected_by_tree, axis=1)
        expected_by_tree = np.eye(2)[votes]

    expected = np.mean(expected_by_tree, axis=0)

    probabilities = forest.predict_proba(
        [["a"], ["b"], ["unknown"], [None]]
    )

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(probabilities[0], [1.0, 0.0])
    np.testing.assert_allclose(probabilities[1], [0.0, 1.0])
    np.testing.assert_allclose(probabilities[2], expected)
    np.testing.assert_allclose(probabilities[3], expected)
