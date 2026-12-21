# SPDX-License-Identifier: GPL-3.0-or-later

"""Validación matemática independiente de predicciones, bootstrap, OOB e importancia."""

import numpy as np
from rfmsu.random_forest import RandomForest


def manual_aligned_probabilities(tree, X, global_classes):
    """Build the probability columns independently from the tree predictions."""
    probabilities = tree.predict_proba(X)
    result = np.zeros((len(X), len(global_classes)))
    for column, label in enumerate(global_classes):
        matches = np.flatnonzero(tree.classes_ == label)
        if matches.size:
            result[:, column] = probabilities[:, matches[0]]
    return result


def dataset():
    X = np.array([[0], [0], [1], [1], [0], [1], [0], [1]], dtype=object)
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    return X, y


def test_bootstrap_multiplicities_conserve_bag_size():
    X, y = dataset()
    m = RandomForest(numIterations=13, bagSizePercent=75, seed=8, kValue=1).fit(
        X, y, feature_types=["categorical"]
    )
    for inds, cnt in zip(m.bootstrap_indices_, m.bootstrap_counts_):
        np.testing.assert_array_equal(cnt, np.bincount(inds, minlength=len(y)))
        assert cnt.sum() == 6


def test_forest_mean_proba_equals_independent_formula():
    X, y = dataset()
    m = RandomForest(numIterations=7, seed=3, kValue=1).fit(
        X, y, feature_types=["categorical"]
    )
    expected = np.mean(
        [manual_aligned_probabilities(tree, X, m.classes_) for tree in m.estimators_],
        axis=0,
    )
    expected = expected / np.maximum(expected.sum(axis=1, keepdims=True), 1e-12)
    np.testing.assert_allclose(m.predict_proba(X), expected)


def test_majority_vote_equals_manual_frequencies():
    X, y = dataset()
    m = RandomForest(numIterations=7, seed=3, kValue=1, majority_vote=True).fit(
        X, y, feature_types=["categorical"]
    )
    preds = np.stack([tree.predict(X) for tree in m.estimators_])
    expected = np.stack([(preds == c).mean(axis=0) for c in m.classes_], axis=1)
    np.testing.assert_allclose(m.predict_proba(X), expected)


def test_oob_by_independent_recount():
    X, y = dataset()
    m = RandomForest(numIterations=23, seed=7, kValue=1, calcOutOfBag=True).fit(
        X, y, feature_types=["categorical"]
    )
    for i in range(len(y)):
        included = [
            manual_aligned_probabilities(t, X[i : i + 1], m.classes_)[0]
            for t, cnt in zip(m.estimators_, m.bootstrap_counts_)
            if cnt[i] == 0
        ]
        if included:
            np.testing.assert_allclose(
                m.oob_decision_function_[i], np.mean(included, axis=0)
            )
        else:
            assert np.isnan(m.oob_decision_function_[i]).all()


def test_importance_is_sum_over_split_counts():
    X, y = dataset()
    m = RandomForest(
        numIterations=7, seed=4, kValue=1, computeAttributeImportance=True
    ).fit(X, y, feature_types=["categorical"])
    avg, counts = m.compute_average_impurity_decrease_per_attribute()
    manual_sum = sum(
        (t.impurityDecreasees[:, 0] for t in m.estimators_), start=np.zeros(1)
    )
    manual_count = sum(
        (t.impurityDecreasees[:, 1] for t in m.estimators_), start=np.zeros(1)
    )
    np.testing.assert_allclose(counts, manual_count)
    np.testing.assert_allclose(
        avg,
        np.divide(manual_sum, manual_count, out=np.zeros(1), where=manual_count > 0),
    )


def test_classification_perfect_dataset():
    X, y = dataset()
    m = RandomForest(numIterations=7, seed=3, kValue=1).fit(
        X, y, feature_types=["categorical"]
    )
    np.testing.assert_array_equal(m.predict(X), y)


def test_probability_invariants_for_known_categories():
    X, y = dataset()
    m = RandomForest(numIterations=9, seed=11, kValue=1).fit(
        X, y, feature_types=["categorical"]
    )
    P = m.predict_proba(X)
    assert np.all(P >= 0) and np.all(P <= 1)
    np.testing.assert_allclose(P.sum(axis=1), np.ones(len(y)))
