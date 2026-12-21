# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest
from rfmsu.random_forest_msu import RandomForestMSU


def manual_aligned_probabilities(tree, X, global_classes):
    """Build the probability columns independently from the tree predictions."""
    probabilities = tree.predict_proba(X)
    result = np.zeros((len(X), len(global_classes)))
    for column, label in enumerate(global_classes):
        matches = np.flatnonzero(tree.classes_ == label)
        if matches.size:
            result[:, column] = probabilities[:, matches[0]]
    return result


def train(mode="sample", vote=False, **kwargs):
    X = np.array(
        [[0], [0], [0], [0], [1], [1], [1], [1], [2], [2], [2], [2]], dtype=object
    )
    y = np.array([0] * 4 + [1] * 8)
    forest = RandomForestMSU(
        debug=False,
        numIterations=7,
        kValue=1,
        seed=13,
        bootstrap_mode=mode,
        majority_vote=vote,
        rediscretize_msu_per_node=False,
        **kwargs,
    )
    forest.fit(X, y, feature_types=["numeric"])
    return forest, X, y


@pytest.mark.parametrize("mode", ["sample", "weighted"])
def test_bootstrap_frequency_sum_and_indicator(mode):
    f, X, y = train(mode)
    for idx, c in zip(f.bootstrap_indices_, f.bootstrap_counts_):
        assert c.sum() == len(X)
        np.testing.assert_array_equal(c, np.bincount(idx, minlength=len(X)))


@pytest.mark.parametrize("mode", ["sample", "weighted"])
def test_probability_arithmetic_mean(mode):
    f, X, y = train(mode)
    expected = np.mean(
        [manual_aligned_probabilities(t, X, f.classes_) for t in f.estimators_], axis=0
    )
    actual = f.predict_proba(X)
    # Inherited forest normalizes nonzero rows after averaging.
    sums = expected.sum(axis=1)
    expected[sums > 0] /= sums[sums > 0, None]
    np.testing.assert_allclose(actual, expected)


def test_majority_vote_manual_reconstruction():
    f, X, y = train(vote=True)
    expected = np.zeros((len(X), len(f.classes_)))
    for t in f.estimators_:
        pred = t.predict(X)
        for i, v in enumerate(pred):
            expected[i, np.where(f.classes_ == v)[0][0]] += 1
    expected /= len(f.estimators_)
    np.testing.assert_allclose(f.predict_proba(X), expected)


def test_oob_manual_reconstruction():
    f, X, y = train(calcOutOfBag=True)
    sums = np.zeros((len(X), len(f.classes_)))
    counts = np.zeros(len(X))
    for t, c in zip(f.estimators_, f.bootstrap_counts_):
        mask = c == 0
        if mask.any():
            sums[mask] += manual_aligned_probabilities(t, X[mask], f.classes_)
            counts[mask] += 1
    valid = counts > 0
    np.testing.assert_allclose(
        f.oob_decision_function_[valid], sums[valid] / counts[valid, None]
    )
    assert np.isnan(f.oob_decision_function_[~valid]).all()
    if valid.any():
        expected = np.mean(f.classes_[np.argmax(sums[valid], axis=1)] == y[valid])
        assert f.oob_score_ == pytest.approx(expected)


def test_sample_bootstrap_rows_preserved():
    f, X, y = train("sample")
    for t, idx in zip(f.estimators_, f.bootstrap_indices_):
        assert len(t.weights) == len(idx)


def test_weighted_mode_preserves_original_observation_count():
    f, X, y = train("weighted")
    for t, counts in zip(f.estimators_, f.bootstrap_counts_):
        np.testing.assert_allclose(t.weights, counts.astype(float))
