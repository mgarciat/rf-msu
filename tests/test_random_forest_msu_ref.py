# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest
from rfmsu.random_forest_msu import RandomForestMSU
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def problem():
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


def test_reference_sklearn_perfect_threshold_problem():
    X, y = problem()
    ours = RandomForestMSU(
        debug=False, numIterations=21, seed=5, kValue=1, rediscretize_msu_per_node=False
    ).fit(X, y, feature_types=["numeric"])
    ref = RandomForestClassifier(n_estimators=21, random_state=5, max_features=1).fit(
        X, y
    )
    # Algorithms are NOT expected to have equal bootstrap draws or probabilities.
    assert accuracy_score(y, ours.predict(X)) >= 0.80
    assert accuracy_score(y, ref.predict(X)) >= 0.80


def test_reference_sklearn_output_contract():
    X, y = problem()
    ours = RandomForestMSU(
        debug=False,
        numIterations=9,
        seed=5,
        kValue=1,
        bootstrap_mode="sample",
        rediscretize_msu_per_node=False,
    ).fit(X, y)
    ref = RandomForestClassifier(n_estimators=9, random_state=5).fit(X, y)
    assert ours.predict(X).shape == ref.predict(X).shape
    assert ours.predict_proba(X).shape == ref.predict_proba(X).shape
    np.testing.assert_array_equal(ours.classes_, ref.classes_)


@pytest.mark.parametrize("mode", ["sample", "weighted"])
def test_scipy_reference_bootstrap_probability(mode):
    """Compare actual bootstrap exclusion frequency to a binomial law."""
    from scipy.stats import binom

    X, y = problem()
    n_trees = 256
    forest = RandomForestMSU(
        debug=False,
        numIterations=n_trees,
        seed=17,
        kValue=1,
        bootstrap_mode=mode,
        rediscretize_msu_per_node=False,
    ).fit(X, y)
    n = len(y)
    bag_size = len(forest.bootstrap_indices_[0])
    probability = binom.pmf(0, bag_size, 1 / n)
    # Use one fixed observation across independent bags. A conservative
    # 99.999% interval is a seeded distributional sanity check, not a proof.
    observed = sum(counts[0] == 0 for counts in forest.bootstrap_counts_)
    low, high = binom.interval(0.99999, n_trees, probability)
    assert low <= observed <= high
    assert probability == pytest.approx((1 - 1 / n) ** bag_size)
