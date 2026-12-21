# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare reference properties, not general CART/Weka tree equivalence."""

import numpy as np
import pytest
from rfmsu.random_tree import Tree, TreeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mutual_info_score


@pytest.mark.parametrize("seed", range(6))
def test_information_gain_against_sklearn_mutual_info(seed):
    rng = np.random.default_rng(seed)
    branch = rng.integers(0, 4, size=160)
    y = (branch % 2).astype(int)
    counts = np.zeros((4, 2))
    np.add.at(counts, (branch, y), 1)
    t = Tree(debug=False)
    gain = t.gain(counts, t.prior_val(counts))
    assert gain == pytest.approx(
        mutual_info_score(branch, y) / np.log(2), abs=1e-10, rel=0
    )


@pytest.mark.parametrize("seed", range(5))
def test_easy_numeric_case_agrees_with_sklearn_entropy_tree(seed):
    X = np.arange(60, dtype=float).reshape(-1, 1)
    y = np.array([0] * 30 + [1] * 30)
    our = TreeClassifier(debug=False, seed=seed, kValue=1).fit(X, y)
    ref = DecisionTreeClassifier(criterion="entropy", random_state=seed).fit(X, y)
    np.testing.assert_array_equal(our.predict(X), ref.predict(X))
    np.testing.assert_allclose(our.predict_proba(X), ref.predict_proba(X), atol=1e-12)
    assert our.num_leaves() == ref.get_n_leaves() == 2


@pytest.mark.parametrize("seed", range(5))
def test_easy_categorical_case_agrees_with_sklearn_binary_encoded_tree(seed):
    X = np.array([["a"], ["a"], ["b"], ["b"]], dtype=object)
    y = np.array([0, 0, 1, 1])
    our = TreeClassifier(debug=False, seed=seed).fit(
        X, y, feature_types=["categorical"]
    )
    ref = DecisionTreeClassifier(criterion="entropy", random_state=seed).fit(
        np.array([[0], [0], [1], [1]]), y
    )
    np.testing.assert_array_equal(
        our.predict(X), ref.predict(np.array([[0], [0], [1], [1]]))
    )
    np.testing.assert_allclose(
        our.predict_proba(X), ref.predict_proba(np.array([[0], [0], [1], [1]]))
    )


@pytest.mark.parametrize("seed", range(5))
def test_weighted_unsplit_class_probabilities_reference(seed):
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    w = np.array([1.0, 1.0, 3.0, 3.0])
    our = TreeClassifier(debug=False, minNum=100, seed=seed).fit(X, y, sample_weight=w)
    ref = DecisionTreeClassifier(
        criterion="entropy", min_samples_split=5, random_state=seed
    ).fit(X, y, sample_weight=w)
    np.testing.assert_allclose(our.predict_proba(X), ref.predict_proba(X))
