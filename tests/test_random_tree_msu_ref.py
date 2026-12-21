# SPDX-License-Identifier: GPL-3.0-or-later

"""Validaciones con implementaciones científicas independientes (SciPy, sklearn)."""

import numpy as np
import pytest
from scipy.stats import entropy
from sklearn.metrics import mutual_info_score, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from rfmsu.random_tree_msu import TreeClassifierMSU, TreeMSU
from rfmsu import mstat_utils as uml


@pytest.mark.parametrize(
    "x,y",
    [
        (np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])),
        (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])),
        (np.array([0, 0, 0, 1, 1, 1]), np.array([0, 0, 1, 1, 1, 0])),
    ],
)
def test_single_feature_msu_against_sklearn_scipy(x, y):
    Hx = entropy(np.bincount(x), base=2)
    Hy = entropy(np.bincount(y), base=2)
    mutual = mutual_info_score(x, y) / np.log(2)
    expected = 2 * mutual / (Hx + Hy) if Hx + Hy else 0.0
    assert uml.msuXy(x[:, None], y, np.array([0])) == pytest.approx(
        expected, abs=1e-12, rel=0
    )
    assert TreeMSU(debug=False)._msu_score(
        x[:, None], y, np.array([0])
    ) == pytest.approx(expected, abs=1e-12, rel=0)


def test_multi_feature_msu_xor_joint_distribution():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 3, dtype=int)
    y = np.array([0, 1, 1, 0] * 3)

    def entropy_bits(v):
        return entropy(np.unique(v, return_counts=True)[1], base=2)

    hsum = sum(entropy_bits(X[:, j]) for j in range(2)) + entropy_bits(y)
    from collections import Counter

    joint_counts = np.asarray(
        list(Counter(map(tuple, np.column_stack((X, y)))).values())
    )
    hjoint = entropy(joint_counts, base=2)
    expected = (3 / 2) * (hsum - hjoint) / hsum
    assert uml.msuXy(X, y, np.array([0, 1])) == pytest.approx(
        expected, abs=1e-12, rel=0
    )


def test_toy_classification_vs_sklearn_on_clear_separation():
    X = np.asarray([[0], [0], [0], [1], [1], [1]], dtype=object)
    y = np.array([0, 0, 0, 1, 1, 1])
    msu = TreeClassifierMSU(debug=False, kValue=1, seed=7).fit(
        X, y, feature_types=["categorical"]
    )
    ref = DecisionTreeClassifier(criterion="entropy", random_state=7).fit(
        X.astype(float), y
    )
    assert (
        accuracy_score(y, msu.predict(X))
        == accuracy_score(y, ref.predict(X.astype(float)))
        == 1.0
    )
    np.testing.assert_allclose(msu.predict_proba(X).sum(axis=1), 1.0)


def test_sklearn_cross_validation_simple_binary():
    from sklearn.model_selection import StratifiedKFold

    X = np.array(
        [[0], [0], [0], [0], [1], [1], [1], [1], [0], [1], [0], [1]], dtype=object
    )
    y = np.array([0] * 4 + [1] * 4 + [0, 1, 0, 1])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=4)
    msu_scores = []
    ref_scores = []
    for train, test in cv.split(X, y):
        m = TreeClassifierMSU(debug=False, kValue=1, seed=3).fit(
            X[train], y[train], feature_types=["categorical"]
        )
        r = DecisionTreeClassifier(criterion="entropy", random_state=3).fit(
            X[train].astype(float), y[train]
        )
        msu_scores.append(accuracy_score(y[test], m.predict(X[test])))
        ref_scores.append(accuracy_score(y[test], r.predict(X[test].astype(float))))
    assert np.mean(msu_scores) == pytest.approx(1.0)
    assert np.mean(ref_scores) == pytest.approx(1.0)
