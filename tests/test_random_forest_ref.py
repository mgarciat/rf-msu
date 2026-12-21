# SPDX-License-Identifier: GPL-3.0-or-later

"""Reference checks for comparable properties, not tree identity."""

import numpy as np
import pytest
from scipy.stats import entropy
from sklearn.ensemble import RandomForestClassifier as SkRandomForest
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from rfmsu.random_forest import RandomForest, Tree


def test_information_gain_matches_scipy_entropy():
    table = np.array([[12.0, 0.0], [0.0, 8.0]])
    t = Tree(n_classes=2, feature_types=["categorical"])
    p = table.sum(axis=0)
    H = entropy(p, base=2)
    cond = sum((row.sum() / p.sum()) * entropy(row, base=2) for row in table)
    assert t.prior_val(table) == pytest.approx(H)
    assert t.gain(table, t.prior_val(table)) == pytest.approx(H - cond)


def test_known_easy_dataset_matches_sklearn_predictions():
    # Comparación de comportamiento predictivo en problema determinista.
    X = np.repeat([[0.0], [1.0]], repeats=[16, 16], axis=0)
    y = np.array([0] * 16 + [1] * 16)
    a = RandomForest(numIterations=17, kValue=1, seed=4).fit(X, y)
    b = SkRandomForest(n_estimators=17, max_features=1, random_state=4).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), y)
    np.testing.assert_array_equal(b.predict(X), y)


def test_sklearn_comparative_accuracy_without_exact_tree_equivalence():
    X, y = make_classification(
        n_samples=160, n_features=5, n_informative=3, n_redundant=0, random_state=21
    )
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=2
    )
    a = RandomForest(numIterations=17, kValue=2, seed=5, maxDepth=5).fit(
        X[train], y[train]
    )
    b = SkRandomForest(
        n_estimators=17, max_features=2, max_depth=5, random_state=5
    ).fit(X[train], y[train])
    sa = accuracy_score(y[test], a.predict(X[test]))
    sb = accuracy_score(y[test], b.predict(X[test]))
    assert 0 <= sa <= 1 and 0 <= sb <= 1
    assert sa >= 0.5 and sb >= 0.5


def test_sklearn_probability_shapes_and_normalization():
    X = np.repeat([[0.0], [1.0]], repeats=[18, 18], axis=0)
    y = np.array([0] * 18 + [1] * 18)
    a = RandomForest(numIterations=11, kValue=1, seed=5).fit(X, y)
    b = SkRandomForest(n_estimators=11, max_features=1, random_state=5).fit(X, y)
    for P in (a.predict_proba(X), b.predict_proba(X)):
        assert P.shape == (36, 2)
        np.testing.assert_allclose(P.sum(axis=1), 1.0)
