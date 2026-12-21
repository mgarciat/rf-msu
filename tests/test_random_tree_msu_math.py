# SPDX-License-Identifier: GPL-3.0-or-later

"""Validaciones matemáticas de MSU, pesos, particionado y probabilidades."""

import numpy as np
import pytest
from rfmsu.random_tree_msu import TreeMSU, TreeClassifierMSU
from rfmsu import mstat_utils as uml


def test_msu_perfect_binary_association():
    x = np.array([0, 0, 1, 1] * 3)
    Xd = x[:, None]
    assert uml.msuXy(Xd, x, np.array([0])) == pytest.approx(1.0, abs=1e-12, rel=0)
    tree = TreeMSU(debug=False)
    assert tree._msu_score(Xd, x, np.array([0])) == pytest.approx(1.0, abs=1e-12, rel=0)


def test_msu_independence():
    x = np.array([0, 0, 1, 1] * 4)
    y = np.array([0, 1, 0, 1] * 4)
    assert uml.msuXy(x[:, None], y, np.array([0])) == pytest.approx(
        0.0, abs=1e-12, rel=0
    )


def test_msu_symmetrical_two_variables():
    x = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    assert uml.msuXy(x[:, None], y, np.array([0])) == pytest.approx(
        uml.msuXy(y[:, None], x, np.array([0])), abs=1e-12, rel=0
    )


def test_msu_zero_entropy():
    z = np.zeros(8, dtype=int)
    assert uml.msuXy(z[:, None], z, np.array([0])) == pytest.approx(
        0.0, abs=1e-12, rel=0
    )


def test_msu_manual_information_ratio():
    x = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    from scipy.stats import entropy
    from sklearn.metrics import mutual_info_score

    Hx = entropy(np.bincount(x), base=2)
    Hy = entropy(np.bincount(y), base=2)
    mi = mutual_info_score(x, y) / np.log(2)
    expected = 2 * mi / (Hx + Hy)
    assert uml.msuXy(x[:, None], y, np.array([0])) == pytest.approx(
        expected, abs=1e-12, rel=0
    )


def test_partition_conserves_weights_with_missing():
    t = TreeMSU(
        debug=False,
        feature_types=["categorical"],
        categorical_values={0: ["a", "b"]},
        n_classes=2,
    )
    t.attribute = 0
    t.proportion = np.array([0.25, 0.75])
    X = np.array([["a"], [None], ["b"]], dtype=object)
    y = np.array([0, 1, 1])
    w = np.array([2.0, 4.0, 3.0])
    ids = np.arange(3)
    parts = t.split_data_msu(X, np.array([[0], [2], [1]]), y, w, ids)
    assert sum(v[3].sum() for v in parts) == pytest.approx(w.sum())
    assert [v[3][v[4] == 1].sum() for v in parts] == pytest.approx([1.0, 3.0])


def test_integer_frequency_expansion_matches_reference_msu():
    X = np.array([["a"], ["a"], ["b"], ["b"]], dtype=object)
    y = np.array([0, 0, 1, 1])
    weights = np.array([2, 1, 3, 1])
    X2 = np.repeat(X, weights, axis=0)
    y2 = np.repeat(y, weights)
    # Evaluate the expanded observations; the native MSU selector is unweighted.
    # This does not claim fit(sample_weight) equivalence.
    from sklearn.metrics import mutual_info_score
    from scipy.stats import entropy

    h0 = entropy(np.bincount(y2), base=2)
    h1 = entropy(np.bincount((X2[:, 0] == "b").astype(int)), base=2)
    expected = (
        2
        * (mutual_info_score((X2[:, 0] == "b").astype(int), y2) / np.log(2))
        / (h0 + h1)
    )
    assert uml.msuXy(
        (X2[:, 0] == "b").astype(int)[:, None], y2, np.array([0])
    ) == pytest.approx(expected)


def test_probabilities_valid_known_values():
    X = np.array([["a"], ["a"], ["a"], ["b"], ["b"], ["b"]], dtype=object)
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = TreeClassifierMSU(debug=False, kValue=1).fit(
        X, y, feature_types=["categorical"]
    )
    P = clf.predict_proba(X)
    assert np.all((P >= 0) & (P <= 1))
    np.testing.assert_allclose(P.sum(axis=1), np.ones(len(y)))
