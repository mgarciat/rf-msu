# SPDX-License-Identifier: GPL-3.0-or-later

"""Pruebas unitarias de Random Tree MSU (pytest)."""

import numpy as np
import pytest
from rfmsu.random_tree import Tree, TreeClassifier
from rfmsu.random_tree_msu import TreeMSU, TreeClassifierMSU


@pytest.fixture
def data():
    X = np.asarray(
        [["a", "x"], ["a", "y"], ["a", "x"], ["b", "y"], ["b", "x"], ["b", "y"]],
        dtype=object,
    )
    y = np.array([0, 0, 0, 1, 1, 1])
    return X, y


def test_inheritance():
    assert issubclass(TreeMSU, Tree)
    assert issubclass(TreeClassifierMSU, TreeClassifier)


def test_fit_predict_categorical(data):
    X, y = data
    clf = TreeClassifierMSU(debug=False, kValue=2, seed=17)
    assert clf.fit(X, y, feature_types=["categorical"] * 2) is clf
    assert isinstance(clf.tree, TreeMSU)
    assert clf.predict_proba(X).shape == (len(X), 2)
    assert np.array_equal(clf.predict(X), y)
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1)


def test_repeatable(data):
    X, y = data
    kw = dict(debug=False, kValue=2, seed=17)
    a = TreeClassifierMSU(**kw).fit(X, y, feature_types=["categorical"] * 2)
    b = TreeClassifierMSU(**kw).fit(X, y, feature_types=["categorical"] * 2)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))
    assert a.to_string() == b.to_string()


@pytest.mark.parametrize("rediscretize", [True, False])
def test_discretization_modes(data, rediscretize):
    X, y = data
    clf = TreeClassifierMSU(debug=False, kValue=2, seed=17)
    clf.fit(
        X, y, feature_types=["categorical"] * 2, rediscretize_msu_per_node=rediscretize
    )
    assert (clf.X_msu_discrete_ is None) == rediscretize
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1)


def test_external_discrete_matrix(data):
    X, y = data
    clf = TreeClassifierMSU(debug=False, kValue=2)
    Xd, meta = clf.prepare_msu_discrete(X, y, feature_types=["categorical"] * 2)
    assert Xd.shape == X.shape
    assert np.issubdtype(Xd.dtype, np.integer)
    clf.fit(
        X,
        y,
        feature_types=["categorical"] * 2,
        X_msu_discrete=Xd,
        rediscretize_msu_per_node=False,
    )
    np.testing.assert_array_equal(clf.X_msu_discrete_, Xd)


def test_bad_external_discrete_shape(data):
    X, y = data
    with pytest.raises(ValueError, match="shape"):
        TreeClassifierMSU(debug=False).fit(
            X,
            y,
            feature_types=["categorical"] * 2,
            X_msu_discrete=np.zeros((len(X), 1), dtype=int),
            rediscretize_msu_per_node=False,
        )


@pytest.mark.parametrize("bad", [np.zeros((3,)), np.zeros((2, 2, 2))])
def test_fit_bad_X(bad):
    with pytest.raises(ValueError, match="2D"):
        TreeClassifierMSU(debug=False).fit(bad, np.zeros(len(bad), dtype=int))


def test_weight_validation(data):
    X, y = data
    with pytest.raises(ValueError, match="sample_weight"):
        TreeClassifierMSU(debug=False).fit(X, y, sample_weight=np.ones(2))


def test_msu_score_errors():
    tree = TreeMSU(debug=False)
    Xd = np.array([[0, 1], [1, 0]])
    y = np.array([0, 1])
    assert tree._msu_score(Xd, y, np.array([], dtype=int)) == 0.0
    with pytest.raises(ValueError, match="fuera de rango"):
        tree._msu_score(Xd, y, np.array([2]))


def test_extend_subset():
    tree = TreeMSU(debug=False)
    np.testing.assert_array_equal(tree._extend_msu_subset(None), [0])
    np.testing.assert_array_equal(tree._extend_msu_subset(np.array([2, 3])), [2, 3, 0])


def test_msu_discretize_node_cat(data):
    X, y = data
    tree = TreeMSU(debug=False, feature_types=["categorical"] * 2)
    Xd = tree._discretize_msu_for_node(X, y)
    assert Xd.shape == X.shape
    assert len(np.unique(Xd[:, 0])) == 2


def test_numeric_fit():
    X = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]], dtype=object)
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = TreeClassifierMSU(debug=False, kValue=1, seed=3)
    clf.fit(X, y, feature_types=["numeric"])
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1)


def test_split_alignment_missing():
    tree = TreeMSU(
        debug=False,
        feature_types=["categorical"],
        categorical_values={0: ["a", "b"]},
        n_classes=2,
    )
    # attribute dataclass init=False: assign explicitly
    tree.attribute = 0
    tree.proportion = np.array([0.5, 0.5])
    X = np.asarray([["a"], [None], ["b"]], dtype=object)
    Xd = np.array([[0], [2], [1]], dtype=int)
    y = np.array([0, 1, 1])
    w = np.array([1.0, 2.0, 1.0])
    ids = np.arange(3)
    parts = tree.split_data_msu(X, Xd, y, w, ids)
    assert len(parts) == 2
    for Xk, Xdk, yk, wk, idk in parts:
        assert len(Xk) == len(Xdk) == len(yk) == len(wk) == len(idk)
        assert (idk == 1).sum() == 1
    assert sum(part[3].sum() for part in parts) == pytest.approx(w.sum())


def test_base_tree_unknown_category_regression(data):
    X, y = data
    clf = TreeClassifierMSU(debug=False, kValue=2).fit(
        X, y, feature_types=["categorical"] * 2
    )
    # An unseen value at the first splitting attribute uses the root prior.
    assert clf.tree.attribute >= 0
    row = X[0].copy()
    row[clf.tree.attribute] = "unknown"
    expected = np.bincount(y) / len(y)
    np.testing.assert_allclose(clf.predict_proba([row])[0], expected)
