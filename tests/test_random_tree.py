# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit tests for random_tree.py. Run: python -m pytest -v tests/test_random_tree.py."""

import random
import numpy as np
import pytest
from rfmsu.random_tree import Tree, TreeClassifier


def numeric_data():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=object)
    y = np.array(["a"] * 3 + ["b"] * 3)
    return X, y


def trained(**kwargs):
    X, y = numeric_data()
    return TreeClassifier(debug=False, **kwargs).fit(X, y)


@pytest.mark.parametrize(
    "a,b,greater,equal",
    [(2, 1, True, False), (1, 1, False, True), (1 + 1e-7, 1, False, True)],
)
def test_weka_tolerance(a, b, greater, equal):
    assert Tree.weka_gr(a, b) == greater
    assert Tree.weka_eq(a, b) == equal


@pytest.mark.parametrize(
    "value,missing", [(None, True), (np.nan, True), (3.0, False), ("blue", False)]
)
def test_missing(value, missing):
    assert Tree.is_missing_value(value) == missing
    assert TreeClassifier.is_missing_value(value) == missing


def test_entropy_prior_and_gain():
    node = Tree(debug=False)
    dist = np.array([[2.0, 0.0], [0.0, 2.0]])
    assert node.prior_val(dist) == pytest.approx(1)
    assert node.gain(dist, 1) == pytest.approx(1)


def test_distribution_numeric_and_missing():
    node = Tree(debug=False, feature_types=["numeric"], n_classes=2)
    X = np.array([[0.0], [1.0], [2.0], [3.0], [np.nan]], dtype=object)
    y = np.array([0, 0, 1, 1, 0])
    w = np.ones(5)
    props = [None]
    dists = [None]
    cut = node.distribution(props, dists, 0, X, y, w)
    assert cut == pytest.approx(1.5)
    np.testing.assert_allclose(props[0], [0.5, 0.5])
    np.testing.assert_allclose(dists[0].sum(axis=0), [3, 2])
    assert node.last_sorted_att == 0


def test_distribution_categorical_and_missing():
    node = Tree(
        debug=False,
        feature_types=["categorical"],
        categorical_values={0: ["a", "b"]},
        n_classes=2,
    )
    X = np.array([["a"], ["b"], [None]], dtype=object)
    props = [None]
    dists = [None]
    cut = node.distribution(props, dists, 0, X, [0, 1, 0], [1, 1, 1])
    assert np.isnan(cut)
    np.testing.assert_allclose(dists[0].sum(axis=0), [2, 1])
    np.testing.assert_allclose(props[0], [0.5, 0.5])


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"feature_types": None}, "feature_types"),
        ({"n_classes": None}, "n_classes"),
        ({"feature_types": ["wrong"]}, "Tipo de atributo"),
    ],
)
def test_distribution_invalid_configuration(changes, match):
    node = Tree(debug=False, feature_types=["numeric"], n_classes=2)
    for k, v in changes.items():
        setattr(node, k, v)
    with pytest.raises(ValueError, match=match):
        node.distribution([None], [None], 0, [[1]], [0], [1])


def test_distribution_unknown_category_and_weights():
    node = Tree(
        debug=False,
        feature_types=["categorical"],
        categorical_values={0: ["a"]},
        n_classes=1,
    )
    with pytest.raises(ValueError, match="desconocido"):
        node.distribution([None], [None], 0, [["b"]], [0], [1])
    with pytest.raises(ValueError, match="weights"):
        node.distribution([None], [None], 0, [["a"]], [0], [])


def test_distribution_no_known_observations():
    node = Tree(
        debug=False,
        feature_types=["categorical"],
        categorical_values={0: ["a", "b"]},
        n_classes=2,
    )
    props = [None]
    dists = [None]
    node.distribution(props, dists, 0, [[None]], [1], [2])
    np.testing.assert_allclose(props[0], [0.5, 0.5])
    np.testing.assert_allclose(dists[0].sum(axis=0), [0, 2])


def test_split_numeric_missing_weight_conservation():
    node = Tree(debug=False, feature_types=["numeric"], n_classes=2)
    node.attribute = 0
    node.splitPoint = 2
    node.proportion = np.array([0.25, 0.75])
    X = np.array([[0], [3], [np.nan]], dtype=object)
    parts = node.split_data(X, [0, 1, 1], [1, 2, 4])
    assert len(parts) == 2
    assert sum(w.sum() for _, _, w in parts) == pytest.approx(7)
    np.testing.assert_allclose([w.sum() for _, _, w in parts], [2, 5])


def test_split_categorical_missing_and_empty_branch():
    node = Tree(
        debug=False,
        feature_types=["categorical"],
        categorical_values={0: ["a", "b", "c"]},
        n_classes=2,
    )
    node.attribute = 0
    node.proportion = np.array([1.0, 0.0, 0.0])
    parts = node.split_data(
        np.array([["a"], [None]], dtype=object), np.array([0, 1]), np.ones(2)
    )
    assert [len(y) for _, y, _ in parts] == [2, 0, 0]


@pytest.mark.parametrize(
    "attribute,proportion,match",
    [(-1, np.array([1.0]), "attribute"), (0, None, "proportion")],
)
def test_split_invalid_state(attribute, proportion, match):
    node = Tree(debug=False, feature_types=["numeric"])
    node.attribute = attribute
    node.proportion = proportion
    with pytest.raises(ValueError, match=match):
        node.split_data([[1]], [0], [1])


def test_split_unknown_type_or_category():
    node = Tree(
        debug=False, feature_types=["categorical"], categorical_values={0: ["a"]}
    )
    node.attribute = 0
    node.proportion = np.array([1.0])
    with pytest.raises(ValueError, match="desconocido"):
        node.split_data([["b"]], [0], [1])
    node.feature_types = ["invalid"]
    with pytest.raises(ValueError, match="Tipo de atributo"):
        node.split_data([["a"]], [0], [1])


def test_normalization_and_missing_distribution():
    node = Tree(debug=False, n_classes=2)
    np.testing.assert_allclose(node._normalized_distribution([2, 3]), [0.4, 0.6])
    np.testing.assert_allclose(node._normalized_distribution([0, 0]), [0.5, 0.5])
    np.testing.assert_allclose(node._normalized_distribution(None), [0, 0])
    with pytest.raises(ValueError):
        Tree(debug=False)._normalized_distribution(None)
    with pytest.raises(ValueError):
        Tree(debug=False)._normalized_distribution([0, 0])
    with pytest.raises(ValueError):
        node._normalized_distribution([[1, 2]])


def test_classifier_numeric_fit_predict_and_summary():
    X, y = numeric_data()
    clf = trained()
    assert clf.num_nodes() >= 3
    assert clf.num_leaves() >= 2
    assert clf.used_attributes() == {0}
    assert clf.used_attribute_names() == ["att0"]
    np.testing.assert_array_equal(clf.predict(X), y)
    prob = clf.predict_proba(X)
    np.testing.assert_allclose(prob.sum(axis=1), 1)
    np.testing.assert_allclose(clf.predict_proba(X[0]).sum(axis=1), 1)
    assert "Size of the tree" in clf.to_string()
    assert "Number of leaves" in clf.tree.summary_string()
    assert "<" in clf.tree.to_string()


def test_classifier_categorical_fit_predict():
    X = np.array([["red"], ["red"], ["blue"], ["blue"]], dtype=object)
    y = np.array([0, 0, 1, 1])
    clf = TreeClassifier(debug=False).fit(
        X, y, feature_types=["categorical"], feature_names=["color"]
    )
    np.testing.assert_array_equal(clf.predict(X), y)
    assert "color =" in clf.to_string()
    assert clf.used_attribute_names() == ["color"]
    np.testing.assert_array_equal(clf.predict(X), y)


def test_classifier_constant_leaf_and_max_depth():
    X, y = numeric_data()
    clf = TreeClassifier(debug=False, maxDepth=1).fit(X, y)
    assert clf.num_leaves() >= 1
    clf2 = TreeClassifier(debug=False).fit(X, np.repeat("only", len(y)))
    assert clf2.num_nodes() == 1
    np.testing.assert_array_equal(clf2.predict(X), np.repeat("only", len(y)))


def test_classifier_sample_weight_and_k_clamp():
    X, y = numeric_data()
    clf = TreeClassifier(debug=False, kValue=100).fit(
        X, y, sample_weight=np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    )
    assert clf.kValue == 1
    assert clf.tree.weights is not None
    with pytest.raises(ValueError, match="sample_weight"):
        TreeClassifier(debug=False).fit(X, y, sample_weight=[1])


def test_fit_input_validation():
    X, y = numeric_data()
    with pytest.raises(ValueError, match="matriz 2D"):
        TreeClassifier(debug=False).fit([1, 2], y)
    with pytest.raises(ValueError, match="vector 1D"):
        TreeClassifier(debug=False).fit(X, y[:, None])
    with pytest.raises(ValueError, match="mismo número"):
        TreeClassifier(debug=False).fit(X, y[:2])
    with pytest.raises(ValueError, match="feature_types"):
        TreeClassifier(debug=False).fit(X, y, feature_types=["numeric", "real"])
    with pytest.raises(ValueError, match="feature_names"):
        TreeClassifier(debug=False).fit(X, y, feature_names=["a", "b"])


def test_predict_input_validation():
    clf = TreeClassifier(debug=False)
    for method, args in [
        ("predict_proba", ([[0]],)),
        ("num_nodes", ()),
        ("num_leaves", ()),
        ("used_attributes", ()),
        ("to_string", ()),
    ]:
        with pytest.raises(ValueError):
            getattr(clf, method)(*args)
    clf = trained()
    with pytest.raises(ValueError):
        clf.predict_proba(np.zeros((1, 1, 1)))
    with pytest.raises(ValueError):
        clf.distribution_for_instance(np.zeros((1, 1)))


def test_tree_text_leaf_and_format():
    t = Tree(debug=False, n_classes=2)
    t.classDistribution = np.array([3, 1])
    assert ": 0" in t._leaf_string()
    assert ": yes" in t._leaf_string(["yes", "no"])
    t.classDistribution = None
    assert t._leaf_string() == " : None"
    t.classDistribution = np.zeros(2)
    assert "0/0" in t._leaf_string()
    assert t._format_number(None) == "None"
    assert t._format_number(np.nan) == "NaN"
    assert t._format_number(2.50) == "2.5"
    assert t._format_number(2.00) == "2"
    assert t.num_nodes() == 1 and t.num_leaves() == 1 and not t.used_attributes()
    assert "Attributes used : None" in t.summary_string()


def test_variance_and_types():
    assert TreeClassifier.single_variance(6, 14, 3) == pytest.approx(2)
    assert TreeClassifier.single_variance(6, 14, 0) == 0
    clf = TreeClassifier(debug=False)
    X = np.array([[1, "blue"], [None, "red"], [2, "blue"]], dtype=object)
    assert clf.infer_feature_types(X) == ["numeric", "categorical"]
    assert clf.get_categorical_values(X, ["numeric", "categorical"]) == {
        1: ["blue", "red"]
    }


def test_weighted_root_probabilities():
    X, y = numeric_data()
    clf = TreeClassifier(debug=False, minNum=100).fit(
        X, y, sample_weight=[1, 1, 1, 3, 3, 3]
    )
    np.testing.assert_allclose(clf.predict_proba([[1]]), [[0.25, 0.75]])


def test_unseen_category_uses_parent_distribution():
    X = np.array([["red"], ["red"], ["blue"], ["blue"]], dtype=object)
    y = np.array([0, 0, 1, 1])
    clf = TreeClassifier(debug=False).fit(X, y, feature_types=["categorical"])
    np.testing.assert_allclose(clf.predict_proba([["unknown"]]), [[0.5, 0.5]])


def test_missing_numeric_prediction_is_mixture():
    X, y = numeric_data()
    clf = trained()
    p = clf.predict_proba([[None]])[0]
    np.testing.assert_allclose(p, [0.5, 0.5])


def test_missing_categorical_prediction_is_mixture():
    X = np.array([["r"], ["r"], ["b"], ["b"]], dtype=object)
    y = np.array([0, 0, 1, 1])
    clf = TreeClassifier(debug=False).fit(X, y, feature_types=["categorical"])
    np.testing.assert_allclose(clf.predict_proba([[None]])[0], [0.5, 0.5])


def test_debug_training_and_explicit_k_and_impurity(capsys):
    X, y = numeric_data()
    clf = TreeClassifier(debug=True, kValue=1, computeImpurityDecreasees=False).fit(
        X, y
    )
    assert clf.impurityDecreasees is None
    assert "DEBUG fit" in capsys.readouterr().out
    assert clf.num_nodes() >= 3


def test_fit_feature_names_given_and_categorical_numeric_sort():
    X = np.array([["2"], ["10"], ["2"], ["10"]], dtype=object)
    y = np.array([0, 1, 0, 1])
    clf = TreeClassifier(debug=False).fit(
        X, y, feature_types=["categorical"], feature_names=["code"]
    )
    assert clf.categorical_values[0] == ["2", "10"]
    assert clf.feature_names == ["code"]


def test_category_detection_missing_values():
    clf = TreeClassifier(debug=False)
    X = np.array([["red"], [None], ["blue"]], dtype=object)
    assert clf.infer_feature_types(X) == ["categorical"]
    assert clf.get_categorical_values(X, ["categorical"]) == {0: ["blue", "red"]}


def test_empty_tree_build_is_leaf():
    node = Tree(debug=False, n_classes=2, feature_types=["numeric"])
    node.build_tree(
        np.empty((0, 1), dtype=object),
        np.array([], dtype=int),
        np.array([]),
        np.array([0.0, 0.0]),
        np.array([0]),
        0.0,
        random.Random(0),
        0,
    )
    assert node.attribute == -1 and node.classDistribution is None


def test_split_weight_length_error():
    node = Tree(debug=False, feature_types=["numeric"], n_classes=2)
    node.attribute = 0
    node.proportion = np.array([0.5, 0.5])
    node.splitPoint = 1
    with pytest.raises(ValueError, match="weights"):
        node.split_data([[0], [2]], [0, 1], [1])


def test_leaf_count_and_used_attributes_handle_absent_child():
    leaf = Tree(debug=False, n_classes=2)
    leaf.classDistribution = np.array([1.0, 0.0])
    root = Tree(debug=False, n_classes=2, feature_types=["numeric"])
    root.attribute = 0
    root.splitPoint = 1.0
    root.treeNodes = [leaf, None]
    assert root.num_nodes() == 2
    assert root.num_leaves() == 1
    assert root.used_attributes() == {0}


def test_missing_child_and_unrecognized_type_prediction():
    t = Tree(debug=False, n_classes=2, feature_types=["numeric"])
    t.attribute = 0
    t.splitPoint = 1
    t.classDistribution = np.array([2.0, 2.0])
    t.proportion = np.array([0.5, 0.5])
    t.treeNodes = [None, None]
    np.testing.assert_allclose(t.distribution_for_instance([2]), [0.5, 0.5])
    np.testing.assert_allclose(t.distribution_for_instance([None]), [0.5, 0.5])
    t.feature_types = ["bad"]
    with pytest.raises(ValueError, match="Tipo de atributo"):
        t.distribution_for_instance([2])


def test_invalid_tree_print_type():
    t = Tree(debug=False, n_classes=2, feature_types=["bad"])
    t.attribute = 0
    t.treeNodes = [Tree(debug=False), Tree(debug=False)]
    with pytest.raises(ValueError, match="Tipo de atributo"):
        t.to_string()
