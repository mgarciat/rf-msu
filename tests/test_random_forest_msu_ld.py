# SPDX-License-Identifier: GPL-3.0-or-later
"""Equivalence and on-demand behavior of RFMSU-LD."""

import pickle
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rfmsu import (
    RandomForestMSUBase, RandomForestMSULD, TreeClassifierMSU, TreeClassifierMSULD,
    TreeMSU, TreeMSULD, RFMSUBaseClassifier, RFMSULDClassifier,
)
from rfmsu.sklearn import (
    RandomForestMSUBase as SklearnMSU,
    RandomForestMSULD as SklearnMSULD,
    TreeClassifierMSULD as SklearnTreeMSULD,
)
from rfmsu.random_tree_msu_ld import _NodeDiscretization


def assert_node_equal(a, b):
    """Compare native trees exactly, including their recursive state."""
    assert type(a) is TreeMSU
    assert type(b) is TreeMSULD
    for name in (
        "attribute", "splitPoint", "proportion", "classDistribution",
        "msu_subset", "weights", "impurityDecreasees",
    ):
        left, right = getattr(a, name), getattr(b, name)
        if left is None or right is None:
            assert left is right, name
        else:
            np.testing.assert_array_equal(left, right, err_msg=name)
    if a.treeNodes is None or b.treeNodes is None:
        assert a.treeNodes is b.treeNodes
    else:
        assert len(a.treeNodes) == len(b.treeNodes)
        for left, right in zip(a.treeNodes, b.treeNodes):
            assert_node_equal(left, right)


def assert_forests_equal(a, b, X_test):
    np.testing.assert_array_equal(a.classes_, b.classes_)
    np.testing.assert_array_equal(a.predict(X_test), b.predict(X_test))
    np.testing.assert_array_equal(a.predict_proba(X_test), b.predict_proba(X_test))
    assert len(a.estimators_) == len(b.estimators_)
    for left, right in zip(a.estimators_, b.estimators_):
        assert type(left) is TreeClassifierMSU
        assert type(right) is TreeClassifierMSULD
        assert_node_equal(left.tree, right.tree)
    for attr in ("bootstrap_indices_", "bootstrap_counts_"):
        for left, right in zip(getattr(a, attr), getattr(b, attr)):
            np.testing.assert_array_equal(left, right)
    if a.calcOutOfBag:
        np.testing.assert_array_equal(a.oob_score_, b.oob_score_)
        np.testing.assert_array_equal(
            a.oob_decision_function_, b.oob_decision_function_,
        )
    for left, right in zip(
        a.compute_average_impurity_decrease_per_attribute(),
        b.compute_average_impurity_decrease_per_attribute(),
    ):
        np.testing.assert_array_equal(left, right)


def iter_nodes(root):
    yield root
    for child in root.treeNodes or ():
        yield from iter_nodes(child)


class LazyDiscretizationTests(unittest.TestCase):
    def test_exact_column_encoding_and_repeated_features(self):
        X = np.array([
            [0., "a", 9.], [1., "b", 9.], [2., None, 9.],
            [3., "a", 9.], [4., "b", 9.], [np.nan, "a", 9.],
        ], dtype=object)
        y = np.array([0, 0, 1, 1, 1, 0])
        types = ["numeric", "categorical", "real"]
        eager = TreeMSU(feature_types=types)
        lazy = TreeMSULD(feature_types=types)
        expected = eager._discretize_msu_for_node(X, y)
        cache = lazy._discretize_msu_for_node(X, y)
        assert isinstance(cache, _NodeDiscretization)
        assert not cache.columns
        assert lazy.n_msu_columns_discretized_ == 0
        for indices in ([1], [1, 0], [1, 0, 1], [0, 0, 1]):
            actual = lazy._msu_score(cache, y, indices)
            self.assertEqual(actual, eager._msu_score(expected, y, indices))
        self.assertEqual(set(cache.columns), {0, 1})
        self.assertEqual(lazy.n_msu_columns_discretized_, 2)
        self.assertEqual(lazy.n_msu_numeric_discretizations_, 1)
        for index in (0, 1):
            np.testing.assert_array_equal(cache.column(index), expected[:, index])
        self.assertEqual(lazy._msu_score(cache, y, []), 0.0)

    def test_pure_node_no_discretization(self):
        X = np.arange(60).reshape(10, 6)
        model = TreeClassifierMSULD(debug=False)
        model.fit(X, np.zeros(10, dtype=int))
        assert model.tree.attribute == -1
        assert model.tree.n_msu_columns_discretized_ == 0

    def test_invalid_candidates_are_not_discretized(self):
        # Every candidate has a constant value and cannot create a split.
        X = np.ones((12, 100))
        y = np.arange(12) % 2
        model = TreeClassifierMSULD(debug=False, kValue=1)
        model.fit(X, y)
        self.assertEqual(model.tree.attribute, -1)
        self.assertEqual(model.tree.n_msu_columns_discretized_, 0)

    def test_node_local_cache_does_not_evaluate_unused_columns(self):
        y = np.arange(24) % 2
        X = np.tile(y[:, None], (1, 160)).astype(float)
        # One valid informative candidate is enough, and no depth > 1 is needed.
        a = TreeClassifierMSU(debug=False, seed=1, kValue=1, maxDepth=1)
        b = TreeClassifierMSULD(debug=False, seed=1, kValue=1, maxDepth=1)
        a.fit(X, y)
        b.fit(X, y)
        assert_node_equal(a.tree, b.tree)
        self.assertEqual(b.tree.n_msu_columns_discretized_, 1)
        self.assertEqual(b.tree.n_msu_numeric_discretizations_, 1)
        # No training cache is persisted in the fitted nodes.
        for node in iter_nodes(b.tree):
            assert not any(
                isinstance(v, _NodeDiscretization) for v in vars(node).values()
            )

    def test_real_classification_datasets(self):
        for loader in (load_iris, load_wine, load_breast_cancer):
            X, y = loader(return_X_y=True)
            test = np.arange(0, len(y), 4)
            train = np.setdiff1d(np.arange(len(y)), test)
            for mode in ("sample", "weighted"):
                with self.subTest(dataset=loader.__name__, mode=mode):
                    common = dict(
                        numIterations=6, seed=1, kValue=0,
                        bootstrap_mode=mode, calcOutOfBag=True,
                        computeAttributeImportance=True,
                    )
                    a, b = RandomForestMSUBase(**common), RandomForestMSULD(**common)
                    a.fit(X[train], y[train])
                    b.fit(X[train], y[train])
                    assert_forests_equal(a, b, X[test])

    def test_seed_ties_weights_and_candidate_counts(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(45, 16))
        X[:, 1] = X[:, 0]
        y = (X[:, 0] + X[:, 2] > 0).astype(int)
        weights = rng.integers(0, 5, size=len(y)) / 2
        for mode in ("sample", "weighted"):
            for seed, k, ties, majority in ((2, 1, True, True), (3, 16, False, False)):
                with self.subTest(mode=mode, seed=seed):
                    common = dict(
                        numIterations=4, seed=seed, kValue=k,
                        bootstrap_mode=mode, breakTiesRandomly=ties,
                        majority_vote=majority, bagSizePercent=80, maxDepth=3,
                        computeAttributeImportance=True,
                    )
                    a, b = RandomForestMSUBase(**common), RandomForestMSULD(**common)
                    a.fit(X, y, sample_weight=weights)
                    b.fit(X, y, sample_weight=weights)
                    assert_forests_equal(a, b, X)

    def test_native_mixed_and_missing_values(self):
        X = np.array([
            ["red", 0.1, 0], ["blue", 0.2, 1], ["red", np.nan, 0],
            ["green", 1.0, 1], ["blue", 1.1, 0], [None, 1.0, 1],
            ["red", 0.0, 0], ["green", 1.2, 1], ["blue", 0.3, 0],
        ] * 4, dtype=object)
        y = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0] * 4)
        types = ["categorical", "numeric", "categorical"]
        test = np.array([["unknown", 0.1, 0], [None, np.nan, 1]], dtype=object)
        for mode in ("sample", "weighted"):
            with self.subTest(mode=mode):
                common = dict(
                    numIterations=6, seed=5, kValue=2,
                    bootstrap_mode=mode, computeAttributeImportance=True,
                )
                a, b = RandomForestMSUBase(**common), RandomForestMSULD(**common)
                a.fit(X, y, feature_types=types)
                b.fit(X, y, feature_types=types)
                assert_forests_equal(a, b, np.vstack([X, test]))

    def test_global_and_precomputed_modes(self):
        X, y = load_iris(return_X_y=True)
        discrete, _ = TreeClassifierMSU().prepare_msu_discrete(X, y)
        for supplied in (None, discrete):
            for mode in ("sample", "weighted"):
                with self.subTest(precomputed=supplied is not None, mode=mode):
                    common = dict(
                        numIterations=4, seed=1, bootstrap_mode=mode,
                        rediscretize_msu_per_node=False,
                        computeAttributeImportance=True,
                    )
                    a, b = RandomForestMSUBase(**common), RandomForestMSULD(**common)
                    a.fit(X, y, X_msu_discrete=supplied)
                    with patch.object(
                        TreeMSULD, "_discretize_msu_for_node",
                        side_effect=AssertionError("Unexpected local discretization"),
                    ):
                        b.fit(X, y, X_msu_discrete=supplied)
                    assert_forests_equal(a, b, X)
                    np.testing.assert_array_equal(a.X_msu_discrete_, b.X_msu_discrete_)

    def test_parallel_reproducibility(self):
        X, y = load_iris(return_X_y=True)
        for mode in ("sample", "weighted"):
            common = dict(numIterations=4, seed=1, bootstrap_mode=mode)
            a = RandomForestMSULD(**common).fit(X, y)
            for backend in ("loky", "threading"):
                with self.subTest(mode=mode, backend=backend):
                    b = RandomForestMSULD(
                        **common, n_jobs=2, parallel_backend=backend,
                    ).fit(X, y)
                    np.testing.assert_array_equal(
                        a.predict_proba(X), b.predict_proba(X),
                    )
                    for left, right in zip(a.estimators_, b.estimators_):
                        self.assertEqual(left.num_nodes(), right.num_nodes())
                        self.assertEqual(
                            left.used_attributes(), right.used_attributes(),
                        )

    def test_sklearn_interface_clone_pipeline_refit_and_pickle(self):
        self.assertIs(RFMSUBaseClassifier, SklearnMSU)
        self.assertIs(RFMSULDClassifier, SklearnMSULD)
        X, y = load_iris(return_X_y=True)
        old = SklearnMSU(numIterations=5, seed=3).fit(X, y)
        new = clone(SklearnMSULD(numIterations=5, seed=3)).fit(X, y)
        np.testing.assert_array_equal(old.predict_proba(X), new.predict_proba(X))
        restored = pickle.loads(pickle.dumps(new))
        np.testing.assert_array_equal(restored.predict_proba(X), new.predict_proba(X))
        pipeline = make_pipeline(StandardScaler(), SklearnMSULD(numIterations=3))
        search = GridSearchCV(pipeline, {"randomforestmsuld__kValue": [1, 2]}, cv=2)
        search.fit(X, y)
        self.assertEqual(len(search.predict(X)), len(y))
        for model in (restored, SklearnTreeMSULD()):
            model.fit(X[:, :2], y)
            self.assertEqual(model.n_features_in_, 2)
            self.assertEqual(len(model.predict(X[:, :2])), len(y))


if __name__ == "__main__":
    unittest.main()
