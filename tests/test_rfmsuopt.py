# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests: RFMSUOPT must preserve RFMSULD's mathematical behavior."""

import pickle
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.datasets import load_iris

from rfmsu import mstat_utils
from rfmsu.random_forest_msu_ld import RandomForestMSULD
from rfmsu.random_forest_msu_opt import RandomForestMSUOPT
from rfmsu.random_tree_msu_ld import TreeMSULD, _NodeDiscretization
from rfmsu.random_tree_msu_opt import TreeMSUOPT, _NodeDiscretizationOPT


def signature(node):
    def arr(x):
        return None if x is None else np.asarray(x).tolist()

    split = float(node.splitPoint)
    return (
        int(node.attribute),
        None if np.isnan(split) else split,
        arr(node.msu_subset),
        arr(node.classDistribution),
        arr(node.proportion),
        node.n_msu_columns_discretized_,
        node.n_msu_numeric_discretizations_,
        None if node.treeNodes is None else tuple(signature(c) for c in node.treeNodes),
    )


def nodes(node):
    yield node
    if node.treeNodes is not None:
        for c in node.treeNodes:
            yield from nodes(c)


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array(
            [
                [0.0, "b", 7.0],
                [0.0, "a", 9.0],
                [1.0, None, 6.0],
                [2.0, "b", 5.0],
                [3.0, "c", 2.0],
                [np.nan, "a", 1.0],
                [5.0, np.nan, 0.0],
                [6.0, "c", 0.0],
                [None, "b", 2.0],
            ],
            dtype=object,
        )
        self.y = np.array([0, 0, 1, 0, 1, 2, 1, 2, 2], dtype=np.int64)
        self.types = ["numeric", "categorical", "real"]

    def test_entropy_cache_exact_and_repeated_attributes(self):
        ref = _NodeDiscretization(
            TreeMSULD(feature_types=self.types, n_classes=3), self.X, self.y
        )
        opt = _NodeDiscretizationOPT(
            TreeMSUOPT(feature_types=self.types, n_classes=3), self.X, self.y
        )
        for subset in ([], [0], [1, 2, 1], [1, 0, 1, 2], [0, 0, 0], [2, 0]):
            self.assertEqual(ref.score(self.y, subset), opt.score(self.y, subset))
        self.assertEqual(set(opt._marginal_entropies), {0, 1, 2})
        self.assertEqual(set(opt.columns), {0, 1, 2})
        self.assertEqual(
            ref.node.n_msu_columns_discretized_, opt.node.n_msu_columns_discretized_
        )
        # Already cached one-dimensional terms must not be recomputed.
        with patch.object(
            mstat_utils,
            "_joint_entropy_columns",
            wraps=mstat_utils._joint_entropy_columns,
        ) as fun:
            opt.score(self.y, [0, 1, 0, 2])
            self.assertEqual(fun.call_count, 1)
            self.assertEqual(fun.call_args.args[0].ndim, 2)

    def test_cache_scoped_to_node_and_other_target_fallback(self):
        ref = _NodeDiscretization(
            TreeMSULD(feature_types=self.types, n_classes=3), self.X, self.y
        )
        opt = _NodeDiscretizationOPT(
            TreeMSUOPT(feature_types=self.types, n_classes=3), self.X, self.y
        )
        query = [0, 1, 0]
        self.assertEqual(ref.score(self.y, query), opt.score(self.y, query))
        other = self.y[::-1].copy()
        self.assertEqual(ref.score(other, query), opt.score(other, query))
        sub = _NodeDiscretizationOPT(
            TreeMSUOPT(feature_types=self.types, n_classes=3), self.X[2:], self.y[2:]
        )
        self.assertEqual(sub._marginal_entropies, {})
        self.assertIsNone(sub._class_entropy)
        with self.assertRaises(ValueError):
            opt.score(self.y, [3])

    def test_numeric_distribution_exact(self):
        weights = np.array([1.0, 0.4, 0.0, 0.9, 1.3, 1.5, 2.0, 0.2, 0.3])
        ref = TreeMSULD(feature_types=self.types, n_classes=3)
        opt = TreeMSUOPT(feature_types=self.types, n_classes=3)
        for att in (0, 2):
            prop1, prop2, d1, d2 = [None], [None], [None], [None]
            split1 = ref.distribution(prop1, d1, att, self.X, self.y, weights)
            split2 = opt.distribution(prop2, d2, att, self.X, self.y, weights)
            np.testing.assert_equal(split1, split2)
            np.testing.assert_array_equal(prop1[0], prop2[0])
            np.testing.assert_array_equal(d1[0], d2[0])
            np.testing.assert_array_equal(
                ref.last_sorted_indices, opt.last_sorted_indices
            )
            self.assertEqual(ref.last_sorted_att, opt.last_sorted_att)
        # Preserve original object missing handling (including an unusual
        # numeric-string NaN) instead of checking only the coerced floats.
        X = self.X.copy()
        X[0, 0] = "nan"
        p1, p2, d1, d2 = [None], [None], [None], [None]
        np.testing.assert_equal(
            ref.distribution(p1, d1, 0, X, self.y, weights),
            opt.distribution(p2, d2, 0, X, self.y, weights),
        )
        np.testing.assert_array_equal(p1[0], p2[0])
        np.testing.assert_array_equal(d1[0], d2[0])

    def test_constant_and_missing_numeric_attribute(self):
        ref = TreeMSULD(feature_types=["numeric"], n_classes=3)
        opt = TreeMSUOPT(feature_types=["numeric"], n_classes=3)
        for X in (np.zeros((9, 1)), np.full((9, 1), np.nan)):
            p1, p2, d1, d2 = [None], [None], [None], [None]
            weights = np.ones(len(self.y))
            np.testing.assert_equal(
                ref.distribution(p1, d1, 0, X, self.y, weights),
                opt.distribution(p2, d2, 0, X, self.y, weights),
            )
            np.testing.assert_array_equal(p1[0], p2[0])
            np.testing.assert_array_equal(d1[0], d2[0])
            np.testing.assert_array_equal(
                ref.last_sorted_indices, opt.last_sorted_indices
            )

    def assert_forests_equal(self, ref, opt, X):
        np.testing.assert_array_equal(ref.predict(X), opt.predict(X))
        np.testing.assert_array_equal(ref.predict_proba(X), opt.predict_proba(X))
        self.assertEqual(
            [signature(e.tree) for e in ref.estimators_],
            [signature(e.tree) for e in opt.estimators_],
        )
        for a, b in zip(ref.bootstrap_indices_, opt.bootstrap_indices_):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(ref.bootstrap_counts_, opt.bootstrap_counts_):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(ref.estimators_, opt.estimators_):
            np.testing.assert_array_equal(a.impurityDecreasees, b.impurityDecreasees)
            self.assertTrue(all(isinstance(n, TreeMSUOPT) for n in nodes(b.tree)))
        np.testing.assert_equal(ref.oob_score_, opt.oob_score_)
        np.testing.assert_array_equal(
            ref.oob_decision_function_, opt.oob_decision_function_
        )

    def test_native_forest_modes_weights_and_pickle(self):
        X = np.tile(self.X, (4, 1))
        y = np.tile(self.y, 4)
        weights = np.random.default_rng(42).uniform(0.1, 2, len(y))
        weights[::9] = 0
        for boot in ("sample", "weighted"):
            for local in (True, False):
                with self.subTest(boot=boot, local=local):
                    params = dict(
                        numIterations=4,
                        kValue=2,
                        maxDepth=4,
                        seed=42,
                        random_state=42,
                        n_jobs=1,
                        bootstrap_mode=boot,
                        rediscretize_msu_per_node=local,
                        computeAttributeImportance=True,
                        calcOutOfBag=True,
                    )
                    ref = RandomForestMSULD(**params).fit(
                        X, y, feature_types=self.types, sample_weight=weights
                    )
                    opt = RandomForestMSUOPT(**params).fit(
                        X, y, feature_types=self.types, sample_weight=weights
                    )
                    self.assert_forests_equal(ref, opt, X)
                    restored = pickle.loads(pickle.dumps(opt))
                    self.assert_forests_equal(ref, restored, X)
                    self.assertEqual(ref.get_params(), opt.get_params())

    def test_parallel_backends(self):
        X, y = load_iris(return_X_y=True)
        for backend in ("loky", "threading"):
            with self.subTest(backend=backend):
                params = dict(
                    numIterations=4,
                    kValue=3,
                    maxDepth=4,
                    seed=42,
                    n_jobs=2,
                    parallel_backend=backend,
                    computeAttributeImportance=True,
                    calcOutOfBag=True,
                )
                ref = RandomForestMSULD(**params).fit(X, y)
                opt = RandomForestMSUOPT(**params).fit(X, y)
                self.assert_forests_equal(ref, opt, X)


if __name__ == "__main__":
    unittest.main()
