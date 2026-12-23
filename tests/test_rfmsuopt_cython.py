# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify Cython and Python RFMSUOPT with identical inputs."""

import pickle
import unittest
from unittest.mock import patch
import numpy as np
from sklearn.datasets import load_iris

from rfmsu.random_forest_msu_opt import RandomForestMSUOPT
from rfmsu.random_forest_msu_opt_cy import (
    RandomForestMSUOPTCY,
    RandomForestMSUOPTCYFast,
)
from rfmsu.random_tree_msu_opt import TreeMSUOPT
from rfmsu.random_tree_msu_opt_cy import (
    TreeMSUOPTCY,
    TreeMSUOPTCYFast,
    CYTHON_AVAILABLE,
)
from rfmsu import random_tree_msu_opt_cy as cy


def signature(n):
    def arr(x):
        return None if x is None else np.asarray(x).tolist()

    split = float(n.splitPoint)
    return (
        int(n.attribute),
        None if np.isnan(split) else split,
        arr(n.msu_subset),
        arr(n.classDistribution),
        arr(n.proportion),
        n.n_msu_columns_discretized_,
        n.n_msu_numeric_discretizations_,
        None if n.treeNodes is None else tuple(signature(c) for c in n.treeNodes),
    )


def walk(n):
    yield n
    if n.treeNodes is not None:
        for c in n.treeNodes:
            yield from walk(c)


def distribution(cls, X, y, w, n_classes):
    obj = cls(feature_types=["numeric"], n_classes=n_classes)
    props, dists = [None], [None]
    threshold = obj.distribution(props, dists, 0, X, y, w)
    return threshold, props[0], dists[0], obj.last_sorted_indices, obj.last_sorted_att


@unittest.skipUnless(CYTHON_AVAILABLE, "Optional Cython extension not built")
class CythonTests(unittest.TestCase):
    def assert_distribution_equal(self, X, y, w, n_classes):
        ref = distribution(TreeMSUOPT, X, y, w, n_classes)
        for cls in (TreeMSUOPTCY, TreeMSUOPTCYFast):
            result = distribution(cls, X, y, w, n_classes)
            for a, b in zip(ref, result):
                np.testing.assert_equal(a, b, err_msg=cls.__name__)

    def test_numeric_randomized(self):
        rng = np.random.default_rng(20261222)
        for i in range(500):
            n, classes = int(rng.integers(2, 100)), int(rng.integers(1, 17))
            X = (
                rng.normal(size=(n, 1))
                if i % 2
                else rng.integers(-7, 8, size=(n, 1)).astype(float)
            )
            X = X.astype(object)
            X[::11, 0] = np.nan
            X[::17, 0] = None
            if i % 3 == 0:
                X[0, 0] = "nan"
            y = rng.integers(0, classes, n, dtype=np.int64)
            w = (
                rng.uniform(0.001, 4, n)
                if i % 2
                else rng.integers(0, 5, n).astype(float)
            )
            w[::9] = 0
            with self.subTest(case=i):
                self.assert_distribution_equal(X, y, w, classes)

    def test_joint_counts_and_entropy_exact(self):
        from rfmsu import stat_utils, mstat_utils
        from rfmsu.random_tree_msu_opt import _NodeDiscretizationOPT
        from rfmsu.random_tree_msu_opt_cy import _NodeDiscretizationOPTCY

        rng = np.random.default_rng(42)
        for i in range(500):
            n, k = int(rng.integers(1, 200)), int(rng.integers(1, 15))
            joint = rng.integers(
                -2, int(rng.integers(1, 10)), size=(n, k), dtype=np.int64
            )
            order = np.lexsort(joint.T[::-1])
            counts = cy._opt_kernels.count_sorted_rows(joint, order)
            _, expected = np.unique(joint, axis=0, return_counts=True)
            np.testing.assert_array_equal(expected, counts)
            self.assertEqual(
                stat_utils.entropy_fromhistogram(counts),
                mstat_utils._joint_entropy_columns(joint),
            )
        X = rng.normal(size=(30, 4))
        y = rng.integers(0, 3, 30)
        params = dict(n_classes=3, feature_types=["numeric"] * 4)
        ref = _NodeDiscretizationOPT(TreeMSUOPT(**params), X, y)
        opt = _NodeDiscretizationOPTCY(TreeMSUOPTCY(**params), X, y)
        for subset in ([0], [1, 2], [1, 0, 1, 2], [0, 0, 0], [2, 0], []):
            self.assertEqual(ref.score(y, subset), opt.score(y, subset))

    def test_constant_missing_zero_weight_and_midpoint(self):
        y = np.array([0, 1, 0, 1])
        for X in (
            np.zeros((4, 1)),
            np.full((4, 1), np.nan),
            np.array([1.0, np.nextafter(1.0, np.inf), 2.0, 3.0])[:, None],
            np.array([-np.inf, 0.0, 1.0, np.inf])[:, None],
            np.array([None, 0.0, 1.0, "nan"], dtype=object)[:, None],
        ):
            for w in (np.ones(4), np.zeros(4), np.array([0.1, 1.2, 3.4, 0.5])):
                with self.subTest(X=X, weights=w):
                    self.assert_distribution_equal(X, y, w, 2)

    def test_near_tie_uses_reference_gain(self):
        node = TreeMSUOPT(n_classes=2)
        col = np.arange(3, dtype=float)
        labels = np.array([0, 1, 0], dtype=np.int64)
        w = np.ones(3)
        with patch.object(node, "gain", wraps=node.gain) as gain:
            result = cy._opt_kernels.scan_numeric(
                col, labels, w, 3, 2, node.prior_val, gain, True
            )
            self.assertEqual(gain.call_count, 2)
        ref = cy._opt_kernels.scan_numeric(
            col, labels, w, 3, 2, node.prior_val, node.gain, False
        )
        np.testing.assert_equal(result[0], ref[0])
        np.testing.assert_array_equal(result[1], ref[1])

    def test_extension_is_executed_and_fallback_works(self):
        X = np.arange(12, dtype=float)[:, None]
        y = np.arange(12) % 3
        w = np.ones(12)
        with patch.object(
            cy._opt_kernels, "scan_numeric", wraps=cy._opt_kernels.scan_numeric
        ) as scan:
            self.assert_distribution_equal(X, y, w, 3)
            self.assertEqual(scan.call_count, 2)
            self.assertFalse(scan.call_args_list[0].args[-1])
            self.assertTrue(scan.call_args_list[1].args[-1])
        with patch.object(cy, "CYTHON_AVAILABLE", False):
            self.assert_distribution_equal(X, y, w, 3)

    def compare_forests(self, ref, opt, X, node_type):
        np.testing.assert_array_equal(ref.predict(X), opt.predict(X))
        np.testing.assert_array_equal(ref.predict_proba(X), opt.predict_proba(X))
        self.assertEqual(
            [signature(e.tree) for e in ref.estimators_],
            [signature(e.tree) for e in opt.estimators_],
        )
        self.assertEqual(ref.get_params(), opt.get_params())
        for a, b in zip(ref.bootstrap_indices_, opt.bootstrap_indices_):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(ref.bootstrap_counts_, opt.bootstrap_counts_):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(ref.estimators_, opt.estimators_):
            np.testing.assert_array_equal(a.impurityDecreasees, b.impurityDecreasees)
            self.assertTrue(all(isinstance(n, node_type) for n in walk(b.tree)))
        np.testing.assert_equal(ref.oob_score_, opt.oob_score_)
        np.testing.assert_array_equal(
            ref.oob_decision_function_, opt.oob_decision_function_
        )

    def test_forest_weights_modes_pickle(self):
        X = np.tile(
            np.array(
                [
                    [0.0, "b", 7.0],
                    [1.0, "a", 9.0],
                    [2.0, None, 2.0],
                    [3.0, "c", 2.0],
                    [np.nan, "a", 1.0],
                    [5.0, np.nan, 0.0],
                    [6.0, "c", 0.0],
                    [None, "b", 2.0],
                ],
                dtype=object,
            ),
            (4, 1),
        )
        y = np.tile(np.array([0, 0, 1, 1, 2, 1, 2, 2]), 4)
        w = np.random.default_rng(42).uniform(0.1, 2, len(y))
        w[::9] = 0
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
                    fit_args = dict(
                        feature_types=["numeric", "categorical", "real"],
                        sample_weight=w,
                    )
                    ref = RandomForestMSUOPT(**params).fit(X, y, **fit_args)
                    for cls, node in (
                        (RandomForestMSUOPTCY, TreeMSUOPTCY),
                        (RandomForestMSUOPTCYFast, TreeMSUOPTCYFast),
                    ):
                        opt = cls(**params).fit(X, y, **fit_args)
                        self.compare_forests(ref, opt, X, node)
                        self.compare_forests(
                            ref, pickle.loads(pickle.dumps(opt)), X, node
                        )

    def test_parallel(self):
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
                ref = RandomForestMSUOPT(**params).fit(X, y)
                for cls, node in (
                    (RandomForestMSUOPTCY, TreeMSUOPTCY),
                    (RandomForestMSUOPTCYFast, TreeMSUOPTCYFast),
                ):
                    self.compare_forests(ref, cls(**params).fit(X, y), X, node)


if __name__ == "__main__":
    unittest.main()
