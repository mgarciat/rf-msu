# SPDX-License-Identifier: GPL-3.0-or-later

"""Weighted split, induction and reporting checks for the native RF module."""

import contextlib
import io
import random
import unittest

import numpy as np
from rfmsu.random_forest import RandomForest, Tree, TreeClassifier


class DistributionTests(unittest.TestCase):
    def test_numeric_distribution_and_partition_with_missing_weights(self):
        node = Tree(debug=False, feature_types=["numeric"], n_classes=2)
        X = np.array([[4], [np.nan], [0], [2], [4], [0]], dtype=object)
        y = np.array([1, 1, 0, 0, 1, 0])
        w = np.array([3., 4., 1., 2., 1., 2.])
        props, dists = [None], [None]
        cut = node.distribution(props, dists, 0, X, y, w)

        self.assertAlmostEqual(cut, 3.)
        np.testing.assert_allclose(props[0], [5 / 9, 4 / 9])
        expected = [[5, 20 / 9], [0, 4 + 16 / 9]]
        np.testing.assert_allclose(dists[0], expected)
        np.testing.assert_allclose(dists[0].sum(axis=0), [5, 8])
        node.attribute, node.splitPoint = 0, cut
        node.proportion = props[0]
        parts = node.split_data(X, y, w)
        for (Xk, yk, wk), row in zip(parts, expected):
            self.assertEqual(len(Xk), len(yk))
            np.testing.assert_allclose(
                np.bincount(yk, weights=wk, minlength=2), row
            )
        self.assertAlmostEqual(sum(p[2].sum() for p in parts), w.sum())

    def test_categorical_distribution_skips_zero_weight_branch(self):
        node = Tree(
            debug=False, feature_types=["categorical"], n_classes=2,
            categorical_values={0: ["a", "b", "c"]},
        )
        X = np.array([["a"], ["b"], [None], ["a"]], dtype=object)
        y = np.array([0, 1, 1, 1])
        w = np.array([1., 3., 2., 2.])
        props, dists = [None], [None]
        self.assertTrue(np.isnan(node.distribution(props, dists, 0, X, y, w)))
        np.testing.assert_allclose(props[0], [.5, .5, 0.])
        np.testing.assert_allclose(dists[0], [[1, 3], [0, 4], [0, 0]])
        node.attribute, node.proportion = 0, props[0]
        parts = node.split_data(X, y, w)
        self.assertEqual(parts[2][0].shape, (0, 1))
        self.assertEqual(parts[2][1].shape, (0,))
        self.assertEqual(parts[2][2].shape, (0,))
        for (_, yk, wk), expected in zip(parts, dists[0]):
            np.testing.assert_allclose(
                np.bincount(yk, weights=wk, minlength=2), expected
            )

    def test_all_missing_values_use_uniform_branch_proportions(self):
        for kind, values in [
            ("numeric", {0: []}),
            ("categorical", {0: ["a", "b"]}),
        ]:
            with self.subTest(kind=kind):
                node = Tree(
                    debug=False, feature_types=[kind], n_classes=2,
                    categorical_values=values,
                )
                props, dists = [None], [None]
                X = np.array([[None], [np.nan]], dtype=object)
                cut = node.distribution(props, dists, 0, X, [0, 1], [2., 4.])
                self.assertTrue(np.isnan(cut))
                np.testing.assert_allclose(props[0], [.5, .5])
                np.testing.assert_allclose(dists[0], [[1, 2], [1, 2]])

    def test_adjacent_floats_have_a_valid_separating_threshold(self):
        lo = 1.
        hi = np.nextafter(lo, np.inf)
        X = np.array([[hi], [lo]], dtype=object)
        node = Tree(debug=False, feature_types=["real"], n_classes=2)
        props, dists = [None], [None]
        cut = node.distribution(props, dists, 0, X, [1, 0], [3., 2.])
        self.assertTrue(lo < cut <= hi)
        np.testing.assert_allclose(dists[0], [[2, 0], [0, 3]])
        node.attribute, node.splitPoint, node.proportion = 0, cut, props[0]
        left, right = node.split_data(X, [1, 0], [3., 2.])
        np.testing.assert_array_equal(left[1], [0])
        np.testing.assert_array_equal(right[1], [1])

    def test_distribution_rejects_invalid_configuration(self):
        cases = [
            ({"feature_types": None}, [[1]], [1], "feature_types"),
            ({"n_classes": None}, [[1]], [1], "n_classes"),
            ({"feature_types": ["other"]}, [[1]], [1], "Tipo de atributo"),
            ({"feature_types": ["categorical"]}, [["a"]], [1],
             "categorical_values"),
            ({"feature_types": ["categorical"],
              "categorical_values": {0: ["a"]}}, [["b"]], [1], "desconocido"),
            ({}, [[1]], [], "weights"),
        ]
        for changes, X, w, match in cases:
            with self.subTest(changes=changes, match=match):
                node = Tree(debug=False, feature_types=["numeric"], n_classes=2)
                for key, value in changes.items():
                    setattr(node, key, value)
                with self.assertRaisesRegex(ValueError, match):
                    node.distribution([None], [None], 0, X, [0], w)

    def test_split_rejects_invalid_inputs_and_state(self):
        for attr, props, w, match in [
            (0, [1.], [], "weights"),
            (-1, [1.], [1.], "attribute"),
            (0, None, [1.], "proportion"),
        ]:
            with self.subTest(match=match):
                node = Tree(debug=False, feature_types=["categorical"])
                node.attribute, node.proportion = attr, props
                with self.assertRaisesRegex(ValueError, match):
                    node.split_data([["a"]], [0], w)
        node = Tree(
            debug=False, feature_types=["categorical"],
            categorical_values={0: ["a"]},
        )
        node.attribute, node.proportion = 0, [1.]
        with self.assertRaisesRegex(ValueError, "desconocido"):
            node.split_data([["b"]], [0], [1.])
        node.feature_types = ["other"]
        with self.assertRaisesRegex(ValueError, "Tipo de atributo"):
            node.split_data([["a"]], [0], [1.])

    def test_missing_child_and_zero_proportion_fallback(self):
        root = Tree(
            debug=False, feature_types=["categorical"], n_classes=2,
            categorical_values={0: ["left", "empty", "unused"]},
        )
        child = Tree(debug=False, n_classes=2)
        child.classDistribution = np.array([0., 4.])
        root.attribute = 0
        root.treeNodes = [child, None, None]
        root.classDistribution = np.array([3., 1.])
        root.proportion = np.array([.5, .5, 0.])

        np.testing.assert_allclose(
            root.distribution_for_instance([None]), [.375, .625]
        )
        np.testing.assert_allclose(
            root.distribution_for_instance(["empty"]), [.75, .25]
        )
        root.proportion = np.zeros(3)
        np.testing.assert_allclose(
            root.distribution_for_instance([None]), [.75, .25]
        )
        root.proportion = None
        np.testing.assert_allclose(
            root.distribution_for_instance([None]), [.75, .25]
        )
        self.assertEqual(root.used_attributes(), {0})
        self.assertEqual(root.num_nodes(), 2)
        self.assertEqual(root.num_leaves(), 1)

    def test_normalization_and_empty_distribution_contract(self):
        node = Tree(debug=False, n_classes=3)
        counts = np.array([2., 1., 1.])
        np.testing.assert_allclose(
            node._normalized_distribution(counts), [.5, .25, .25]
        )
        np.testing.assert_array_equal(counts, [2, 1, 1])
        np.testing.assert_allclose(
            node._normalized_distribution(np.zeros(3)), [1 / 3] * 3
        )
        # None is the native empty-leaf sentinel, not a probability estimate.
        np.testing.assert_array_equal(node._normalized_distribution(None), [0] * 3)
        with self.assertRaisesRegex(ValueError, "vector 1D"):
            node._normalized_distribution(np.zeros((1, 3)))
        with self.assertRaisesRegex(ValueError, "1D"):
            node.distribution_for_instance([[1]])


class InductionTests(unittest.TestCase):
    def test_constant_or_insufficient_weight_node_uses_weighted_prior(self):
        y = [0, 1, 1, 0]
        weights = [1., 2., 3., 1.]
        for X, min_num in [
            ([[1], [1], [1], [1]], 1.),
            ([[0], [1], [2], [3]], 4.),
        ]:
            with self.subTest(min_num=min_num):
                model = TreeClassifier(debug=False, minNum=min_num).fit(
                    X, y, sample_weight=weights
                )
                self.assertEqual(model.num_nodes(), 1)
                self.assertEqual(model.num_leaves(), 1)
                self.assertEqual(model.used_attributes(), set())
                np.testing.assert_allclose(
                    model.predict_proba([[1], [9]]), [[2 / 7, 5 / 7]] * 2
                )

    def test_maximum_depth_preserves_weighted_child_distributions(self):
        X = np.repeat([0., 1., 2.], 2).reshape(-1, 1)
        y = np.array([0, 0, 1, 1, 0, 0])
        w = np.array([1., 2., 3., 4., 1., 2.])
        model = TreeClassifier(debug=False, maxDepth=1, kValue=1).fit(
            X, y, sample_weight=w
        )
        self.assertEqual(model.num_nodes(), 3)
        self.assertEqual(model.num_leaves(), 2)
        cut = model.tree.splitPoint
        expected = np.zeros((len(y), 2))
        for mask in (X[:, 0] < cut, X[:, 0] >= cut):
            counts = np.bincount(y[mask], weights=w[mask], minlength=2)
            expected[mask] = counts / counts.sum()
        np.testing.assert_allclose(model.predict_proba(X), expected)

    def test_tied_features_use_configured_tie_policy(self):
        X = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
        y = np.array([0, 0, 1, 1])
        for ties, expected in [(False, 0), (True, random.Random(0).randrange(2))]:
            with self.subTest(random_ties=ties):
                model = TreeClassifier(
                    debug=False, seed=0, kValue=2, breakTiesRandomly=ties
                ).fit(X, y)
                self.assertEqual(model.tree.attribute, expected)
                np.testing.assert_array_equal(model.predict(X), y)

    def test_debug_diagnostics_do_not_change_predictions_or_bootstrap(self):
        X = np.repeat([0., 2.], 6).reshape(-1, 1)
        y = np.repeat(["low", "high"], 6)
        kwargs = dict(numIterations=3, kValue=1, seed=2,
                      computeAttributeImportance=True)
        quiet = RandomForest(debug=False, **kwargs).fit(X, y)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            verbose = RandomForest(debug=True, **kwargs).fit(X, y)
        self.assertIn("DEBUG RandomForest.fit()", buffer.getvalue())
        self.assertIn("Creating leaf node", buffer.getvalue())
        np.testing.assert_allclose(verbose.predict_proba(X), quiet.predict_proba(X))
        for a, b in zip(verbose.bootstrap_counts_, quiet.bootstrap_counts_):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(verbose.compute_average_metrics(),
                         quiet.compute_average_metrics())

    def test_reporting_uses_real_split_and_class_labels(self):
        X = [[0.], [0.], [3.], [3.]]
        y = ["low", "low", "high", "high"]
        model = TreeClassifier(debug=False, kValue=1).fit(
            X, y, feature_names=["signal"]
        )
        text = model.to_string()
        self.assertIn("signal < 1.5 : low (2.00/0.00)", text)
        self.assertIn("signal >= 1.5 : high (2.00/0.00)", text)
        self.assertIn("Size of the tree : 3", text)
        self.assertIn("Number of leaves : 2", text)
        self.assertEqual(model.used_attribute_names(), ["signal"])
        np.testing.assert_allclose(model.predict_proba([0.]), [[0, 1]])
        np.testing.assert_array_equal(model.predict(X), y)

    def test_classifier_rejects_unfitted_operations(self):
        model = TreeClassifier(debug=False)
        methods = [
            model.num_nodes, model.num_leaves, model.used_attributes,
            model.to_string, lambda: model.distribution_for_instance([1]),
            lambda: model.predict_proba([[1]]),
        ]
        for method in methods:
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, "entrenado"):
                    method()

    def test_classifier_rejects_mismatched_metadata_and_shapes(self):
        X, y = [[0], [1]], [0, 1]
        cases = [
            ([0, 1], y, {}, "2D"),
            (X, [[0], [1]], {}, "1D"),
            (X, [0], {}, "instancias"),
            (X, y, {"sample_weight": [1.]}, "sample_weight"),
            (X, y, {"feature_types": []}, "feature_types"),
            (X, y, {"feature_names": []}, "feature_names"),
        ]
        for x_bad, y_bad, kwargs, match in cases:
            with self.subTest(match=match):
                with self.assertRaisesRegex(ValueError, match):
                    TreeClassifier(debug=False).fit(x_bad, y_bad, **kwargs)

    def test_single_observation_forest_has_no_oob_estimate(self):
        model = RandomForest(
            numIterations=3, seed=0, calcOutOfBag=True,
            computeAttributeImportance=True,
        ).fit([[1.]], ["only"])
        self.assertTrue(np.isnan(model.oob_score_))
        self.assertTrue(np.isnan(model.oob_decision_function_).all())
        np.testing.assert_allclose(model.predict_proba([[1.], [2.]]), [[1], [1]])
        avg, counts = model.compute_average_impurity_decrease_per_attribute()
        np.testing.assert_array_equal(avg, [0])
        np.testing.assert_array_equal(counts, [0])
        np.testing.assert_array_equal(model.computeAverageMetrics(),
                                      [0, 0, 0, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
