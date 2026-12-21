# SPDX-License-Identifier: GPL-3.0-or-later

"""MSU-specific regression checks for aligned, weighted node induction."""

import contextlib
import io
import random
import unittest

import numpy as np
from rfmsu.random_tree_msu import TreeClassifierMSU, TreeMSU


class MSUDistributionTests(unittest.TestCase):
    def test_weighted_numeric_distribution_with_unsorted_missing_data(self):
        node = TreeMSU(debug=False, feature_types=["numeric"], n_classes=2)
        X = np.array([[4.], [np.nan], [0.], [2.], [4.], [0.]], dtype=object)
        y = np.array([1, 1, 0, 0, 1, 0])
        w = np.array([3., 4., 1., 2., 1., 2.])
        props, dists = [None], [None]
        cut = node.distribution(props, dists, 0, X, y, w)
        self.assertAlmostEqual(cut, 3.)
        np.testing.assert_allclose(props[0], [5 / 9, 4 / 9])
        np.testing.assert_allclose(dists[0], [[5, 20 / 9], [0, 4 + 16 / 9]])
        np.testing.assert_allclose(dists[0].sum(axis=0), [5, 8])

    def test_all_missing_numeric_or_categorical_has_uniform_proportions(self):
        for kind in ("real", "categorical"):
            with self.subTest(kind=kind):
                node = TreeMSU(
                    debug=False, feature_types=[kind], n_classes=2,
                    categorical_values={0: ["a", "b", "c"]},
                )
                props, dists = [None], [None]
                cut = node.distribution(
                    props, dists, 0, [[None], [np.nan]], [0, 1], [2., 4.]
                )
                n = 2 if kind == "real" else 3
                self.assertTrue(np.isnan(cut))
                np.testing.assert_allclose(props[0], np.full(n, 1 / n))
                np.testing.assert_allclose(dists[0], [[2 / n, 4 / n]] * n)

    def test_adjacent_numeric_values_are_split_without_rounding_to_left(self):
        lo = 1.
        hi = np.nextafter(lo, np.inf)
        node = TreeMSU(debug=False, feature_types=["numeric"], n_classes=2)
        props, dists = [None], [None]
        cut = node.distribution(props, dists, 0, [[lo], [hi]], [0, 1], [2, 3])
        self.assertTrue(lo < cut <= hi)
        np.testing.assert_allclose(dists[0], [[2, 0], [0, 3]])

    def test_distribution_validates_required_metadata_and_weights(self):
        for changes, X, w, match in [
            ({"feature_types": None}, [[1]], [1], "feature_types"),
            ({"n_classes": None}, [[1]], [1], "n_classes"),
            ({"feature_types": ["other"]}, [[1]], [1], "Tipo de atributo"),
            ({"feature_types": ["categorical"]}, [["a"]], [1],
             "categorical_values"),
            ({"feature_types": ["categorical"],
              "categorical_values": {0: ["a"]}}, [["b"]], [1], "desconocido"),
            ({}, [[1]], [], "weights"),
        ]:
            with self.subTest(match=match):
                node = TreeMSU(debug=False, feature_types=["numeric"], n_classes=2)
                for key, value in changes.items():
                    setattr(node, key, value)
                with self.assertRaisesRegex(ValueError, match):
                    node.distribution([None], [None], 0, X, [0], w)


class MSUPartitionTests(unittest.TestCase):
    def test_numeric_split_preserves_global_rows_labels_and_fractional_weights(self):
        node = TreeMSU(debug=False, feature_types=["numeric", "categorical"])
        node.attribute = 0
        node.splitPoint = 2.
        node.proportion = np.array([.25, .75])
        X = np.array([[3., "c"], [np.nan, "a"], [0., "b"], [2., "d"]],
                     dtype=object)
        Xd = np.array([[2, 0], [3, 1], [0, 2], [1, 3]])
        ids = np.array([7, 11, 19, 23])
        y = np.array([1, 0, 0, 1])
        w = np.array([2., 4., 3., 1.])
        for discrete in (Xd, None):
            with self.subTest(global_discrete=discrete is not None):
                parts = node.split_data_msu(X, discrete, y, w, ids)
                for part, indices, expected_w in [
                    (parts[0], [1, 2], [1., 3.]),
                    (parts[1], [0, 1, 3], [2., 3., 1.]),
                ]:
                    Xk, Xdk, yk, wk, idk = part
                    np.testing.assert_array_equal(idk, ids[indices])
                    np.testing.assert_allclose(Xk[:, 0].astype(float),
                                               X[indices, 0].astype(float),
                                               equal_nan=True)
                    np.testing.assert_array_equal(Xk[:, 1], X[indices, 1])
                    if discrete is None:
                        self.assertIsNone(Xdk)
                    else:
                        np.testing.assert_array_equal(Xdk, Xd[indices])
                    np.testing.assert_array_equal(yk, y[indices])
                    np.testing.assert_allclose(wk, expected_w)
                self.assertAlmostEqual(sum(p[3].sum() for p in parts), w.sum())

    def test_empty_nominal_branch_preserves_array_shapes(self):
        node = TreeMSU(
            debug=False, feature_types=["categorical"],
            categorical_values={0: ["a", "b"]},
        )
        node.attribute, node.proportion = 0, np.array([1., 0.])
        X = np.array([["a"], [None]], dtype=object)
        for Xd in (np.array([[0], [1]]), None):
            with self.subTest(global_discrete=Xd is not None):
                present, empty = node.split_data_msu(
                    X, Xd, [0, 1], [2., 3.], np.array([11, 17])
                )
                np.testing.assert_array_equal(present[4], [11, 17])
                np.testing.assert_allclose(present[3], [2, 3])
                self.assertEqual(empty[0].shape, (0, 1))
                if Xd is None:
                    self.assertIsNone(empty[1])
                else:
                    self.assertEqual(empty[1].shape, (0, 1))
                    self.assertTrue(np.issubdtype(empty[1].dtype, np.integer))
                for value in empty[2:]:
                    self.assertEqual(value.shape, (0,))

    def test_split_rejects_misaligned_rows_and_invalid_state(self):
        X, y, ids = [["a"]], [0], np.array([1])
        for attr, props, Xd, w, match in [
            (0, [1.], None, [], "weights"),
            (0, [1.], np.zeros((0, 1)), [1.], "X_msu_discrete"),
            (-1, [1.], None, [1.], "attribute"),
            (0, None, None, [1.], "proportion"),
        ]:
            with self.subTest(match=match):
                node = TreeMSU(debug=False, feature_types=["categorical"])
                node.attribute, node.proportion = attr, props
                with self.assertRaisesRegex(ValueError, match):
                    node.split_data_msu(X, Xd, y, w, ids)
        node = TreeMSU(
            debug=False, feature_types=["categorical"],
            categorical_values={0: ["b"]},
        )
        node.attribute, node.proportion = 0, [1.]
        with self.assertRaisesRegex(ValueError, "desconocido"):
            node.split_data_msu(X, None, y, [1.], ids)
        node.feature_types = ["other"]
        with self.assertRaisesRegex(ValueError, "Tipo de atributo"):
            node.split_data_msu(X, None, y, [1.], ids)


class MSUDiscretizationTests(unittest.TestCase):
    def test_missing_category_codes_and_numeric_column_order(self):
        X = np.array(
            [[0., "z", 10.], [0., None, 10.], [0., "a", 10.],
             [0., "z", 10.], [5., "a", 20.], [5., np.nan, 20.],
             [5., "z", 20.], [5., "a", 20.]],
            dtype=object,
        )
        y = np.repeat([0, 1], 4)
        types = ["numeric", "categorical", "real"]
        # The two numerical columns separate the same classes by different cuts.
        expected = np.column_stack((y, [0, 2, 1, 0, 1, 2, 0, 1], y))
        node = TreeMSU(debug=False, feature_types=types)
        local = node._discretize_msu_for_node(X, y)
        np.testing.assert_array_equal(local, expected)
        model = TreeClassifierMSU(debug=False)
        global_matrix, meta = model.prepare_msu_discrete(
            X, y, feature_types=types
        )
        np.testing.assert_array_equal(global_matrix, expected)
        self.assertEqual(meta["numeric_indices"], [0, 2])
        self.assertEqual(meta["categorical_maps"], {1: {"z": 0, "a": 1}})
        parallel, _ = model.prepare_msu_discrete(
            X, y, feature_types=types, use_joblib=True, n_jobs=2
        )
        np.testing.assert_array_equal(parallel, expected)

    def test_precomputed_discretization_matches_automatic_global_fit(self):
        X = np.repeat([0., 5.], 6).reshape(-1, 1)
        y = np.repeat([0, 1], 6)
        params = dict(debug=False, kValue=1, seed=1)
        a = TreeClassifierMSU(**params)
        Xd, _ = a.prepare_msu_discrete(X, y)
        self.assertEqual(Xd.shape, X.shape)
        np.testing.assert_array_equal(Xd[:, 0], y)
        a.fit(X, y, X_msu_discrete=Xd, rediscretize_msu_per_node=False)
        b = TreeClassifierMSU(**params).fit(
            X, y, rediscretize_msu_per_node=False
        )
        np.testing.assert_array_equal(a.predict(X), y)
        np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))
        np.testing.assert_array_equal(a.X_msu_discrete_, b.X_msu_discrete_)

    def test_discretization_rejects_unrecognized_type_or_nonmatrix_input(self):
        node = TreeMSU(debug=False, feature_types=["other"])
        with self.assertRaisesRegex(ValueError, "Tipo de atributo"):
            node._discretize_msu_for_node([[1], [2]], [0, 1])
        model = TreeClassifierMSU(debug=False)
        with self.assertRaisesRegex(ValueError, "Tipo de atributo"):
            model.prepare_msu_discrete([[1], [2]], [0, 1], ["other"])
        with self.assertRaisesRegex(ValueError, "2D"):
            model.prepare_msu_discrete([1, 2], [0, 1])


class MSUInductionTests(unittest.TestCase):
    def test_constant_numeric_and_empty_categorical_candidate_are_skipped(self):
        # The global value "b" is absent from this node, as can happen after
        # descending a path in a tree. Neither feature is a viable split.
        X = np.array([[1., "a"]] * 4, dtype=object)
        y = np.array([0, 1, 1, 0])
        w = np.array([1., 2., 3., 1.])
        node = TreeMSU(
            debug=False, feature_types=["numeric", "categorical"],
            categorical_values={1: ["a", "b"]}, n_classes=2, kValue=2,
        )
        node.build_tree_msu(
            X, None, y, w, np.array([2., 5.]), np.arange(2),
            w.sum(), random.Random(0), 0,
        )
        self.assertEqual(node.num_nodes(), 1)
        np.testing.assert_allclose(node.classDistribution, [2, 5])
        np.testing.assert_allclose(node.distribution_for_instance(X[0]),
                                   [2 / 7, 5 / 7])

    def test_multilevel_conditional_interaction_and_depth_bound(self):
        X = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 4, axis=0)
        y = (X[:, 0] & X[:, 1]).astype(int)
        for local in (True, False):
            with self.subTest(node_discretization=local):
                kwargs = dict(
                    feature_types=["categorical"] * 2,
                    rediscretize_msu_per_node=local,
                )
                full = TreeClassifierMSU(
                    debug=False, kValue=2, seed=0
                ).fit(X, y, **kwargs)
                self.assertEqual(full.tree.attribute, 0)
                self.assertEqual(full.num_nodes(), 5)
                self.assertEqual(full.num_leaves(), 3)
                # The MSU subset at the second split retains the path feature.
                child = full.tree.treeNodes[1]
                self.assertEqual(child.attribute, 1)
                np.testing.assert_array_equal(child.msu_subset, [0, 1])
                np.testing.assert_array_equal(full.predict(X), y)
                limited = TreeClassifierMSU(
                    debug=False, kValue=2, seed=0, maxDepth=1
                ).fit(X, y, **kwargs)
                self.assertEqual(limited.num_nodes(), 3)
                self.assertEqual(limited.num_leaves(), 2)
                expected = np.where(X[:, 0, None] == 0, [1., 0.], [.5, .5])
                np.testing.assert_allclose(limited.predict_proba(X), expected)

    def test_debug_preserves_predictions_in_both_discretization_modes(self):
        X = np.repeat([0., 5.], 6).reshape(-1, 1)
        y = np.repeat([0, 1], 6)
        for local in (True, False):
            with self.subTest(node_discretization=local):
                kwargs = dict(rediscretize_msu_per_node=local)
                quiet = TreeClassifierMSU(debug=False, seed=1).fit(X, y, **kwargs)
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    verbose = TreeClassifierMSU(debug=True, seed=1).fit(
                        X, y, **kwargs
                    )
                self.assertIn("DEBUG TreeClassifierMSU.fit()", buffer.getvalue())
                self.assertIn("Creating leaf node", buffer.getvalue())
                np.testing.assert_allclose(verbose.predict_proba(X),
                                           quiet.predict_proba(X))
                self.assertEqual(verbose.to_string(), quiet.to_string())

    def test_ties_respect_configured_policy(self):
        X = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
        y = np.array([0, 0, 1, 1])
        for ties, expected in [(False, 0), (True, random.Random(0).randrange(2))]:
            with self.subTest(random_ties=ties):
                model = TreeClassifierMSU(
                    debug=False, kValue=2, seed=0, breakTiesRandomly=ties
                ).fit(X, y, feature_types=["categorical"] * 2)
                self.assertEqual(model.tree.attribute, expected)
                np.testing.assert_array_equal(model.predict(X), y)

    def test_fit_rejects_mismatched_metadata_and_weight_dimensions(self):
        X, y = [[0], [1]], [0, 1]
        cases = [
            (X, [[0], [1]], {}, "1D"),
            (X, [0], {}, "instancias"),
            (X, y, {"sample_weight": [[1.], [1.]]}, "vector 1D"),
            (X, y, {"feature_types": []}, "feature_types"),
            (X, y, {"feature_names": []}, "feature_names"),
        ]
        for x_bad, y_bad, kwargs, match in cases:
            with self.subTest(match=match):
                with self.assertRaisesRegex(ValueError, match):
                    TreeClassifierMSU(debug=False).fit(x_bad, y_bad, **kwargs)

    def test_no_importance_collection_does_not_change_prediction(self):
        X = np.repeat([[0.], [5.]], 5, axis=0)
        y = np.repeat([0, 1], 5)
        model = TreeClassifierMSU(
            debug=False, computeImpurityDecreasees=False, kValue=9
        ).fit(X, y)
        self.assertEqual(model.kValue, 1)
        self.assertIsNone(model.impurityDecreasees)
        np.testing.assert_array_equal(model.predict(X), y)


if __name__ == "__main__":
    unittest.main()
