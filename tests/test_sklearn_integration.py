"""Regression tests for the adapters and the unchanged native implementation."""
import pickle
import unittest

import numpy as np
import pandas as pd

from sklearn.base import clone, is_classifier
from sklearn.datasets import load_iris, make_classification
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import rfmsu
from rfmsu import sklearn as compatible


class CompatibilityTests(unittest.TestCase):
    def assert_same_model(self, adapter, native, X, y, **fit_params):
        adapter.fit(X, y, **fit_params)
        native.fit(X, y, **fit_params)
        np.testing.assert_array_equal(adapter.classes_, native.classes_)
        np.testing.assert_array_equal(adapter.predict(X), native.predict(X))
        np.testing.assert_allclose(
            adapter.predict_proba(X), native.predict_proba(X), atol=0, rtol=0
        )
        if hasattr(adapter, "bootstrap_indices_"):
            for actual, expected in zip(
                adapter.bootstrap_indices_, native.bootstrap_indices_
            ):
                np.testing.assert_array_equal(actual, expected)
            for actual, expected in zip(
                adapter.bootstrap_counts_, native.bootstrap_counts_
            ):
                np.testing.assert_array_equal(actual, expected)

    def test_native_equivalence(self):
        datasets = [
            load_iris(return_X_y=True),
            make_classification(n_samples=90, n_features=6, n_informative=4,
                                n_redundant=0, random_state=23),
        ]
        for X, y in datasets:
            weights = np.random.default_rng(42).uniform(0.1, 2, len(y))
            weights[::5] = 0
            for sample_weight in (None, weights):
                common = dict(numIterations=7, seed=13, debug=False)
                for mode in ("sample", "weighted"):
                    for rediscretize in (True, False):
                        params = dict(common, bootstrap_mode=mode,
                                      rediscretize_msu_per_node=rediscretize)
                        with self.subTest(model="RandomForestMSU", mode=mode,
                                          rediscretize=rediscretize,
                                          weighted=sample_weight is not None, n=len(y)):
                            self.assert_same_model(
                                compatible.RandomForestMSU(**params),
                                rfmsu.RandomForestMSUBase(**params), X, y,
                                sample_weight=sample_weight,
                            )
                self.assert_same_model(
                    compatible.RandomForest(**common), rfmsu.RandomForest(**common),
                    X, y, sample_weight=sample_weight,
                )
                common_tree = dict(seed=13, debug=False)
                for rediscretize in (True, False):
                    # The native tree takes the local/global choice in fit.
                    self.assert_same_model(
                        compatible.TreeClassifierMSU(**common_tree),
                        rfmsu.TreeClassifierMSU(**common_tree), X, y,
                        rediscretize_msu_per_node=rediscretize,
                        sample_weight=sample_weight,
                    )
                self.assert_same_model(
                    compatible.TreeClassifier(**common_tree),
                    rfmsu.TreeClassifier(**common_tree), X, y,
                    sample_weight=sample_weight,
                )

    def test_clone_fit_pickle_refit(self):
        X, y = load_iris(return_X_y=True)
        X_df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
        for classifier in (
            compatible.RandomForest(numIterations=5),
            compatible.RandomForestMSU(numIterations=5),
            compatible.TreeClassifier(),
            compatible.TreeClassifierMSU(),
        ):
            with self.subTest(model=type(classifier).__name__):
                self.assertTrue(is_classifier(classifier))
                self.assertFalse(hasattr(classifier, "n_features_in_"))
                with self.assertRaises(NotFittedError):
                    classifier.predict(X)
                new = clone(classifier)
                original_params = new.get_params()
                self.assertIs(new.fit(X_df, y), new)
                self.assertEqual(original_params, new.get_params())
                np.testing.assert_array_equal(new.feature_names_in_, X_df.columns)
                with self.assertRaises(ValueError):
                    new.predict(X_df[["d", "c", "b", "a"]])
                restored = pickle.loads(pickle.dumps(new))
                np.testing.assert_array_equal(restored.predict(X_df), new.predict(X_df))
                new.fit(X[:, :3], y)
                self.assertFalse(hasattr(new, "feature_names_in_"))
                self.assertEqual(new.n_features_in_, 3)
                with self.assertRaises(ValueError):
                    new.predict(X)

    def test_weights_affect_predictions(self):
        X = np.zeros((12, 2))
        y = np.array([0, 1] * 6)
        weights = np.where(y == 1, 8.0, 1.0)
        for model in (
            compatible.RandomForest(numIterations=10),
            compatible.RandomForestMSU(numIterations=10, bootstrap_mode="sample"),
            compatible.RandomForestMSU(numIterations=10, bootstrap_mode="weighted"),
            compatible.TreeClassifier(),
            compatible.TreeClassifierMSU(),
        ):
            with self.subTest(model=repr(model)):
                unweighted = clone(model).fit(X, y).predict_proba(X)[:, 1]
                weighted = (
                    clone(model).fit(X, y, sample_weight=weights).predict_proba(X)[:, 1]
                )
                self.assertGreater(float(weighted.mean()), float(unweighted.mean()))

    def test_all_zero_sample_weights_rejected(self):
        X, y = load_iris(return_X_y=True)

        models = (
            compatible.RandomForest(numIterations=5),
            compatible.RandomForestMSU(
                numIterations=5,
                bootstrap_mode="sample",
            ),
            compatible.RandomForestMSU(
                numIterations=5,
                bootstrap_mode="weighted",
            ),
            compatible.TreeClassifier(),
            compatible.TreeClassifierMSU(),
        )

        for model in models:
            with self.subTest(model=repr(model)):
                with self.assertRaisesRegex(
                    ValueError, "sample_weight.*non-zero"
                ):
                    model.fit(
                        X, y, sample_weight=np.zeros(len(y))
                    )

                with self.assertRaises(NotFittedError):
                    model.predict(X)

                weights = np.ones(len(y))
                weights[::3] = 0.0

                model.fit(X, y, sample_weight=weights)

                probabilities = model.predict_proba(X)
                np.testing.assert_allclose(
                    probabilities.sum(axis=1), 1.0
                )

    def test_pipeline_grid_search(self):
        X, y = load_iris(return_X_y=True)
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    compatible.RandomForestMSU(numIterations=10, random_state=42),
                ),
            ]
        )
        scores = cross_val_score(pipeline, X, y, cv=3)
        self.assertEqual(len(scores), 3)
        self.assertGreater(float(scores.mean()), 0.85)
        search = GridSearchCV(
            pipeline, {"classifier__numIterations": [5, 10],
                       "classifier__maxDepth": [0, 3]}, cv=3,
        )
        search.fit(X, y)
        self.assertTrue(hasattr(search, "best_params_"))
        self.assertGreater(search.best_score_, 0.85)

    def test_parallel_oob_and_msu_settings(self):
        X, y = load_iris(return_X_y=True)
        params = dict(
            numIterations=6, calcOutOfBag=True, n_jobs=2,
            parallel_backend="threading", seed=15,
            computeAttributeImportance=True,
            rediscretize_msu_per_node=False,
            use_joblib_discretization=True, discretization_n_jobs=2,
        )
        adapter = compatible.RandomForestMSU(**params)
        native = rfmsu.RandomForestMSUBase(**params)
        self.assert_same_model(adapter, native, X, y)
        self.assertEqual(adapter.oob_score_, native.oob_score_)
        np.testing.assert_allclose(adapter.oob_decision_function_,
                                   native.oob_decision_function_, equal_nan=True)
        self.assertIsNotNone(adapter.compute_average_metrics())
        self.assertEqual(len(adapter.compute_average_impurity_decrease_per_attribute()[0]),
                         X.shape[1])

    def test_native_mixed_input_still_available(self):
        X = np.array([["a", 0.0], ["a", 1.0], ["b", 2.0], ["b", 3.0]] * 4,
                     dtype=object)
        y = np.array([0, 0, 1, 1] * 4)
        for model in (
            rfmsu.RandomForest(numIterations=4),
            rfmsu.RandomForestMSU(numIterations=4),
            rfmsu.TreeClassifier(debug=False),
            rfmsu.TreeClassifierMSU(debug=False),
        ):
            model.fit(X, y, feature_types=["categorical", "numeric"])
            self.assertEqual(model.predict(X).shape, y.shape)
        self.assertIs(rfmsu.RFMSUBaseClassifier, compatible.RandomForestMSU)
        self.assertIs(rfmsu.RFMSUClassifier, compatible.RandomForestMSUDefault)


if __name__ == "__main__":
    unittest.main()
