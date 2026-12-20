"""Check reproducibility of sequential and parallel forest training."""

import unittest

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from rfmsu.sklearn import RandomForest, RandomForestMSU


class ParallelReproducibilityTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        X, y = load_iris(return_X_y=True)
        cls.X_train, cls.X_test, cls.y_train, _ = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42,
        )

    def check_parallel(self, estimator):
        serial = clone(estimator).set_params(n_jobs=1)
        serial.fit(self.X_train, self.y_train)

        predictions = serial.predict(self.X_test)
        probabilities = serial.predict_proba(self.X_test)

        for backend in ("loky", "threading"):
            with self.subTest(backend=backend):
                parallel = clone(estimator).set_params(
                    n_jobs=2,
                    parallel_backend=backend,
                )

                parallel.fit(self.X_train, self.y_train)

                np.testing.assert_array_equal(
                    serial.classes_,
                    parallel.classes_,
                )

                np.testing.assert_array_equal(
                    predictions,
                    parallel.predict(self.X_test),
                )

                np.testing.assert_allclose(
                    probabilities,
                    parallel.predict_proba(self.X_test),
                    rtol=1e-10,
                    atol=1e-12,
                )

                for attr in (
                    "bootstrap_indices_",
                    "bootstrap_counts_",
                ):
                    left = getattr(serial, attr)
                    right = getattr(parallel, attr)

                    self.assertEqual(
                        len(left),
                        estimator.numIterations,
                    )

                    self.assertEqual(
                        len(right),
                        estimator.numIterations,
                    )

                    for tree_index, (a, b) in enumerate(zip(left, right)):
                        np.testing.assert_array_equal(
                            a,
                            b,
                            err_msg=f"{attr}, tree {tree_index}",
                        )

    def test_random_forest(self):
        self.check_parallel(
            RandomForest(numIterations=12, seed=1)
        )

    def test_random_forest_msu_sample(self):
        self.check_parallel(
            RandomForestMSU(
                numIterations=12,
                seed=1,
                bootstrap_mode="sample",
                rediscretize_msu_per_node=True,
                use_joblib_discretization=False,
            )
        )

    def test_random_forest_msu_weighted(self):
        self.check_parallel(
            RandomForestMSU(
                numIterations=12,
                seed=1,
                bootstrap_mode="weighted",
                rediscretize_msu_per_node=True,
                use_joblib_discretization=False,
            )
        )


if __name__ == "__main__":
    unittest.main()
