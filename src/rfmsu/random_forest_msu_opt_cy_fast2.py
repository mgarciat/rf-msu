# SPDX-License-Identifier: GPL-3.0-or-later
"""RFMSUOPTCYFast2: shared finite-numeric training matrix per forest."""

import numpy as np

from .random_forest_msu_opt_cy import RandomForestMSUOPTCYFast
from .random_tree_msu_opt_cy import require_cython
from .random_tree_msu_opt_cy_fast2 import (
    _NumericRows,
    _numeric_rows,
    TreeClassifierMSUOPTCYFast2,
)


class RandomForestMSUOPTCYFast2(RandomForestMSUOPTCYFast):
    """Fast2 with inherited RNG, bootstrap, reporting and prediction."""

    _tree_classifier_class = TreeClassifierMSUOPTCYFast2

    @staticmethod
    def _validate_X_y(X, y=None):
        if not isinstance(X, _NumericRows):
            return RandomForestMSUOPTCYFast._validate_X_y(X, y)
        if y is None:
            return X
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError("y debe ser un vector 1D.")
        if len(y) != len(X):
            raise ValueError("X e y deben tener el mismo número de instancias.")
        return X, y

    def fit(
        self,
        X,
        y,
        feature_types=None,
        feature_names=None,
        sample_weight=None,
        X_msu_discrete=None,
        rediscretize_msu_per_node=None,
        use_joblib_discretization=None,
        discretization_n_jobs=None,
    ):
        require_cython()
        local = (
            self.rediscretize_msu_per_node
            if rediscretize_msu_per_node is None
            else rediscretize_msu_per_node
        )
        X = _numeric_rows(X, feature_types, sample_weight, local)
        self.fast2_numeric_path_ = isinstance(X, _NumericRows)
        return super().fit(
            X,
            y,
            feature_types=feature_types,
            feature_names=feature_names,
            sample_weight=sample_weight,
            X_msu_discrete=X_msu_discrete,
            rediscretize_msu_per_node=rediscretize_msu_per_node,
            use_joblib_discretization=use_joblib_discretization,
            discretization_n_jobs=discretization_n_jobs,
        )
