# SPDX-License-Identifier: GPL-3.0-or-later
# Distributed under GPL version 3 or any later version.
# See LICENSE and NOTICE.md for further information.

"""Scikit-learn classifiers delegating to the original RFMSU implementations.

The adapters accept dense, finite numerical features and one-dimensional class
labels. The original `rfmsu` namespace remains available for mixed categorical
data and native missing-value processing. Install the optional extra
`rfmsu[sklearn]` to use these classes.
"""

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

import numpy as np

from .random_forest import RandomForest as _NativeForest
from .random_forest_msu import RandomForestMSU as _NativeForestMSU
from .random_forest_msu_ld import RandomForestMSULD as _NativeForestMSULD
from .random_tree import TreeClassifier as _NativeTree
from .random_tree_msu import TreeClassifierMSU as _NativeTreeMSU
from .random_tree_msu_ld import TreeClassifierMSULD as _NativeTreeMSULD

from .random_forest_msu_opt import RandomForestMSUOPT as _NativeForestMSUOPT
from .random_forest_msu_opt_cy import RandomForestMSUOPTCY as _NativeForestMSUOPTCY
from .random_forest_msu_opt_cy import (
    RandomForestMSUOPTCYFast as _NativeForestMSUOPTCYFast,
)
from .random_tree_msu_opt import TreeClassifierMSUOPT as _NativeTreeMSUOPT
from .random_tree_msu_opt_cy import TreeClassifierMSUOPTCY as _NativeTreeMSUOPTCY
from .random_tree_msu_opt_cy import (
    TreeClassifierMSUOPTCYFast as _NativeTreeMSUOPTCYFast,
)
from .random_forest_msu_opt_cy_fast2 import (
    RandomForestMSUOPTCYFast2 as _NativeForestMSUOPTCYFast2,
)
from .random_tree_msu_opt_cy_fast2 import (
    TreeClassifierMSUOPTCYFast2 as _NativeTreeMSUOPTCYFast2,
)


__all__ = [
    "RandomForest", "RandomForestMSU", "RandomForestMSULD",
    "TreeClassifier", "TreeClassifierMSU", "TreeClassifierMSULD",
    "RandomForestMSUOPT", "RandomForestMSUOPTCY", "RandomForestMSUOPTCYFast",
    "TreeClassifierMSUOPT", "TreeClassifierMSUOPTCY", "TreeClassifierMSUOPTCYFast",
]


class _ClassifierAdapter(ClassifierMixin, BaseEstimator):
    """Common validation, fitted-state handling and native delegation."""

    _native_class = None
    _fitted_attributes = ()

    def __sklearn_is_fitted__(self):
        # validate_data may set n_features_in_ before fitting finishes.
        return hasattr(self, "native_estimator_")

    def _fit_native(self, X, y, feature_types, feature_names, sample_weight, **kwargs):
        # A fresh native estimator for each fit avoids stale fitted state and
        # keeps native changes to kValue, etc. away from estimator parameters.
        for attr in list(vars(self)):
            if attr.endswith("_") and not attr.startswith("_"):
                delattr(self, attr)
        X, y = validate_data(
            self, X, y, reset=True, dtype="numeric", accept_sparse=False,
            ensure_all_finite=True, ensure_2d=True,
            ensure_min_samples=1, ensure_min_features=1,
            multi_output=False, y_numeric=False,
        )
        check_classification_targets(y)

        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
            if sample_weight.ndim != 1 or len(sample_weight) != len(y):
                raise ValueError(
                    "sample_weight must be a 1D array of length n_samples."
                )
            if not np.all(np.isfinite(sample_weight)):
                raise ValueError("sample_weight must contain only finite values.")
            if np.any(sample_weight < 0):
                raise ValueError("sample_weight must be non-negative.")
            if not np.any(sample_weight > 0):
                raise ValueError("sample_weight must contain a non-zero value.")

        if feature_names is None and hasattr(self, "feature_names_in_"):
            feature_names = self.feature_names_in_.tolist()

        native = self._native_class(**self._native_parameters())
        native.fit(
            X, y, feature_types=feature_types, feature_names=feature_names,
            sample_weight=sample_weight, **kwargs,
        )
        self.classes_ = native.classes_
        self.feature_types_ = native.feature_types
        self.feature_names_ = native.feature_names
        for attr in self._fitted_attributes:
            if hasattr(native, attr):
                value = getattr(native, attr)
                if value is not None:
                    setattr(self, attr, value)
        self.native_estimator_ = native
        return self

    def _native_parameters(self):
        return self.get_params(deep=False)

    def predict_proba(self, X):
        """Return probabilities, with columns in the order of classes_."""
        check_is_fitted(self)
        X = validate_data(
            self, X, reset=False, dtype="numeric", accept_sparse=False,
            ensure_all_finite=True, ensure_2d=True,
        )
        return self.native_estimator_.predict_proba(X)

    def predict(self, X):
        """Predict labels in their original label space."""
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def distribution_for_instance(self, x):
        """Native-style convenience method for a single numerical observation."""
        check_is_fitted(self)
        return self.native_estimator_.distribution_for_instance(x)


class RandomForest(_ClassifierAdapter):
    """Scikit-learn interface to the original RFMSU RandomForest.

    Constructor parameter names and defaults follow the native forest.
    Fitted native state and additional reporting methods are accessible via
    native_estimator_. This interface uses dense numerical data.
    """

    _native_class = _NativeForest
    _fitted_attributes = (
        "estimators_", "bootstrap_indices_", "bootstrap_counts_",
        "oob_score_", "oob_decision_function_",
    )

    def __init__(
        self, numIterations=100, bagSizePercent=100, seed=1,
        random_state=None, majority_vote=False, calcOutOfBag=False,
        n_jobs=1, parallel_backend="loky", debug=False, minNum=1.0,
        maxDepth=0, breakTiesRandomly=False, kValue=0,
        computeAttributeImportance=False,
    ):
        self.numIterations = numIterations
        self.bagSizePercent = bagSizePercent
        self.seed = seed
        self.random_state = random_state
        self.majority_vote = majority_vote
        self.calcOutOfBag = calcOutOfBag
        self.n_jobs = n_jobs
        self.parallel_backend = parallel_backend
        self.debug = debug
        self.minNum = minNum
        self.maxDepth = maxDepth
        self.breakTiesRandomly = breakTiesRandomly
        self.kValue = kValue
        self.computeAttributeImportance = computeAttributeImportance

    def fit(self, X, y, feature_types=None, feature_names=None, sample_weight=None):
        """Fit a new native forest and return self."""
        return self._fit_native(X, y, feature_types, feature_names, sample_weight)

    def get_estimators(self):
        """Return the fitted native trees."""
        check_is_fitted(self)
        return self.estimators_

    def getClassifiers(self):
        """Weka-style alias for get_estimators."""
        return self.get_estimators()

    def compute_average_impurity_decrease_per_attribute(self):
        """Delegate native impurity statistics."""
        check_is_fitted(self)
        return self.native_estimator_.compute_average_impurity_decrease_per_attribute()

    def compute_average_metrics(self):
        """Delegate native tree complexity statistics."""
        check_is_fitted(self)
        return self.native_estimator_.compute_average_metrics()


class RandomForestMSU(RandomForest):
    """Scikit-learn-compatible forest with Multivariate Symmetrical Uncertainty.

    Uses the original RFMSU implementation, including both bootstrap modes,
    local/global discretization and joblib parallelism.
    """

    _native_class = _NativeForestMSU
    _fitted_attributes = RandomForest._fitted_attributes + (
        "X_msu_discrete_", "msu_encoding_",
    )

    def __init__(
        self, numIterations=100, bagSizePercent=100, seed=1,
        random_state=None, majority_vote=False, calcOutOfBag=False,
        n_jobs=1, parallel_backend="loky", debug=False, minNum=1.0,
        maxDepth=0, breakTiesRandomly=False, kValue=0,
        computeAttributeImportance=False, rediscretize_msu_per_node=True,
        use_joblib_discretization=False, discretization_n_jobs=-1,
        bootstrap_mode="sample",
    ):
        super().__init__(
            numIterations=numIterations, bagSizePercent=bagSizePercent,
            seed=seed, random_state=random_state, majority_vote=majority_vote,
            calcOutOfBag=calcOutOfBag, n_jobs=n_jobs,
            parallel_backend=parallel_backend, debug=debug, minNum=minNum,
            maxDepth=maxDepth, breakTiesRandomly=breakTiesRandomly,
            kValue=kValue, computeAttributeImportance=computeAttributeImportance,
        )
        self.rediscretize_msu_per_node = rediscretize_msu_per_node
        self.use_joblib_discretization = use_joblib_discretization
        self.discretization_n_jobs = discretization_n_jobs
        self.bootstrap_mode = bootstrap_mode

    def fit(
        self, X, y, feature_types=None, feature_names=None,
        sample_weight=None, X_msu_discrete=None,
        rediscretize_msu_per_node=None, use_joblib_discretization=None,
        discretization_n_jobs=None,
    ):
        """Fit RFMSU with optional native discretization overrides and weights."""
        return self._fit_native(
            X, y, feature_types, feature_names, sample_weight,
            X_msu_discrete=X_msu_discrete,
            rediscretize_msu_per_node=rediscretize_msu_per_node,
            use_joblib_discretization=use_joblib_discretization,
            discretization_n_jobs=discretization_n_jobs,
        )


class TreeClassifier(_ClassifierAdapter):
    """Scikit-learn interface to the original RFMSU random tree.

    The native tree uses seed to initialize its random generator. The
    random_state parameter is forwarded without changing native semantics.
    Debug logging is off by default in this adapter.
    """

    _native_class = _NativeTree

    def __init__(
        self, debug=False, minNum=1.0, maxDepth=0,
        breakTiesRandomly=False, kValue=0, computeImpurityDecreasees=True,
        random_state=None, seed=3417,
    ):
        self.debug = debug
        self.minNum = minNum
        self.maxDepth = maxDepth
        self.breakTiesRandomly = breakTiesRandomly
        self.kValue = kValue
        self.computeImpurityDecreasees = computeImpurityDecreasees
        self.random_state = random_state
        self.seed = seed

    def fit(self, X, y, feature_types=None, feature_names=None, sample_weight=None):
        """Fit one native random tree."""
        self._fit_native(X, y, feature_types, feature_names, sample_weight)
        self.tree_ = self.native_estimator_.tree
        self.categorical_values_ = self.native_estimator_.categorical_values
        self.impurity_decreases_ = self.native_estimator_.impurityDecreasees
        return self

    def num_leaves(self):
        check_is_fitted(self)
        return self.native_estimator_.num_leaves()

    def num_nodes(self):
        check_is_fitted(self)
        return self.native_estimator_.num_nodes()

    def used_attributes(self):
        check_is_fitted(self)
        return self.native_estimator_.used_attributes()


class TreeClassifierMSU(TreeClassifier):
    """Scikit-learn interface to the original MSU random tree.

    Discretization settings can be selected in GridSearchCV. Precomputed
    discretizations can be passed explicitly to fit, but should not be
    learned from test folds during cross-validation.
    """

    _native_class = _NativeTreeMSU
    _fitted_attributes = ("X_msu_discrete_", "msu_encoding_")

    def __init__(
        self, debug=False, minNum=1.0, maxDepth=0,
        breakTiesRandomly=False, kValue=0, computeImpurityDecreasees=True,
        random_state=None, seed=3417, rediscretize_msu_per_node=True,
        use_joblib_discretization=False, discretization_n_jobs=-1,
    ):
        super().__init__(
            debug=debug, minNum=minNum, maxDepth=maxDepth,
            breakTiesRandomly=breakTiesRandomly, kValue=kValue,
            computeImpurityDecreasees=computeImpurityDecreasees,
            random_state=random_state, seed=seed,
        )
        self.rediscretize_msu_per_node = rediscretize_msu_per_node
        self.use_joblib_discretization = use_joblib_discretization
        self.discretization_n_jobs = discretization_n_jobs

    def _native_parameters(self):
        params = super()._native_parameters()
        params.pop("rediscretize_msu_per_node")
        return params

    def fit(
        self, X, y, feature_types=None, feature_names=None,
        sample_weight=None, X_msu_discrete=None,
        rediscretize_msu_per_node=None, use_joblib_discretization=None,
        discretization_n_jobs=None,
    ):
        """Fit a native MSU tree with local or global discretization."""
        # For the native tree, discretization mode is a fit-time parameter.
        # Avoid changing constructor parameters in the adapter.
        self._fit_native(
            X, y, feature_types, feature_names, sample_weight,
            X_msu_discrete=X_msu_discrete,
            rediscretize_msu_per_node=(
                self.rediscretize_msu_per_node if rediscretize_msu_per_node is None
                else rediscretize_msu_per_node
            ),
            use_joblib_discretization=use_joblib_discretization,
            discretization_n_jobs=discretization_n_jobs,
        )
        self.tree_ = self.native_estimator_.tree
        self.categorical_values_ = self.native_estimator_.categorical_values
        self.impurity_decreases_ = self.native_estimator_.impurityDecreasees
        return self


class RandomForestMSULD(RandomForestMSU):
    """Scikit-learn interface to RFMSU with node-local lazy discretization."""

    _native_class = _NativeForestMSULD


class TreeClassifierMSULD(TreeClassifierMSU):
    """Scikit-learn interface to a random MSU tree with lazy discretization."""

    _native_class = _NativeTreeMSULD


class RandomForestMSUOPT(RandomForestMSULD):
    """Cached marginal entropies and column-only sorting."""

    _native_class = _NativeForestMSUOPT


class RandomForestMSUOPTCY(RandomForestMSUOPT):
    """Cython kernels retaining the original entropy calculations."""

    _native_class = _NativeForestMSUOPTCY
    cython_available = _NativeForestMSUOPTCY.cython_available


class RandomForestMSUOPTCYFast(RandomForestMSUOPTCY):
    """Cython kernels with optional fast split entropy."""

    _native_class = _NativeForestMSUOPTCYFast


class TreeClassifierMSUOPT(TreeClassifierMSULD):
    """Cached marginal entropies and column-only sorting."""

    _native_class = _NativeTreeMSUOPT


class TreeClassifierMSUOPTCY(TreeClassifierMSUOPT):
    """Cython kernels retaining the original entropy calculations."""

    _native_class = _NativeTreeMSUOPTCY
    cython_available = _NativeTreeMSUOPTCY.cython_available


class TreeClassifierMSUOPTCYFast(TreeClassifierMSUOPTCY):
    """Cython kernels with optional fast split entropy."""

    _native_class = _NativeTreeMSUOPTCYFast

class RandomForestMSUOPTCYFast2(RandomForestMSUOPTCYFast):
    """Fast2 finite numeric training views and cached MSU prefixes."""

    _native_class = _NativeForestMSUOPTCYFast2


class TreeClassifierMSUOPTCYFast2(TreeClassifierMSUOPTCYFast):
    """Individual Fast2 tree, with original Fast fallback."""

    _native_class = _NativeTreeMSUOPTCYFast2


# Public aliases for the original and default RFMSU implementations.
RandomForestMSUBase = RandomForestMSU

RandomForestMSUDefault = (
    RandomForestMSUOPTCYFast2
    if RandomForestMSUOPTCYFast2.cython_available
    else RandomForestMSUOPT
)

__all__ += [
    "RandomForestMSUBase",
    "RandomForestMSUDefault",
    "RandomForestMSUOPTCYFast2",
    "TreeClassifierMSUOPTCYFast2",
]
