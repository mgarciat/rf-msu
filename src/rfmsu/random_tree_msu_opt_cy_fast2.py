# SPDX-License-Identifier: GPL-3.0-or-later
"""RFMSU-Fast2: finite-numeric row views and node-local joint MSU reuse."""

import numpy as np

from . import mstat_utils, stat_utils
from .disc_utils_fast2 import discretize_numeric
from .random_tree_msu_opt import TreeMSUOPT
from .random_tree_msu_opt_cy import (
    TreeClassifierMSUOPTCYFast,
    TreeMSUOPTCYFast,
    _NodeDiscretizationOPTCY,
    _opt_kernels,
    require_cython,
)


class _NumericRows:
    """Training-only view: shared float64 values and ordered row indices."""

    ndim = 2

    def __init__(self, values, rows=None):
        self.values = values
        self.rows = np.arange(len(values), dtype=np.intp) if rows is None else rows
        self.shape = (len(self.rows), values.shape[1])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            rows, column = item
            return self.values[self.rows[rows], column]
        return _NumericRows(self.values, self.rows[item])

    def __array__(self, dtype=None, copy=None):
        # Used only by inherited prediction/OOB or explicit fallback.
        # The training node builder never materializes the full matrix.
        data = self.values[self.rows]
        return np.asarray(data, dtype=dtype)


def _numeric_rows(X, feature_types, sample_weight, local):
    """Restrict the new route to losslessly convertible, ordinary numeric arrays."""
    if not local:
        return X
    if isinstance(X, _NumericRows):
        return X
    if type(X) is not np.ndarray or X.ndim != 2 or not X.size:
        return X
    if X.dtype.kind not in "biuf" or X.dtype.itemsize > 8:
        return X
    if feature_types is not None and (
        not isinstance(feature_types, (list, tuple, np.ndarray))
        or len(feature_types) != X.shape[1]
        or any(kind not in ("numeric", "real") for kind in feature_types)
    ):
        return X
    # Guard the reference Cython split's exceptional arithmetic route.
    if X.dtype.kind in "iu" and (int(X.min()) < -(2**53) or int(X.max()) > 2**53):
        return X
    data = np.asarray(X, dtype=np.float64)
    if not np.all(np.isfinite(data)) or np.any(np.abs(data) > 1e300):
        return X
    if sample_weight is not None:
        try:
            w = np.asarray(sample_weight, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return X
        # The stricter bound accounts for forest bootstrap multiplicities.
        if not np.all(np.isfinite(w)) or np.any(w < 0) or np.any(w > 1e100):
            return X
    return _NumericRows(data)


def _ordered_ranks(columns, n):
    """Lexicographic prefix ranks; repeated columns retain their meaning."""
    if not columns:
        return np.zeros(n, dtype=np.int64)
    order = np.lexsort(tuple(reversed(columns)))
    changes = np.ones(n, dtype=bool)
    changes[1:] = False
    for col in columns:
        changes[1:] |= col[order[1:]] != col[order[:-1]]
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.cumsum(changes, dtype=np.int64) - 1
    return ranks


def _ordered_histogram(prefix, candidate, y, n_classes):
    """Same nonzero histogram order as lexsort([prefix, candidate, y])."""
    width = int(candidate.max()) + 1
    max_key = (int(prefix.max()) * width + width - 1) * n_classes + n_classes - 1
    if max_key <= np.iinfo(np.int64).max:
        key = (prefix * width + candidate) * n_classes + y
        # Bounded dense histograms save sorting when the radix space is small.
        if max_key < 4 * len(key):
            counts = np.bincount(key)
            return counts[counts > 0]
        return np.unique(key, return_counts=True)[1]
    # Avoid overflow: preserve the same signed-integer lexicographic order.
    matrix = np.column_stack((prefix, candidate, y))
    order = np.lexsort((y, candidate, prefix))
    return _opt_kernels.count_sorted_rows(matrix, order)


class _NodeDiscretizationFast2(_NodeDiscretizationOPTCY):
    """Keep the original marginal sum; cache only this node's ordered prefix."""

    def __init__(self, node, X, y):
        super().__init__(node, X, y)
        self._n_classes = int(y.max()) + 1
        self._cut_pattern_cache = {}
        self._prefix = None
        self._rank = None
        self._sum_prefix = None
        self._h_prefix_y = None

    def column(self, index):
        index = int(index)
        if index not in self.columns:
            col = self.X[:, index]
            order = (
                self.node.last_sorted_indices
                if self.node.last_sorted_att == index
                else None
            )
            self.columns[index] = discretize_numeric(
                col, self.y, self._n_classes, order, self._cut_pattern_cache
            )
            self.node.n_msu_numeric_discretizations_ += 1
            self.node.n_msu_columns_discretized_ += 1
        return self.columns[index]

    def _marginal(self, index):
        if index not in self._marginal_entropies:
            self._marginal_entropies[index] = mstat_utils._joint_entropy_columns(
                self.column(index)
            )
        return self._marginal_entropies[index]

    def score(self, y, subset):
        subset = np.asarray(subset, dtype=np.int64)
        if subset.size == 0:
            return 0.0
        if y is not self.y or subset.ndim != 1:
            return super().score(y, subset)
        indices = tuple(map(int, subset))
        if min(indices) < 0 or max(indices) >= self.X.shape[1]:
            return super().score(y, subset)
        prefix, candidate = indices[:-1], indices[-1]
        if self._class_entropy is None:
            self._class_entropy = mstat_utils._joint_entropy_columns(y)
        if self._prefix != prefix:
            cols = [self.column(i) for i in prefix]
            self._rank = _ordered_ranks(cols, len(y))
            self._sum_prefix = self._class_entropy
            for i in prefix:
                self._sum_prefix += self._marginal(i)
            self._prefix = prefix
            self._h_prefix_y = None

        col = self.column(candidate)
        sum_h = self._sum_prefix + self._marginal(candidate)
        # Match RFMSUOPT's arithmetic and the repeated-feature denominator.
        if candidate in prefix or int(col.min()) == int(col.max()):
            if self._h_prefix_y is None:
                constant = np.zeros(len(y), dtype=np.int64)
                counts = _ordered_histogram(self._rank, constant, y, self._n_classes)
                self._h_prefix_y = stat_utils.entropy_fromhistogram(counts)
            h_joint = self._h_prefix_y
        else:
            counts = _ordered_histogram(self._rank, col, y, self._n_classes)
            h_joint = stat_utils.entropy_fromhistogram(counts)
        if sum_h == 0.0:
            return 0.0
        n_variables = subset.size + 1
        return float(n_variables / (n_variables - 1) * ((sum_h - h_joint) / sum_h))


class TreeMSUOPTCYFast2(TreeMSUOPTCYFast):
    """Same candidate builder; indexed numeric route, reference fallback."""

    def _coerce_node_X(self, X):
        if isinstance(X, _NumericRows):
            return X
        return super()._coerce_node_X(X)

    def _discretize_msu_for_node(self, X, y_int):
        if isinstance(X, _NumericRows):
            return _NodeDiscretizationFast2(self, X, y_int)
        return super()._discretize_msu_for_node(X, y_int)

    def distribution(self, props, dists, att, X, y, weights):
        if not isinstance(X, _NumericRows):
            return super().distribution(props, dists, att, X, y, weights)
        # Finite columns, valid class codes and bounded nonnegative weights
        # enter only from the guarded training route. Same argsort and scan.
        col = X[:, att]
        order = np.argsort(col)
        self.last_sorted_indices = order
        self.last_sorted_att = att
        fast = (
            self._fast_entropy
            and getattr(self.gain, "__func__", None) is TreeMSUOPT.gain
        )
        split, dist = _opt_kernels.scan_numeric(
            col[order],
            y[order],
            weights[order],
            len(order),
            self.n_classes,
            self.prior_val,
            self.gain,
            fast,
        )
        props[0] = np.sum(dist, axis=1).astype(float)
        total = float(np.sum(props[0]))
        if np.isclose(total, 0.0):
            props[0][:] = 1.0 / len(props[0])
        else:
            props[0] = props[0] / total
        # No missing values in the eligible path.
        dists[0] = dist
        return split

    def split_data_msu(self, X, X_msu_discrete, y, weights, row_ids):
        if not isinstance(X, _NumericRows):
            return super().split_data_msu(X, X_msu_discrete, y, weights, row_ids)
        left = X[:, self.attribute] < self.splitPoint
        return [
            (X[mask], None, y[mask], weights[mask], row_ids[mask])
            for mask in (left, ~left)
        ]


class TreeClassifierMSUOPTCYFast2(TreeClassifierMSUOPTCYFast):
    """Fast2 retains the native constructor, including global fallback."""

    _node_class = TreeMSUOPTCYFast2

    def _coerce_fit_X(self, X):
        if isinstance(X, _NumericRows):
            return X
        return super()._coerce_fit_X(X)

    def infer_feature_types(self, X):
        if isinstance(X, _NumericRows):
            return ["numeric"] * X.shape[1]
        return super().infer_feature_types(X)

    def fit(
        self,
        X,
        y,
        feature_types=None,
        feature_names=None,
        sample_weight=None,
        X_msu_discrete=None,
        rediscretize_msu_per_node=True,
        use_joblib_discretization=None,
        discretization_n_jobs=None,
    ):
        require_cython()
        X = _numeric_rows(X, feature_types, sample_weight, rediscretize_msu_per_node)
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
