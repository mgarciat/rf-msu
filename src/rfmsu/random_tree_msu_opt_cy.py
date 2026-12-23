# SPDX-License-Identifier: GPL-3.0-or-later
"""Cython acceleration for RFMSUOPT; lazy discretization and MSU stay intact."""

from dataclasses import dataclass

import numpy as np

from . import stat_utils
from .random_tree_msu_opt import (
    TreeMSUOPT,
    TreeClassifierMSUOPT,
    _NodeDiscretizationOPT,
)

try:
    from . import _opt_kernels
except ImportError:
    _opt_kernels = None

CYTHON_AVAILABLE = _opt_kernels is not None


def require_cython():
    """Reject an uncompiled public model instead of silently reporting OPT timings."""
    if not CYTHON_AVAILABLE:
        raise ImportError(
            'Cython kernels are not built. Install "rfmsu[cython]", then run '
            '"python -m rfmsu.build_opt_kernels" and start a fresh Python process.'
        )


class _NodeDiscretizationOPTCY(_NodeDiscretizationOPT):
    """Same ordered histogram as np.unique(axis=0), with native row counting."""

    def _joint_entropy(self, joint):
        if not CYTHON_AVAILABLE or joint.shape[0] == 0:
            return super()._joint_entropy(joint)
        # Lexicographic order (first column primary), exactly matching
        # np.unique(axis=0) for signed integer-coded discrete observations.
        joint = np.ascontiguousarray(joint, dtype=np.int64)
        order = np.lexsort(joint.T[::-1])
        counts = _opt_kernels.count_sorted_rows(joint, order)
        return stat_utils.entropy_fromhistogram(counts)


@dataclass
class TreeMSUOPTCY(TreeMSUOPT):
    """Exact mode: native loops, original NumPy information gain."""

    _fast_entropy = False

    def _make_child_node(self, **kwargs):
        return type(self)(**kwargs)

    def _discretize_msu_for_node(self, X, y_int):
        return _NodeDiscretizationOPTCY(self, X, y_int)

    def distribution(self, props, dists, att, X, y, weights):
        # Categorical attributes, unusual input, or unbuilt extension:
        # execute the original RFMSUOPT path.
        if (
            not CYTHON_AVAILABLE
            or self.feature_types is None
            or self.feature_types[att] not in ("numeric", "real")
            or self.n_classes is None
            or self.n_classes <= 0
        ):
            return super().distribution(props, dists, att, X, y, weights)

        X = np.asarray(X, dtype=object)
        y = np.asarray(y, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float64)
        if (
            y.ndim != 1
            or weights.ndim != 1
            or len(y) != len(X)
            or len(weights) != len(X)
            or np.any(y < 0)
            or np.any(y >= self.n_classes)
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
            or np.any(weights > 1e150)
        ):
            return super().distribution(props, dists, att, X, y, weights)

        candidate_values = X[:, att]
        col = candidate_values.astype(float)
        # Keep NumPy's exceptional-arithmetic path for extreme/infinite
        # features, rather than silently suppressing warnings or exceptions.
        if np.any(np.isinf(col)) or np.any(np.abs(col) > 1e300):
            return super().distribution(props, dists, att, X, y, weights)

        non_missing_mask = ~np.isnan(col)
        non_missing_indices = np.where(non_missing_mask)[0]
        missing_indices = np.where(~non_missing_mask)[0]
        sorted_non_missing_indices = non_missing_indices[
            np.argsort(col[non_missing_indices])
        ]
        sorted_indices = np.concatenate([sorted_non_missing_indices, missing_indices])
        self.last_sorted_indices = sorted_indices.copy()
        self.last_sorted_att = att

        candidate_values = candidate_values[sorted_indices]
        y_sorted = y[sorted_indices]
        weights_sorted = weights[sorted_indices]
        col_sorted = col[sorted_indices]

        # Honor custom gain implementations even when fast mode is selected.
        fast = (
            self._fast_entropy
            and getattr(self.gain, "__func__", None) is TreeMSUOPT.gain
        )
        split_point, dist = _opt_kernels.scan_numeric(
            col_sorted,
            y_sorted,
            weights_sorted,
            len(sorted_non_missing_indices),
            self.n_classes,
            self.prior_val,
            self.gain,
            fast,
        )

        props[0] = np.sum(dist, axis=1).astype(float)
        total_props = float(np.sum(props[0]))
        if np.isclose(total_props, 0.0):
            props[0][:] = 1.0 / len(props[0])
        else:
            props[0] = props[0] / total_props

        _opt_kernels.add_missing(
            candidate_values,
            y_sorted,
            weights_sorted,
            dist,
            props[0],
            self.is_missing_value,
            self.is_missing_value is TreeMSUOPT.is_missing_value,
        )
        dists[0] = dist
        return split_point


class TreeMSUOPTCYFast(TreeMSUOPTCY):
    """Opt-in C entropy with a near-tie fallback; not a bitwise guarantee."""

    _fast_entropy = True


class TreeClassifierMSUOPTCY(TreeClassifierMSUOPT):
    _node_class = TreeMSUOPTCY
    cython_available = CYTHON_AVAILABLE

    def fit(self, *args, **kwargs):
        require_cython()
        return super().fit(*args, **kwargs)

    def _make_root_node(self, **kwargs):
        return self._node_class(**kwargs)


class TreeClassifierMSUOPTCYFast(TreeClassifierMSUOPTCY):
    _node_class = TreeMSUOPTCYFast
