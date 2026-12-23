# SPDX-License-Identifier: GPL-3.0-or-later
# Portions derived from or adapted from Weka Java source code.
# Copyright (C) 2001-2012 University of Waikato, Hamilton, New Zealand.
# Original MSU Java extensions:
# Copyright (C) 2023 University Pablo de Olavide, Spain.
# Python translation and adaptation:
# Miguel Garcia-Torres and Thomas Vanhaeren.
# See LICENSE and NOTICE.md for further information.

"""RFMSU-OPT: RFMSU-LD with node-local entropy caching and column-only sorting.

The base algorithm, candidate selection, random stream, weights, discretizer
and MSU expression are unchanged. No Cython or new dependency is required.
"""

from dataclasses import dataclass

import numpy as np

from . import mstat_utils
from .random_tree_msu_ld import (
    _NodeDiscretization,
    TreeClassifierMSULD,
    TreeMSULD,
)


class _NodeDiscretizationOPT(_NodeDiscretization):
    """Reuse the LD column cache and additionally cache marginal entropies.

    The node observations and encoded target are fixed throughout scoring.
    The caches are scoped to this node and not retained in the fitted tree.
    Joint entropy is still evaluated for every ordered candidate subset.
    """

    def __init__(self, node, X, y):
        super().__init__(node, X, y)
        self._marginal_entropies = {}
        self._class_entropy = None

    def _joint_entropy(self, joint):
        """Ordered joint counts using the original RFMSU entropy implementation."""
        return mstat_utils._joint_entropy_columns(joint)

    def score(self, y, subset):
        subset = np.asarray(subset, dtype=np.int64)
        if subset.size == 0:
            return 0.0
        if np.any(subset < 0) or np.any(subset >= self.X.shape[1]):
            raise ValueError(f"MSU feature indices out of range: {subset.tolist()}")

        # The builder passes precisely the target used to construct this
        # node's cache. Preserve LD's behavior for other callers/subset shapes.
        if y is not self.y or subset.ndim != 1:
            return super().score(y, subset)

        y_arr = np.asarray(y, dtype=np.int64).ravel()
        if self.X.shape[0] != y_arr.shape[0]:
            raise ValueError("Xd e y deben tener el mismo numero de instancias.")

        columns = [self.column(index) for index in subset]
        if self._class_entropy is None:
            self._class_entropy = mstat_utils._joint_entropy_columns(y_arr)

        # Same joint observations (ordered features, including repetitions,
        # followed by Y), without building and reindexing an extra matrix.
        joint = np.column_stack([*columns, y_arr])
        h_joint = self._joint_entropy(joint)

        # Preserve *exactly* the addition order in mstat_utils.msuXy:
        # H(Y), followed by every feature in the original subset order.
        # A repeated attribute contributes its entropy again.
        sum_h = self._class_entropy
        for index, col in zip(subset, columns):
            index = int(index)
            if index not in self._marginal_entropies:
                self._marginal_entropies[index] = mstat_utils._joint_entropy_columns(
                    col
                )
            sum_h += self._marginal_entropies[index]

        if sum_h == 0.0:
            return 0.0
        n_variables = subset.size + 1
        return float(n_variables / (n_variables - 1) * ((sum_h - h_joint) / sum_h))


@dataclass
class TreeMSUOPT(TreeMSULD):
    """Optimized LD node, preserving LD's counters and inherited MSU scoring.

    Numeric split evaluation sorts only the candidate column instead of
    making a row-reordered copy of every predictor. Nominal splits use the
    inherited implementation unchanged.
    """

    def _make_child_node(self, **kwargs):
        return TreeMSUOPT(**kwargs)

    def _discretize_msu_for_node(self, X, y_int):
        return _NodeDiscretizationOPT(self, X, y_int)

    def distribution(self, props, dists, att, X, y, weights):
        """Compute the weighted numeric split without copying the matrix.

        The numerical operation order follows TreeMSU.distribution from
        RFMSU 0.3.0. In particular, keep the same sort, information gain,
        strict comparison, midpoint rule and fractional missing-value
        distribution. Do not convert the original object values used for
        missing-value checks to floats.
        """
        if self.feature_types is None:
            return super().distribution(props, dists, att, X, y, weights)
        if self.feature_types[att] not in ("numeric", "real"):
            return super().distribution(props, dists, att, X, y, weights)
        if self.n_classes is None:
            raise ValueError(
                "self.n_classes no puede ser None. Debe fijarse desde RandomTreeMSU."
            )

        split_point = np.nan
        self.last_sorted_indices = None
        self.last_sorted_att = -1

        X = np.asarray(X, dtype=object)
        y = np.asarray(y, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape[0] != X.shape[0]:
            raise ValueError("weights debe tener la misma longitud que X e y.")

        n_instances = X.shape[0]
        n_classes = self.n_classes
        curr_dist = np.zeros((2, n_classes), dtype=float)
        dist = np.zeros((2, n_classes), dtype=float)

        # Keep the original object column for the final missing-value loop.
        candidate_values = X[:, att]
        col = candidate_values.astype(float)
        non_missing_mask = ~np.isnan(col)
        non_missing_indices = np.where(non_missing_mask)[0]
        missing_indices = np.where(~non_missing_mask)[0]
        sorted_non_missing_indices = non_missing_indices[
            np.argsort(col[non_missing_indices])
        ]
        sorted_indices = np.concatenate([sorted_non_missing_indices, missing_indices])

        self.last_sorted_indices = sorted_indices.copy()
        self.last_sorted_att = att

        # OPT: O(n) reordered predictor values rather than O(n*d).
        candidate_values = candidate_values[sorted_indices]
        y_sorted = y[sorted_indices]
        weights_sorted = weights[sorted_indices]
        col_sorted = col[sorted_indices]
        index_of_first_missing_value = len(sorted_non_missing_indices)

        for j in range(index_of_first_missing_value):
            cls = int(y_sorted[j])
            curr_dist[1, cls] += weights_sorted[j]

        prior_val = self.prior_val(curr_dist)
        dist[:, :] = curr_dist
        curr_split = col_sorted[0] if index_of_first_missing_value > 0 else np.nan
        best_val = -np.inf

        for i in range(index_of_first_missing_value):
            att_val = col_sorted[i]

            if att_val > curr_split:
                curr_val = self.gain(curr_dist, prior_val)

                if curr_val > best_val:
                    best_val = curr_val
                    split_point = (att_val + curr_split) / 2.0
                    if split_point <= curr_split:
                        split_point = att_val
                    dist[:, :] = curr_dist

                curr_split = att_val

            cls = int(y_sorted[i])
            w = weights_sorted[i]
            curr_dist[0, cls] += w
            curr_dist[1, cls] -= w

        props[0] = np.sum(dist, axis=1).astype(float)
        total_props = float(np.sum(props[0]))
        if np.isclose(total_props, 0.0):
            props[0][:] = 1.0 / len(props[0])
        else:
            props[0] = props[0] / total_props

        # Preserve the same row order, original values and accumulation order.
        for i in range(n_instances):
            if self.is_missing_value(candidate_values[i]):
                cls = int(y_sorted[i])
                w = weights_sorted[i]
                for j in range(dist.shape[0]):
                    dist[j, cls] += w * props[0][j]

        dists[0] = dist
        return split_point


class TreeClassifierMSUOPT(TreeClassifierMSULD):
    """RFMSU-OPT tree: inherited LD constructor and fit API."""

    def _make_root_node(self, **kwargs):
        return TreeMSUOPT(**kwargs)
