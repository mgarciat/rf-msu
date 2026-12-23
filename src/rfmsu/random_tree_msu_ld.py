# SPDX-License-Identifier: GPL-3.0-or-later
# Portions derived from or adapted from Weka Java source code.
# Copyright (C) 2001-2012 University of Waikato, Hamilton, New Zealand.
# Original MSU Java extensions:
# Copyright (C) 2023 University Pablo de Olavide, Spain.
# Python translation and adaptation:
# Miguel Garcia-Torres and Thomas Vanhaeren.
# See LICENSE and NOTICE.md for further information.

"""MSU random trees with lazy, node-local discretization (RFMSU-LD)."""

from dataclasses import dataclass, field

import numpy as np

from . import disc_utils
from . import mstat_utils
from .random_tree_msu import TreeMSU, TreeClassifierMSU


class _NodeDiscretization:
    """Cache integer-encoded columns for the current node only.

    The row order, target labels, missing-value encoding and discretization
    backend are identical to the eager node discretization. Do not retain
    this object in the fitted tree or reuse it in a different node.
    """

    def __init__(self, node, X, y):
        self.node = node
        self.X = X
        self.y = y
        self.columns = {}

    def column(self, index):
        index = int(index)
        if index in self.columns:
            return self.columns[index]

        feature_type = self.node.feature_types[index]
        column = self.X[:, index]

        if feature_type == "categorical":
            values = []
            for value in column:
                if self.node.is_missing_value(value):
                    continue
                if value not in values:
                    values.append(value)

            mapping = {value: i for i, value in enumerate(values)}
            missing_code = len(mapping)
            encoded = np.array([
                missing_code if self.node.is_missing_value(value)
                else mapping[value]
                for value in column
            ], dtype=np.int64)

        elif feature_type in ("numeric", "real"):
            data = np.asarray(column, dtype=float).reshape(-1, 1)
            discretization = disc_utils.FayyadIranisDiscretization(data, self.y)
            # Match the original local transform, including the optional
            # Numba backend and its handling of NaN/infinite observations.
            encoded = discretization.model.transform(data)[:, 0]
            self.node.n_msu_numeric_discretizations_ += 1
        else:
            raise ValueError(f"Unknown feature type in column {index}: {feature_type}")

        self.columns[index] = encoded
        self.node.n_msu_columns_discretized_ += 1
        return encoded

    def score(self, y, subset):
        subset = np.asarray(subset, dtype=np.int64)
        if subset.size == 0:
            return 0.0
        if np.any(subset < 0) or np.any(subset >= self.X.shape[1]):
            raise ValueError(f"MSU feature indices out of range: {subset.tolist()}")

        # Preserve the order and multiplicity of the original path, including
        # repeated features permitted by TreeMSU. Compact indices refer to
        # this temporary matrix, not the indices in the original data.
        compact = np.column_stack([self.column(index) for index in subset])
        compact_indices = np.arange(subset.size, dtype=np.int64)
        return float(mstat_utils.msuXy(compact, y, compact_indices))


@dataclass
class TreeMSULD(TreeMSU):
    """TreeMSU variant that discretizes local columns only when scored.

    Stopping criteria, candidates, split distributions, random generator,
    MSU, and tree prediction are inherited from the original node builder.
    """

    n_msu_columns_discretized_: int = field(default=0, init=False)
    n_msu_numeric_discretizations_: int = field(default=0, init=False)

    def _make_child_node(self, **kwargs):
        return TreeMSULD(**kwargs)

    def _discretize_msu_for_node(self, X, y_int):
        # The original builder calls this only after checking whether the
        # node should be a leaf. Constructing the cache performs no encoding.
        return _NodeDiscretization(self, X, y_int)

    def _msu_score(self, X_msu_discrete, y, trial_subset):
        if isinstance(X_msu_discrete, _NodeDiscretization):
            return X_msu_discrete.score(y, trial_subset)
        # Precomputed/global discretization retains the original behavior.
        return super()._msu_score(X_msu_discrete, y, trial_subset)


class TreeClassifierMSULD(TreeClassifierMSU):
    """Native random tree with lazy local MSU discretization.

    The constructor and fit parameters are inherited. With
    rediscretize_msu_per_node=False, the original global mode is retained.
    """

    def _make_root_node(self, **kwargs):
        return TreeMSULD(**kwargs)
