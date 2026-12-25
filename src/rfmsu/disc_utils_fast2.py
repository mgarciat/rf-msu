# SPDX-License-Identifier: GPL-3.0-or-later
"""One-column Fayyad–Irani for finite numeric RFMSU-Fast2 nodes.

Use the reference entropy formulas, candidate order, midpoint, argmin and
MDL test. Class prefixes are exact integer counts represented in float64.
No change is made to disc_utils or to the other classifiers.
"""

import numpy as np

from . import disc_utils


def numeric_cutpoints(column, labels, n_classes, order=None, cache=None):
    """Fit the same cut points without fitting a temporary model object."""
    if order is None:
        order = np.argsort(column)
    values = column[order]
    n = len(values)
    sorted_labels = labels[order]
    if n < 2:
        return np.array([np.inf], dtype=np.float64)

    gaps = values[:-1] < values[1:]
    # The MDL cut *positions* depend only on sorted class labels and
    # distinct-value boundaries, not on the feature's actual magnitudes.
    # Small nodes frequently repeat these patterns across many candidates.
    key = None
    if cache is not None and n <= 64:
        key = (n_classes, sorted_labels.tobytes(), gaps.tobytes())
        if key in cache:
            cuts = cache[key]
            if not cuts:
                return np.array([np.inf], dtype=np.float64)
            indices = np.asarray(cuts, dtype=np.intp)
            return (values[indices] + values[indices + 1]) / 2.0

    # Build class prefix counts once for this column, not per MDL segment.
    prefix = np.zeros((n + 1, n_classes), dtype=np.float64)
    prefix[np.arange(1, n + 1), sorted_labels] = 1.0
    np.cumsum(prefix, axis=0, out=prefix)

    def cut(first, last):
        if last - first < 2:
            return []
        offsets = np.flatnonzero(gaps[first : last - 1])
        if offsets.size == 0:
            return []
        prior = prefix[last] - prefix[first]
        # Exactly the same counts and layout as calculate_cut_points.
        left = prefix[first + offsets + 1] - prefix[first]
        right = prior - left
        tables = np.stack((left, right), axis=1)
        entropies = disc_utils._conditional_entropy_count_tables(tables)
        pos = int(np.argmin(entropies))
        index = int(first + offsets[pos])
        gain = float(disc_utils._entropy_counts(prior) - entropies[pos])
        # Retain the reference MDL evaluation in its original shape/order.
        if gain <= 0 or not disc_utils.FayyadIranisDiscretization.split_test(
            None, prior, tables[pos], last - first, offsets.size
        ):
            return []
        return cut(first, index + 1) + [index] + cut(index + 1, last)

    cuts = cut(0, n)
    if key is not None and len(cache) < 4096:
        cache[key] = tuple(cuts)
    if not cuts:
        return np.array([np.inf], dtype=np.float64)
    indices = np.asarray(cuts, dtype=np.intp)
    return (values[indices] + values[indices + 1]) / 2.0


def discretize_numeric(column, labels, n_classes, order=None, cache=None):
    """Encode finite numeric values identically to the reference transform."""
    cuts = numeric_cutpoints(column, labels, n_classes, order, cache)
    # Both reference NumPy and Numba transforms use value >= cut.
    return np.searchsorted(cuts, column, side="right").astype(np.int64, copy=False)
