# SPDX-License-Identifier: GPL-3.0-or-later

"""Validate information measures against SciPy and scikit-learn.

SciPy computes entropy with base 2; mutual_info_score returns nats.
These dependencies are required for the reference suite, not optional skips.
"""

import numpy as np
import pytest
from scipy.stats import entropy as scipy_entropy
from sklearn.metrics import mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

from rfmsu import stat_utils as su

ATOL = 1e-10


def approx(value):
    return pytest.approx(value, abs=ATOL, rel=0)


@pytest.mark.parametrize(
    "hist",
    [
        [1, 1],
        [1, 3],
        [0, 0, 5],
        [2, 2, 2],
        [0, 0],
        [10, 20, 30, 40],
        [0.5, 1.5, 0, 3.25],
    ],
)
def test_entropy_histogram_against_scipy(hist):
    # RFMSU defines all-zero histogram entropy as zero, unlike SciPy.
    expected = 0.0 if not sum(hist) else scipy_entropy(hist, base=2)
    assert su.entropy_fromhistogram(hist) == approx(expected)


def assert_reference_metrics(x, y, nx, ny):
    """Check all paired measures, including unused category codes."""
    # sklearn's table contains only observed codes, in sorted order.
    # Pad using the actual codes, not their positions/ranks.
    table = contingency_matrix(x, y, sparse=False)
    padded = np.zeros((nx, ny), dtype=np.int64)
    padded[np.ix_(np.unique(x), np.unique(y))] = table
    np.testing.assert_array_equal(su.contingency_table_nvalues(x, nx, y, ny), padded)
    np.testing.assert_array_equal(
        su.contingency_table(x, y), padded[: x.max() + 1, : y.max() + 1]
    )

    hx_ref = scipy_entropy(padded.sum(axis=1), base=2)
    hy_ref = scipy_entropy(padded.sum(axis=0), base=2)
    hxy_ref = scipy_entropy(padded.ravel(), base=2)
    mi_ref = mutual_info_score(x, y) / np.log(2)
    # Derive SU from independent inputs, with RFMSU's zero-entropy convention.
    denominator = hx_ref + hy_ref
    su_ref = 0.0 if denominator == 0 else 2 * mi_ref / denominator

    assert su.entropy(x) == approx(hx_ref)
    assert su.entropy(y) == approx(hy_ref)
    assert su.entropy_nvalues(x, nx) == approx(hx_ref)
    assert su.entropy_nvalues(y, ny) == approx(hy_ref)
    assert su.joint_entropy_nvalues(x, nx, y, ny) == approx(hxy_ref)
    assert su.conditional_entropy(x, y) == approx(hxy_ref - hy_ref)
    assert su.conditional_entropy(y, x) == approx(hxy_ref - hx_ref)
    assert su.conditional_entropy_nvalues(x, nx, y, ny) == approx(hxy_ref - hy_ref)
    assert su.conditional_entropy_onrows(padded) == approx(hxy_ref - hx_ref)
    assert su.mutual_information(x, y) == approx(mi_ref)
    assert su.mutual_information_nvalues(x, nx, y, ny) == approx(mi_ref)
    assert su.symmetrical_uncertainty(x, y) == approx(su_ref)
    assert su.symmetrical_uncertainty_nvalues(x, nx, y, ny) == approx(su_ref)


@pytest.mark.parametrize("seed", range(15))
def test_information_metrics_against_independent_references(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 5, size=150)
    y = rng.integers(0, 4, size=150)
    assert_reference_metrics(x, y, 5, 4)


@pytest.mark.parametrize("seed", range(10))
def test_small_samples_with_sparse_category_codes(seed):
    rng = np.random.default_rng(seed + 500)
    # Missing intermediate and trailing categories are deliberate.
    x = rng.choice([0, 2, 5], size=7)
    y = rng.choice([1, 4, 6], size=7)
    assert_reference_metrics(x, y, 8, 9)


@pytest.mark.parametrize(
    "x, y, nx, ny",
    [
        ([0, 0, 2, 2, 2], [1, 1, 0, 1, 0], 3, 2),
        ([0, 0, 1, 1], [0, 1, 0, 1], 2, 2),
        ([0, 1, 2, 3], [0, 0, 1, 1], 4, 2),
        ([2, 2, 2, 2], [0, 1, 0, 1], 4, 3),
        ([2, 2, 2, 2], [5, 5, 5, 5], 4, 7),
        ([2], [3], 4, 5),
    ],
)
def test_reference_deterministic_edge_cases(x, y, nx, ny):
    assert_reference_metrics(np.array(x), np.array(y), nx, ny)


@pytest.mark.parametrize(
    "table",
    [
        [[1, 1], [1, 1]],
        [[4, 0, 2], [1, 5, 3]],
        [[0, 0], [3, 5]],
        [[3, 0, 0]],
        [[0, 0], [0, 0]],
        [[0.5, 1.5], [2.25, 0], [0, 0]],
    ],
)
def test_conditional_entropy_count_table_against_scipy(table):
    t = np.array(table, dtype=float)
    total = t.sum()
    if total == 0:
        expected = 0.0
    else:
        expected = sum(
            (row.sum() / total) * scipy_entropy(row, base=2)
            for row in t
            if row.sum() > 0
        )
    assert su.conditional_entropy_onrows(t) == approx(expected)
