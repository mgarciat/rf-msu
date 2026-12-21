# SPDX-License-Identifier: GPL-3.0-or-later

"""Mathematical validation tests for stat_utils (run with pytest).

The expected values come from analytical distributions and information-theory
identities.  This file does not depend on SciPy or scikit-learn.
"""

import numpy as np
import pytest
from rfmsu import stat_utils as su

ATOL = 1e-10


def approx(value):
    return pytest.approx(value, abs=ATOL, rel=0)


@pytest.mark.parametrize(
    "hist, expected",
    [
        ([1, 1], 1.0),
        ([1, 1, 1, 1], 2.0),
        ([3, 1], 2 - 0.75 * np.log2(3)),  # H(3/4,1/4)
        ([5, 0, 0], 0.0),
        ([0, 0], 0.0),
        ([2, 2, 2], np.log2(3)),
    ],
)
def test_entropy_known_histograms(hist, expected):
    assert su.entropy_fromhistogram(hist) == approx(expected)


def test_entropy_uniform_and_constant():
    assert su.entropy(np.repeat(np.arange(8), 3)) == approx(3.0)
    assert su.entropy(np.full(12, 2)) == approx(0.0)


def test_independent_variables_exact_distribution():
    x = np.array([0, 0, 1, 1])
    y = np.array([0, 1, 0, 1])
    assert su.contingency_table(x, y).tolist() == [[1, 1], [1, 1]]
    assert su.entropy(x) == approx(1)
    assert su.conditional_entropy(x, y) == approx(1)
    assert su.joint_entropy_nvalues(x, 2, y, 2) == approx(2)
    assert su.mutual_information(x, y) == approx(0)
    assert su.symmetrical_uncertainty(x, y) == approx(0)


def test_identical_variables_exact_distribution():
    x = np.array([0, 0, 1, 1])
    assert su.conditional_entropy(x, x) == approx(0)
    assert su.joint_entropy_nvalues(x, 2, x, 2) == approx(1)
    assert su.mutual_information(x, x) == approx(1)
    assert su.symmetrical_uncertainty(x, x) == approx(1)


def test_binary_symmetric_channel_exact_distribution():
    # P(X=0)=P(X=1)=1/2; error probability p=1/4.
    x = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    binary_entropy = -(0.25 * np.log2(0.25) + 0.75 * np.log2(0.75))
    expected_mi = 1 - binary_entropy
    assert su.conditional_entropy(x, y) == approx(binary_entropy)
    assert su.mutual_information(x, y) == approx(expected_mi)
    assert su.symmetrical_uncertainty(x, y) == approx(expected_mi)


def test_known_conditional_entropy_table():
    # Each row is a conditional distribution with 3/4 vs 1/4.
    table = np.array([[3, 1], [1, 3]])
    expected = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert su.conditional_entropy_onrows(table) == approx(expected)


def test_frequency_replication_invariance():
    x = np.array([0, 0, 1, 1, 1, 2, 2])
    y = np.array([0, 1, 1, 2, 2, 0, 1])
    assert su.entropy(x) == approx(su.entropy(np.repeat(x, 7)))
    for fun in (
        su.conditional_entropy,
        su.mutual_information,
        su.symmetrical_uncertainty,
    ):
        assert fun(x, y) == approx(fun(np.repeat(x, 7), np.repeat(y, 7)))


def test_joint_distribution_explicit_categories_and_unused_categories():
    x = np.array([0, 2, 0, 2])
    y = np.array([1, 1, 0, 0])
    assert su.contingency_table_nvalues(x, 4, y, 3).tolist() == [
        [1, 1, 0],
        [0, 0, 0],
        [1, 1, 0],
        [0, 0, 0],
    ]
    assert su.entropy_nvalues(x, 4) == approx(1.0)
    assert su.mutual_information_nvalues(x, 4, y, 3) == approx(0.0)


@pytest.mark.parametrize("seed", range(20))
def test_information_theory_identities_random(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 5, size=120)
    y = rng.integers(0, 4, size=120)
    hx, hy = su.entropy(x), su.entropy(y)
    hx_given_y = su.conditional_entropy(x, y)
    hy_given_x = su.conditional_entropy(y, x)
    mi = su.mutual_information(x, y)
    mi_reverse = su.mutual_information(y, x)
    joint = su.joint_entropy_nvalues(x, 5, y, 4)
    su_xy = su.symmetrical_uncertainty(x, y)

    assert mi == approx(hx - hx_given_y)
    assert mi == approx(hy - hy_given_x)
    assert mi == approx(mi_reverse)
    assert joint == approx(hx + hy_given_x)
    assert joint == approx(hy + hx_given_y)
    assert -ATOL <= hx_given_y <= hx + ATOL
    assert -ATOL <= hy_given_x <= hy + ATOL
    assert -ATOL <= mi <= min(hx, hy) + ATOL
    assert -ATOL <= su_xy <= 1 + ATOL
    assert su_xy == approx(su.symmetrical_uncertainty(y, x))
    assert su.contingency_table(x, y).sum() == x.size


@pytest.mark.parametrize("seed", range(10))
def test_row_permutation_and_category_relabeling_invariance(seed):
    rng = np.random.default_rng(seed + 900)
    x = rng.integers(0, 3, size=80)
    y = rng.integers(0, 4, size=80)
    order = rng.permutation(len(x))
    # A bijective permutation of labels must preserve MI and SU.
    relabel_x = np.array([2, 0, 1])[x]
    relabel_y = np.array([3, 2, 0, 1])[y]
    assert su.mutual_information(x, y) == approx(
        su.mutual_information(x[order], y[order])
    )
    assert su.mutual_information(x, y) == approx(
        su.mutual_information(relabel_x, relabel_y)
    )
    assert su.symmetrical_uncertainty(x, y) == approx(
        su.symmetrical_uncertainty(relabel_x, relabel_y)
    )


def test_two_constant_variables_su_convention_zero():
    x = np.zeros(10, dtype=int)
    y = np.ones(10, dtype=int)
    assert su.symmetrical_uncertainty(x, y) == approx(0.0)


def test_asymmetric_conditional_entropy_direction():
    # Y is a deterministic coarsening of X:
    # H(X)=2 bits, H(Y)=1 bit, H(Y|X)=0, H(X|Y)=1.
    x = np.array([0, 1, 2, 3])
    y = np.array([0, 0, 1, 1])
    assert su.entropy(x) == approx(2.0)
    assert su.entropy(y) == approx(1.0)
    assert su.conditional_entropy(x, y) == approx(1.0)
    assert su.conditional_entropy(y, x) == approx(0.0)
    assert su.conditional_entropy_nvalues(x, 4, y, 2) == approx(1.0)
    assert su.conditional_entropy_nvalues(y, 2, x, 4) == approx(0.0)
    table = su.contingency_table(x, y)
    assert su.conditional_entropy_onrows(table) == approx(0.0)
    assert su.conditional_entropy_onrows(table.T) == approx(1.0)
    assert su.joint_entropy_nvalues(x, 4, y, 2) == approx(2.0)
    assert su.mutual_information(x, y) == approx(1.0)
    assert su.symmetrical_uncertainty(x, y) == approx(2.0 / 3.0)


def test_independent_nonuniform_discrete_variables():
    # Exact product distribution with marginals (3/4, 1/4) and (2/3, 1/3).
    counts = np.array([[6, 3], [2, 1]])
    x = np.repeat([0, 0, 1, 1], counts.ravel())
    y = np.repeat([0, 1, 0, 1], counts.ravel())
    expected_hx = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    expected_hy = -(2 / 3 * np.log2(2 / 3) + 1 / 3 * np.log2(1 / 3))
    assert su.conditional_entropy(x, y) == approx(expected_hx)
    assert su.conditional_entropy(y, x) == approx(expected_hy)
    assert su.joint_entropy_nvalues(x, 2, y, 2) == approx(expected_hx + expected_hy)
    assert su.mutual_information(x, y) == approx(0.0)
    assert su.symmetrical_uncertainty(x, y) == approx(0.0)


def test_one_constant_variable():
    x = np.zeros(8, dtype=np.int64)
    y = np.tile([0, 1], 4)
    assert su.conditional_entropy(x, y) == approx(0.0)
    assert su.conditional_entropy(y, x) == approx(1.0)
    assert su.mutual_information(x, y) == approx(0.0)
    assert su.symmetrical_uncertainty(x, y) == approx(0.0)
    assert su.symmetrical_uncertainty(y, x) == approx(0.0)


@pytest.mark.parametrize("scale", [0.25, 2.0, 10.0])
def test_histogram_scaling_invariance(scale):
    hist = np.array([1.0, 2.0, 4.0, 0.0])
    table = np.array([[1.0, 2.0], [4.0, 0.0]])
    assert su.entropy_fromhistogram(scale * hist) == approx(
        su.entropy_fromhistogram(hist)
    )
    assert su.conditional_entropy_onrows(scale * table) == approx(
        su.conditional_entropy_onrows(table)
    )
