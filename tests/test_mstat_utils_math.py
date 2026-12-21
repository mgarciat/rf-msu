# SPDX-License-Identifier: GPL-3.0-or-later

"""Mathematical oracle and property tests for multivariate information measures."""

from itertools import product

import numpy as np
import pytest
from rfmsu import mstat_utils as m


def independent_entropy(matrix):
    """Independent oracle: count observed joint tuples and use p*log2(p)."""
    matrix = np.asarray(matrix)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.shape[0] == 0:
        return 0.0
    _, counts = np.unique(matrix, axis=0, return_counts=True)
    p = counts / counts.sum()
    return -float(np.sum(p * np.log2(p)))


def theoretical_msu(matrix):
    matrix = np.asarray(matrix)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.shape[1] < 2:
        return 0.0
    hs = sum(independent_entropy(matrix[:, i]) for i in range(matrix.shape[1]))
    if hs == 0:
        return 0.0
    h = independent_entropy(matrix)
    n = matrix.shape[1]
    return n / (n - 1) * (hs - h) / hs


@pytest.mark.parametrize("size", [2, 3, 4, 5])
def test_identical_binary_variables_theoretical_one(size):
    x = np.tile([0, 1], 20)
    mat = np.stack([x] * size, axis=1)
    assert m.msuXy(mat[:, :-1], mat[:, -1], range(size - 1)) == pytest.approx(1)


@pytest.mark.parametrize("seed", range(15))
def test_msu_matches_independent_entropy_oracle(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, size=(80, 4))
    y = rng.integers(0, 2, size=80)
    for k in (1, 2, 3, 4):
        expected = theoretical_msu(np.column_stack((X[:, :k], y)))
        assert m.msuXy(X, y, range(k)) == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize("seed", range(10))
def test_joint_entropy_xy_matches_tuple_counting(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 4, size=(64, 4))
    y = rng.integers(0, 3, size=64)
    td = X.T
    nv = np.array([4] * 4)
    for k in (1, 2, 3, 4):
        expected = independent_entropy(np.column_stack([X[:, :k], y]))
        assert m.joint_entropy_for_row_features_XY(
            td, nv, range(k), y, 3
        ) == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize("seed", range(10))
def test_joint_entropy_x_matches_tuple_counting(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, size=(64, 4))
    td = X.T
    nv = [3] * 4
    for k in (1, 2, 3, 4):
        expected = independent_entropy(X[:, :k])
        assert m.joint_entropy_for_row_features_X(td, nv, range(k)) == pytest.approx(
            expected, abs=1e-12, rel=0
        )


def test_xor_joint_msu_known_value():
    x = np.tile([0, 0, 1, 1], 20)
    z = np.tile([0, 1, 0, 1], 20)
    y = x ^ z
    # H(x)=H(z)=H(y)=1, H(x,z,y)=2 -> MSU=(3/2)*(1/3)=0.5
    assert m.msuXy(np.column_stack((x, z)), y, [0, 1]) == pytest.approx(0.5)


def test_fast_msu_permutation_invariance():
    rng = np.random.default_rng(42)
    X = rng.integers(0, 3, (100, 3))
    y = rng.integers(0, 2, 100)
    p = rng.permutation(100)
    assert m.msuXy(X, y, [0, 2]) == pytest.approx(m.msuXy(X[p], y[p], [0, 2]))


def test_fast_msu_category_relabeling():
    rng = np.random.default_rng(22)
    X = rng.integers(0, 3, (100, 3))
    y = rng.integers(0, 2, 100)
    X2 = X.copy()
    X2[:, 0] = np.array([2, 0, 1])[X[:, 0]]
    assert m.msuXy(X, y, [0, 2]) == pytest.approx(m.msuXy(X2, y, [0, 2]))


def test_legacy_joint_entropy_constant_prefix_should_equal_target():
    x = np.zeros(16, dtype=int)
    y = np.tile([0, 1], 8)
    td = np.stack([x, x, y])
    nv = np.array([1, 1, 2])
    assert m.joint_entropy_for_row_features_X(td, nv, [0, 1, 2]) == pytest.approx(1.0)


def test_complete_factorial_independence():
    matrix = np.array(list(product(range(3), range(2), range(2))))
    X, y = matrix[:, :2], matrix[:, 2]
    for fn in (m.msuXy, m.msuXy_legacy):
        assert fn(X, y, [0, 1]) == pytest.approx(0.0, abs=1e-12, rel=0)


def test_constant_feature_with_identical_target():
    y = np.tile([0, 1], 16)
    X = np.column_stack((np.zeros_like(y), y))
    # Three variables: marginal entropy sum 2, joint entropy 1.
    for fn in (m.msuXy, m.msuXy_legacy):
        assert fn(X, y, [0, 1]) == pytest.approx(0.75, abs=1e-12, rel=0)
        assert fn(X, y, [1, 0]) == pytest.approx(0.75, abs=1e-12, rel=0)


@pytest.mark.parametrize("seed", range(6))
def test_msu_gapped_categories_against_oracle(seed):
    rng = np.random.default_rng(seed)
    X = rng.choice([0, 2, 5], size=(60, 4))
    y = rng.choice([0, 3], size=60)
    for indices in ([2], [3, 0], [1, 3, 2]):
        expected = theoretical_msu(np.column_stack((X[:, indices], y)))
        for fn in (m.msuXy, m.msuXy_legacy):
            assert fn(X, y, indices) == pytest.approx(expected, abs=1e-12, rel=0)
