# SPDX-License-Identifier: GPL-3.0-or-later

"""External references using scipy.stats.entropy and sklearn mutual_info_score."""

import numpy as np
import pytest
from rfmsu import mstat_utils as m
from scipy.stats import entropy as scipy_entropy
from sklearn.metrics import mutual_info_score


def scipy_joint_entropy(mat):
    mat = np.asarray(mat)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    _, counts = np.unique(mat, axis=0, return_counts=True)
    return float(scipy_entropy(counts, base=2))


@pytest.mark.parametrize("seed", range(12))
def test_joint_entropy_external_scipy(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 4, (100, 4))
    y = rng.integers(0, 3, 100)
    assert m.joint_entropy_nvalues(X[:, 0], 4, y, 3) == pytest.approx(
        scipy_joint_entropy(np.column_stack([X[:, 0], y]))
    )
    assert m._joint_entropy_columns(X[:, :3]) == pytest.approx(
        scipy_joint_entropy(X[:, :3])
    )
    assert m.joint_entropy_for_row_features_XY(
        X.T, [4] * 4, [0, 1, 2], y, 3
    ) == pytest.approx(scipy_joint_entropy(np.column_stack([X[:, :3], y])))


@pytest.mark.parametrize("seed", range(12))
def test_msu_against_scipy_joint_and_marginals(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, (100, 3))
    y = rng.integers(0, 2, 100)
    matrix = np.column_stack((X[:, :2], y))
    hsum = sum(scipy_joint_entropy(matrix[:, j]) for j in range(3))
    expected = (3 / 2) * (hsum - scipy_joint_entropy(matrix)) / hsum
    assert m.msuXy(X, y, [0, 1]) == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize("seed", range(12))
def test_pairwise_msu_against_sklearn_mi(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 4, 100)
    y = rng.integers(0, 3, 100)
    hx = scipy_joint_entropy(x)
    hy = scipy_joint_entropy(y)
    expected = 2 * (mutual_info_score(x, y) / np.log(2)) / (hx + hy)
    assert m.msuXy(x.reshape(-1, 1), y, [0]) == pytest.approx(
        expected, abs=1e-12, rel=0
    )
