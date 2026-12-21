# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit tests for mstat_utils. Run: python -m pytest -v tests/test_mstat_utils.py"""

import numpy as np
import pytest
from rfmsu import mstat_utils as m


@pytest.fixture
def case():
    x = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    z = x.copy()
    data = np.stack([x, y, z])
    return data, np.array([2, 2, 2]), x, y, z


def test_joint_two(case):
    _, _, x, y, _ = case
    assert m.joint_entropy_nvalues(x, 2, y, 2) == pytest.approx(2)


def test_concatenate_with_output(case):
    _, _, x, y, _ = case
    out = np.empty(len(x), dtype=int)
    assert m.concatenate_features(x, y, out) == 4
    assert out.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]


def test_concatenate_without_output(case):
    _, _, x, y, _ = case
    assert m.concatenate_features(x, y) == 4


def test_concatenate_repeated_pairs():
    out = np.empty(4, dtype=int)
    assert m.concatenate_features([2, 2, 4, 2], [7, 7, 1, 7], out) == 2
    np.testing.assert_array_equal(out, [0, 0, 1, 0])


@pytest.mark.parametrize(
    "x,y,a,match",
    [
        ([0], [0, 1], None, "longitud"),
        ([0, 1], [0, 1], np.zeros(1, dtype=int), "longitud"),
    ],
)
def test_concatenate_bad_lengths(x, y, a, match):
    with pytest.raises(ValueError, match=match):
        m.concatenate_features(x, y, a)


def test_concatenate_empty():
    a = np.empty(0, dtype=int)
    assert m.concatenate_features([], [], a) == 0


def test_row_feature_single_pair_triple(case):
    data, nv, _, _, _ = case
    assert m.joint_entropy_for_row_features_X(data, nv, [0]) == pytest.approx(1)
    assert m.joint_entropy_for_row_features_X(data, nv, [0, 1]) == pytest.approx(2)
    assert m.joint_entropy_for_row_features_X(data, nv, [0, 1, 2]) == pytest.approx(2)


@pytest.mark.parametrize(
    "fn", [m.joint_entropy_for_row_features_X, m.joint_entropy_for_row_features_XY]
)
def test_empty_selected_raises(fn, case):
    data, nv, x, _, _ = case
    with pytest.raises(ValueError, match="vacío"):
        if fn is m.joint_entropy_for_row_features_X:
            fn(data, nv, [])
        else:
            fn(data, nv, [], x, 2)


def test_row_feature_constant_paths():
    data = np.zeros((4, 8), dtype=int)
    nv = np.ones(4, dtype=int)
    assert m.joint_entropy_for_row_features_X(data, nv, [0, 1, 2]) == 0
    assert m.joint_entropy_for_row_features_X(data, nv, [0, 1, 2, 3]) == 0


def test_row_feature_xy_various_lengths(case):
    data, nv, x, y, _ = case
    assert m.joint_entropy_for_row_features_XY(data, nv, [0], y, 2) == pytest.approx(2)
    assert m.joint_entropy_for_row_features_XY(data, nv, [0, 1], x, 2) == pytest.approx(
        2
    )
    assert m.joint_entropy_for_row_features_XY(
        data, nv, [0, 1, 2], y, 2
    ) == pytest.approx(2)


def test_msu_one_two_multiple(case):
    data, nv, x, y, z = case
    assert m.multivariate_symmetrical_uncertainty_X(data, nv, [0]) == 0
    assert m.multivariate_symmetrical_uncertainty_X(data, nv, [0, 1]) == pytest.approx(
        0
    )
    assert m.multivariate_symmetrical_uncertainty_X(data, nv, [0, 2]) == pytest.approx(
        1
    )
    assert m.multivariate_symmetrical_uncertainty_Xy(
        data, nv, [0], z, 2
    ) == pytest.approx(1)
    assert m.multivariate_symmetrical_uncertainty_Xy(
        data, nv, [1], z, 2
    ) == pytest.approx(0)


def test_msu_constants():
    dat = np.zeros((3, 10), dtype=int)
    nv = np.ones(3, dtype=int)
    y = np.zeros(10, dtype=int)
    assert m.multivariate_symmetrical_uncertainty_X(dat, nv, [0, 1, 2]) == 0
    assert m.multivariate_symmetrical_uncertainty_Xy(dat, nv, [0, 1], y, 1) == 0
    assert m.msuXy(dat.T, y, [0, 1]) == 0


def test_nvalues_per_feature(case):
    data, _, _, _, _ = case
    np.testing.assert_array_equal(m._nvalues_per_feature(data), [2, 2, 2])


def test_joint_entropy_columns_1d_2d_empty(case):
    data, _, x, y, _ = case
    assert m._joint_entropy_columns(x) == pytest.approx(1)
    assert m._joint_entropy_columns(np.stack([x, y], axis=1)) == pytest.approx(2)
    assert m._joint_entropy_columns(np.empty((0, 2), dtype=int)) == 0
    assert m._joint_entropy_columns(np.empty(0, dtype=int)) == 0


def test_fast_msu_empty_and_mismatch(case):
    data, _, x, y, _ = case
    assert m.msuXy(data.T, y, []) == 0
    assert m.msuXy_legacy(data.T, y, []) == 0
    with pytest.raises(ValueError, match="mismo numero"):
        m.msuXy(data.T, y[:-1], [0])


def test_fast_legacy_equivalence(case):
    data, _, x, y, _ = case
    for features in ([0], [1], [0, 1], [0, 1, 2]):
        assert m.msuXy(data.T, x, features) == pytest.approx(
            m.msuXy_legacy(data.T, x, features)
        )
