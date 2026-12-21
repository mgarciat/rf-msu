# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit and edge-case tests for rfmsu.stat_utils."""

import numpy as np
import pytest
from rfmsu import stat_utils as su


@pytest.fixture
def independent():
    return np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])


@pytest.fixture
def identical():
    return np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])


def test_log2_scalar():
    assert su.log2(8) == pytest.approx(3)


def test_log2_array():
    np.testing.assert_allclose(su.log2([1, 2, 4]), [0, 1, 2])


def test_xlogx_array_zero_convention():
    np.testing.assert_allclose(su.xlogx([0, 1, 2]), [0, 0, 2 * np.log(2)])


def test_xlogx_scalar():
    assert su.xlogx(0) == pytest.approx(0)


def test_contingency_table_nvalues():
    result = su.contingency_table_nvalues([0, 0, 1, 1], 3, [0, 1, 0, 1], 2)
    np.testing.assert_array_equal(result, [[1, 1], [1, 1], [0, 0]])
    assert result.dtype == np.int64


def test_contingency_table_inferred():
    np.testing.assert_array_equal(
        su.contingency_table([0, 0, 1, 1], [0, 1, 0, 1]), [[1, 1], [1, 1]]
    )


@pytest.mark.parametrize(
    "hist,expected", [([2, 2], 1), ([4, 0], 0), ([0, 0], 0), ([1, 1, 1, 1], 2)]
)
def test_entropy_fromhistogram(hist, expected):
    assert su.entropy_fromhistogram(hist) == pytest.approx(expected)


def test_entropy_fromhistogram_dtype():
    assert su.entropy_fromhistogram([1, 1], dtype=np.float32) == pytest.approx(1)


def test_entropy_nvalues():
    assert su.entropy_nvalues([0, 0, 1, 1], 3) == pytest.approx(1)


def test_entropy_nvalues_empty():
    assert su.entropy_nvalues([], 2) == 0


def test_entropy():
    assert su.entropy([0, 0, 1, 1]) == pytest.approx(1)


def test_conditional_entropy_onrows_empty_array():
    """Check that an empty contingency table has zero entropy."""
    ctable = np.empty((0, 0))

    result = su.conditional_entropy_onrows(ctable)

    assert result == 0.0


def test_conditional_entropy_onrows_independent():
    assert su.conditional_entropy_onrows([[1, 1], [1, 1]]) == pytest.approx(1)


def test_conditional_entropy_onrows_deterministic():
    assert su.conditional_entropy_onrows([[2, 0], [0, 2]]) == pytest.approx(0)


def test_conditional_entropy_onrows_empty():
    assert su.conditional_entropy_onrows([[0, 0], [0, 0]]) == 0


def test_conditional_entropy_nvalues_independent(independent):
    x, y = independent
    assert su.conditional_entropy_nvalues(x, 2, y, 2) == pytest.approx(1)


def test_conditional_entropy_identical(identical):
    x, y = identical
    assert su.conditional_entropy(x, y) == pytest.approx(0)


def test_joint_entropy_nvalues_independent(independent):
    x, y = independent
    assert su.joint_entropy_nvalues(x, 2, y, 2) == pytest.approx(2)


def test_joint_entropy_nvalues_identical(identical):
    x, y = identical
    assert su.joint_entropy_nvalues(x, 2, y, 2) == pytest.approx(1)


def test_mutual_information_nvalues_identical(identical):
    x, y = identical
    assert su.mutual_information_nvalues(x, 2, y, 2) == pytest.approx(1)


def test_mutual_information_independent(independent):
    x, y = independent
    assert su.mutual_information(x, y) == pytest.approx(0)


def test_symmetrical_uncertainty_nvalues_identical(identical):
    x, y = identical
    assert su.symmetrical_uncertainty_nvalues(x, 2, y, 2) == pytest.approx(1)


def test_symmetrical_uncertainty_independent(independent):
    x, y = independent
    assert su.symmetrical_uncertainty(x, y) == pytest.approx(0)


def test_symmetrical_uncertainty_both_constant_should_be_zero():
    assert su.symmetrical_uncertainty([0, 0], [0, 0]) == pytest.approx(0)


def test_information_identity(independent):
    x, y = independent
    assert su.mutual_information(x, y) == pytest.approx(
        su.entropy(x) - su.conditional_entropy(x, y)
    )


def test_joint_entropy_symmetry(independent):
    x, y = independent
    assert su.joint_entropy_nvalues(x, 2, y, 2) == pytest.approx(
        su.joint_entropy_nvalues(y, 2, x, 2)
    )


def test_xlogx_nonpositive_convention():
    # The helper deliberately returns zero for nonpositive inputs.
    np.testing.assert_allclose(su.xlogx([-3, 0, 1, 4]), [0, 0, 0, 4 * np.log(4)])


def test_empty_integer_encoded_variables():
    # Explicit integer arrays match the module's documented input domain.
    x = np.empty(0, dtype=np.int64)
    np.testing.assert_array_equal(
        su.contingency_table_nvalues(x, 2, x, 3), np.zeros((2, 3), dtype=np.int64)
    )
    assert su.contingency_table(x, x).shape == (0, 0)
    assert su.entropy(x) == 0.0
    assert su.conditional_entropy(x, x) == 0.0
    assert su.joint_entropy_nvalues(x, 2, x, 3) == 0.0
    assert su.mutual_information(x, x) == 0.0
    assert su.symmetrical_uncertainty(x, x) == 0.0


def test_contingency_explicit_unused_categories_on_both_axes():
    x = [0, 2, 2]
    y = [2, 0, 2]
    expected = [[0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]]
    np.testing.assert_array_equal(su.contingency_table_nvalues(x, 4, y, 4), expected)


@pytest.mark.parametrize("hist", [[], [0.0], [0.0, 0.0]])
def test_zero_total_histogram(hist):
    assert su.entropy_fromhistogram(hist) == 0.0


def test_weighted_histogram_float_counts():
    # Non-integer counts are supported by this histogram utility.
    expected = -(0.25 * np.log2(0.25) + 0.75 * np.log2(0.75))
    assert su.entropy_fromhistogram([0.5, 1.5]) == pytest.approx(
        expected, abs=1e-10, rel=0
    )


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0)])
def test_empty_table_shapes(shape):
    assert su.conditional_entropy_onrows(np.empty(shape)) == 0.0
