# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent mathematical invariants for Fayyad-Irani discretization."""

import numpy as np
import pytest
from rfmsu import disc_utils as du
from rfmsu import stat_utils as su


def _ent(counts):
    counts = np.asarray(counts, float)
    if counts.sum() == 0:
        return 0.0
    probs = counts[counts > 0] / counts.sum()
    return float(-(probs * np.log2(probs)).sum())


@pytest.mark.parametrize(
    "counts", [[0, 0], [1, 1], [1, 2, 3], [25, 0, 25], [2, 3, 5, 7]]
)
def test_entropy_matches_direct_shannon(counts):
    assert du._entropy_counts(counts) == pytest.approx(_ent(counts), abs=1e-12, rel=0)
    assert du._entropy_counts(counts) == pytest.approx(
        su.entropy_fromhistogram(counts), abs=1e-12, rel=0
    )


@pytest.mark.parametrize("seed", list(range(10)))
def test_conditional_entropy_matches_weighted_rows(seed):
    rng = np.random.default_rng(seed)
    table = rng.integers(0, 10, size=(3, 4)).astype(float)
    total = table.sum()
    expected = sum(row.sum() / total * _ent(row) for row in table)
    assert float(du._conditional_entropy_count_tables(table)) == pytest.approx(
        expected, abs=1e-12, rel=0
    )
    assert float(du._conditional_entropy_count_tables(table)) == pytest.approx(
        su.conditional_entropy_onrows(table), abs=1e-12, rel=0
    )


def test_mdl_cut_at_exact_midpoint_separable_classes():
    x = np.r_[np.full(30, -2.0), np.full(30, 2.0)]
    y = np.r_[np.zeros(30, int), np.ones(30, int)]
    result = du.FayyadIranisDiscretization(x.reshape(-1, 1), y)
    np.testing.assert_allclose(result.model.cut_points[0], [0.0])
    assert np.array_equal(
        result.model.transform(x.reshape(-1, 1), use_numba=False)[:, 0], y
    )


@pytest.mark.parametrize("seed", range(8))
def test_discretization_permutation_and_positive_affine_invariance(seed):
    rng = np.random.default_rng(seed)
    x = np.r_[rng.normal(-5, 0.3, 40), rng.normal(5, 0.3, 40)]
    labels = np.r_[np.zeros(40, int), np.ones(40, int)]
    p = rng.permutation(len(x))
    fitted = du.FayyadIranisDiscretization(x[:, None], labels)
    shuffled = du.FayyadIranisDiscretization(x[p, None], labels[p])
    np.testing.assert_allclose(fitted.model.cut_points[0], shuffled.model.cut_points[0])
    scaled = du.FayyadIranisDiscretization((x * 3 + 8)[:, None], labels)
    np.testing.assert_allclose(
        scaled.model.cut_points[0], np.asarray(fitted.model.cut_points[0]) * 3 + 8
    )


def test_repeated_rows_do_not_change_shannon_gain():
    prior = np.array([5.0, 5.0])
    split = np.array([[5.0, 0.0], [0.0, 5.0]])
    h0 = du._entropy_counts(prior)
    gain = h0 - float(du._conditional_entropy_count_tables(split))
    replicated = du._entropy_counts(prior * 10) - float(
        du._conditional_entropy_count_tables(split * 10)
    )
    assert gain == pytest.approx(1.0)
    assert replicated == pytest.approx(gain)


def test_constant_data_never_creates_finite_cut():
    X = np.ones((30, 2))
    y = np.r_[np.zeros(15, int), np.ones(15, int)]
    mdl = du.FayyadIranisDiscretization(X, y)
    for cp in mdl.model.cut_points:
        assert len(cp) == 1 and np.isinf(cp[0])
    assert np.all(mdl.model.transform(X, use_numba=False) == 0)


@pytest.mark.parametrize(
    "counts, candidate_count",
    [
        ([[30, 0], [0, 30]], 59),
        ([[15, 15], [15, 15]], 59),
        ([[2, 0], [0, 2]], 3),
        ([[30, 3, 2], [1, 25, 4]], 30),
        ([[15, 10, 4], [14, 11, 5]], 30),
    ],
)
def test_mdl_decision_against_direct_formula(counts, candidate_count):
    # Independent entropy calculation and the candidate-count MDL variant
    # implemented by RFMSU (not necessarily every external implementation).
    halves = np.asarray(counts)
    prior = halves.sum(axis=0)
    n = prior.sum()
    h0 = _ent(prior)
    h_left, h_right = map(_ent, halves)
    conditional = (halves[0].sum() * h_left + halves[1].sum() * h_right) / n
    k = np.count_nonzero(prior)
    k_left, k_right = np.count_nonzero(halves, axis=1)
    correction = np.log2(3 ** int(k) - 2) - k * h0
    correction += k_left * h_left + k_right * h_right
    threshold = (np.log2(candidate_count) + correction) / n
    x = np.arange(n)[:, None]
    y = np.repeat(np.arange(len(prior)), prior)
    mdl = du.FayyadIranisDiscretization(x, y)
    expected = h0 - conditional > threshold
    assert bool(mdl.split_test(prior, halves, n, candidate_count)) == bool(expected)
