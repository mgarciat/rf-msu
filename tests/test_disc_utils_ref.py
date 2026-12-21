# SPDX-License-Identifier: GPL-3.0-or-later

"""External reference checks against sklearn KBinsDiscretizer and SciPy entropy.

Note: sklearn uses different binning objectives, so learned boundaries are
NOT expected to match Fayyad-Irani MDL. The reference checks compare
shared semantics: bin assignment and independent entropy calculations.
"""

import numpy as np
import pytest
from scipy.stats import entropy as scipy_entropy
from sklearn.preprocessing import KBinsDiscretizer
from rfmsu import disc_utils as du


@pytest.mark.parametrize("seed", range(10))
def test_entropy_vs_scipy(seed):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 30, size=5)
    assert du._entropy_counts(counts) == pytest.approx(
        scipy_entropy(counts, base=2), abs=1e-12, rel=0
    )


@pytest.mark.parametrize("seed", range(10))
def test_conditional_entropy_vs_scipy_weighted(seed):
    rng = np.random.default_rng(seed)
    table = rng.integers(0, 10, size=(4, 3))
    expected = sum(
        row.sum() / table.sum() * scipy_entropy(row, base=2) for row in table
    )
    assert float(du._conditional_entropy_count_tables(table)) == pytest.approx(
        expected, abs=1e-12, rel=0
    )


def test_transform_matches_sklearn_fixed_edges_semantics():
    # With externally supplied boundaries, both tools must assign identical bins.
    values = np.array([[-2.0], [0.0], [0.2], [1.0], [2.0], [3.0]])
    our = du.MDLBasedDiscretizationModel([[0.0, 2.0]])
    sk = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform")
    sk.fit(np.array([[-2.0], [4.0]]))
    # sklearn's uniform edges are [ -2, 0, 2, 4 ]; internal edges are [0, 2]
    np.testing.assert_allclose(sk.bin_edges_[0][1:-1], [0, 2])
    np.testing.assert_array_equal(
        our.transform(values, use_numba=False), sk.transform(values).astype(int)
    )


def test_sklearn_kbins_monotone_bins_and_our_bins():
    x = np.linspace(-1.5, 1.5, 40).reshape(-1, 1)
    mdl = du.MDLBasedDiscretizationModel([[-1.0, 1.0]])
    sk = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform")
    sk.fit(np.array([[-3.0], [3.0]]))
    # Compare common property, not numerical equality of distinct learned thresholds.
    for encoded in (mdl.transform(x, use_numba=False), sk.transform(x)):
        assert np.all(np.diff(encoded[:, 0]) >= 0)
        assert encoded.min() >= 0
        assert encoded.max() <= 2
