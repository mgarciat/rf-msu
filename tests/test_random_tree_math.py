# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent mathematical invariants for weighted entropy-based random trees."""

import numpy as np
import pytest
from rfmsu.random_tree import Tree, TreeClassifier


@pytest.mark.parametrize(
    "counts,expected",
    [([[5, 0], [0, 5]], 1), ([[2, 2], [2, 2]], 0), ([[3, 0], [1, 0]], 0)],
)
def test_exact_information_gain(counts, expected):
    t = Tree(debug=False)
    c = np.asarray(counts, float)
    assert t.gain(c, t.prior_val(c)) == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize("seed", range(12))
def test_information_gain_is_conditional_entropy_reduction(seed):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 30, size=(4, 3)).astype(float)
    n = c.sum()
    p = c.sum(axis=0) / n
    hparent = -(p[p > 0] * np.log2(p[p > 0])).sum()
    hchild = 0
    for row in c:
        if row.sum():
            q = row / row.sum()
            hchild += row.sum() / n * (-(q[q > 0] * np.log2(q[q > 0])).sum())
    t = Tree(debug=False)
    assert t.prior_val(c) == pytest.approx(hparent, abs=1e-10, rel=0)
    assert t.gain(c, t.prior_val(c)) == pytest.approx(
        hparent - hchild, abs=1e-10, rel=0
    )
    assert t.gain(c, t.prior_val(c)) >= -1e-10


@pytest.mark.parametrize("seed", range(10))
def test_probabilities_are_normalized_and_predict_consistent(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(50, 2))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    t = TreeClassifier(seed=seed, debug=False, minNum=2).fit(x, y)
    pred = t.predict(x)
    p = t.predict_proba(x)
    assert p.shape == (50, 2)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12)
    np.testing.assert_array_equal(pred, t.classes_[np.argmax(p, axis=1)])


@pytest.mark.parametrize("seed", range(6))
def test_training_instance_permutation_invariance_on_unique_split(seed):
    x = np.arange(20, dtype=float).reshape(-1, 1)
    y = np.array([0] * 10 + [1] * 10)
    rng = np.random.default_rng(seed)
    order = rng.permutation(20)
    a = TreeClassifier(debug=False, seed=42).fit(x, y)
    b = TreeClassifier(debug=False, seed=42).fit(x[order], y[order])
    np.testing.assert_array_equal(a.predict(x), b.predict(x))


@pytest.mark.parametrize("seed", range(8))
def test_split_preserves_total_sample_weight(seed):
    rng = np.random.default_rng(seed)
    X = np.asarray(rng.integers(0, 2, size=(12, 1)), dtype=object)
    X[0, 0] = None
    w = rng.random(12) + 0.1
    tree = Tree(
        debug=False,
        feature_types=["categorical"],
        categorical_values={0: [0, 1]},
        n_classes=2,
    )
    tree.attribute = 0
    tree.proportion = np.array([0.2, 0.8])
    tree.classDistribution = np.array([1.0, 1.0])
    parts = tree.split_data(X, np.arange(12) % 2, w)
    assert sum(z.sum() for _, _, z in parts) == pytest.approx(w.sum())
