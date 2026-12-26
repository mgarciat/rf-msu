# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare the new public APIs against the unmodified RFMSU reference."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris, load_wine, make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import rfmsu
from rfmsu import sklearn as adapters
from rfmsu import random_tree_msu_opt_cy as cy


FORESTS = [
    "RandomForestMSULD",
    "RandomForestMSUOPT",
    "RandomForestMSUOPTCY",
    "RandomForestMSUOPTCYFast",
]
TREES = [
    "TreeClassifierMSULD",
    "TreeClassifierMSUOPT",
    "TreeClassifierMSUOPTCY",
    "TreeClassifierMSUOPTCYFast",
]


def require_variant(name):
    if "OPTCY" in name and not rfmsu.CYTHON_AVAILABLE:
        pytest.skip("Optional Cython extension not built")


def assert_nodes_equal(ref, other):
    for attr in (
        "attribute",
        "splitPoint",
        "msu_subset",
        "classDistribution",
        "proportion",
    ):
        np.testing.assert_equal(getattr(ref, attr), getattr(other, attr))
    if ref.treeNodes is None:
        assert other.treeNodes is None
    else:
        assert len(ref.treeNodes) == len(other.treeNodes)
        for a, b in zip(ref.treeNodes, other.treeNodes):
            assert_nodes_equal(a, b)


@pytest.mark.parametrize("name", FORESTS)
@pytest.mark.parametrize("mode", ["sample", "weighted"])
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("dataset", ["iris", "wine", "synthetic"])
def test_forest_against_original(name, mode, local, dataset):
    require_variant(name)
    if dataset == "synthetic":
        X, y = make_classification(
            n_samples=70,
            n_features=30,
            n_informative=6,
            n_redundant=4,
            n_classes=3,
            random_state=21,
        )
    else:
        X, y = (load_iris if dataset == "iris" else load_wine)(return_X_y=True)
    Xtr, Xte, ytr, _ = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    weights = np.random.default_rng(42).uniform(0.1, 2.0, len(ytr))
    weights[::9] = 0
    params = dict(
        numIterations=3,
        kValue=3,
        random_state=42,
        maxDepth=4,
        n_jobs=1,
        bootstrap_mode=mode,
        rediscretize_msu_per_node=local,
        computeAttributeImportance=True,
        calcOutOfBag=True,
    )
    ref = adapters.RandomForestMSUBase(**params).fit(Xtr, ytr, sample_weight=weights)
    model = clone(getattr(adapters, name)(**params))
    assert model.fit(Xtr, ytr, sample_weight=weights) is model
    restored = pickle.loads(pickle.dumps(model))
    for other in (model, restored):
        np.testing.assert_array_equal(ref.predict(Xte), other.predict(Xte))
        np.testing.assert_array_equal(ref.predict_proba(Xte), other.predict_proba(Xte))
        np.testing.assert_array_equal(ref.classes_, other.classes_)
        r, o = ref.native_estimator_, other.native_estimator_
        np.testing.assert_equal(r.oob_score_, o.oob_score_)
        np.testing.assert_equal(r.oob_decision_function_, o.oob_decision_function_)
        np.testing.assert_equal(r.bootstrap_indices_, o.bootstrap_indices_)
        np.testing.assert_equal(r.bootstrap_counts_, o.bootstrap_counts_)
        for a, b in zip(r.estimators_, o.estimators_):
            assert_nodes_equal(a.tree, b.tree)
            np.testing.assert_array_equal(a.impurityDecreasees, b.impurityDecreasees)


@pytest.mark.parametrize("name", TREES)
@pytest.mark.parametrize("local", [True, False])
def test_tree_and_pipeline(name, local):
    require_variant(name)
    X, y = load_iris(return_X_y=True)
    args = dict(kValue=3, seed=42, maxDepth=4, rediscretize_msu_per_node=local)
    ref = make_pipeline(StandardScaler(), adapters.TreeClassifierMSU(**args)).fit(X, y)
    model = clone(make_pipeline(StandardScaler(), getattr(adapters, name)(**args))).fit(
        X, y
    )
    np.testing.assert_array_equal(ref.predict_proba(X), model.predict_proba(X))
    assert_nodes_equal(
        ref.steps[-1][1].native_estimator_.tree,
        model.steps[-1][1].native_estimator_.tree,
    )


@pytest.mark.parametrize("name", FORESTS[1:])
def test_public_forest_alias(name):
    alias = name.replace("RandomForestMSU", "RFMSU") + "Classifier"
    assert getattr(rfmsu, alias) is getattr(adapters, name)
    assert getattr(rfmsu, name) is getattr(getattr(adapters, name), "_native_class")


@pytest.mark.parametrize("name", FORESTS[2:] + TREES[2:])
def test_missing_extension_is_explicit(monkeypatch, name):
    monkeypatch.setattr(cy, "CYTHON_AVAILABLE", False)
    X, y = load_iris(return_X_y=True)
    cls = getattr(rfmsu, name)
    params = {"numIterations": 1} if name.startswith("RandomForest") else {}
    with pytest.raises(ImportError, match="build_opt_kernels"):
        cls(**params).fit(X, y)
