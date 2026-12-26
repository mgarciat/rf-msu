"""Regression tests for the public RFMSU API."""

import inspect
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rfmsu
import rfmsu.sklearn as adapters

from rfmsu.random_forest_msu import (
    RandomForestMSU as OriginalRFMSU,
)

from sklearn.base import clone
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split


def test_native_base_alias():
    assert rfmsu.RandomForestMSUBase is OriginalRFMSU


def test_native_default_alias():
    expected = (
        rfmsu.RandomForestMSUOPTCYFast2
        if rfmsu.CYTHON_AVAILABLE
        else rfmsu.RandomForestMSUOPT
    )

    assert rfmsu.RandomForestMSU is expected


def test_sklearn_base_alias():
    assert (
        rfmsu.RFMSUBaseClassifier
        is adapters.RandomForestMSUBase
    )

    assert (
        adapters.RandomForestMSUBase
        is adapters.RandomForestMSU
    )


def test_sklearn_default_alias():
    expected = (
        adapters.RandomForestMSUOPTCYFast2
        if rfmsu.CYTHON_AVAILABLE
        else adapters.RandomForestMSUOPT
    )

    assert rfmsu.RFMSUClassifier is expected
    assert adapters.RandomForestMSUDefault is expected


def test_native_sklearn_mapping():
    assert (
        rfmsu.RFMSUClassifier._native_class
        is rfmsu.RandomForestMSU
    )

    assert (
        rfmsu.RFMSUBaseClassifier._native_class
        is rfmsu.RandomForestMSUBase
    )


@pytest.mark.parametrize(
    "suffix",
    ["LD", "OPT", "OPTCY", "OPTCYFast", "OPTCYFast2"],
)
def test_explicit_variant_aliases(suffix):
    native = getattr(
        rfmsu, "RandomForestMSU" + suffix
    )

    adapter = getattr(
        adapters, "RandomForestMSU" + suffix
    )

    public_adapter = getattr(
        rfmsu, "RFMSU" + suffix + "Classifier"
    )

    assert public_adapter is adapter
    assert adapter._native_class is native


def test_native_constructor_compatibility():
    assert (
        inspect.signature(rfmsu.RandomForestMSU)
        == inspect.signature(rfmsu.RandomForestMSUBase)
    )


def test_sklearn_constructor_compatibility():
    assert (
        inspect.signature(rfmsu.RFMSUClassifier)
        == inspect.signature(rfmsu.RFMSUBaseClassifier)
    )


@pytest.mark.parametrize(
    "name",
    ["RFMSUClassifier", "RFMSUBaseClassifier"],
)
def test_sklearn_clone(name):
    cls = getattr(rfmsu, name)

    estimator = cls(
        numIterations=5,
        random_state=42,
        n_jobs=1,
    )

    cloned = clone(estimator)

    assert type(cloned) is type(estimator)
    assert cloned.get_params() == estimator.get_params()


@pytest.mark.parametrize(
    "loader", [load_iris, load_wine]
)
@pytest.mark.parametrize(
    "mode", ["sample", "weighted"]
)
@pytest.mark.parametrize(
    "local", [True, False]
)
def test_default_matches_base(loader, mode, local):
    X, y = loader(return_X_y=True)

    Xtr, Xte, ytr, _ = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    params = dict(
        numIterations=5,
        random_state=42,
        n_jobs=1,
        bootstrap_mode=mode,
        rediscretize_msu_per_node=local,
    )

    models = [
        rfmsu.RandomForestMSUBase(**params),
        rfmsu.RandomForestMSU(**params),
        rfmsu.RFMSUBaseClassifier(**params),
        rfmsu.RFMSUClassifier(**params),
    ]

    for model in models:
        model.fit(Xtr, ytr)

    reference = models[0]

    for model in models[1:]:
        np.testing.assert_array_equal(
            reference.predict(Xte),
            model.predict(Xte),
        )

        np.testing.assert_array_equal(
            reference.predict_proba(Xte),
            model.predict_proba(Xte),
        )


@pytest.mark.parametrize(
    "name",
    [
        "RandomForestMSU",
        "RandomForestMSUBase",
        "RFMSUClassifier",
        "RFMSUBaseClassifier",
    ],
)
def test_public_api_pickle_roundtrip(name):
    X, y = load_iris(return_X_y=True)

    cls = getattr(rfmsu, name)

    model = cls(
        numIterations=5,
        random_state=42,
        n_jobs=1,
    )

    model.fit(X, y)

    restored = pickle.loads(pickle.dumps(model))

    assert type(restored) is type(model)

    np.testing.assert_array_equal(
        model.predict(X),
        restored.predict(X),
    )

    np.testing.assert_array_equal(
        model.predict_proba(X),
        restored.predict_proba(X),
    )


def test_default_without_compiled_extension(tmp_path):
    source = Path(rfmsu.__file__).resolve().parent
    destination = tmp_path / "rfmsu"

    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(
            "*.so",
            "*.pyd",
            "__pycache__",
        ),
    )

    script = """
import sys
import importlib.util

sys.path.insert(0, sys.argv[1])

import rfmsu
import rfmsu.sklearn as adapters

from pathlib import Path
from sklearn.datasets import load_iris

assert Path(rfmsu.__file__).resolve().parent == (
    Path(sys.argv[1]) / "rfmsu"
).resolve()

assert not rfmsu.CYTHON_AVAILABLE

assert importlib.util.find_spec(
    "rfmsu._opt_kernels"
) is None

assert (
    rfmsu.RandomForestMSU
    is rfmsu.RandomForestMSUOPT
)

assert (
    rfmsu.RFMSUClassifier
    is adapters.RandomForestMSUOPT
)

X, y = load_iris(return_X_y=True)

for cls in (
    rfmsu.RandomForestMSU,
    rfmsu.RFMSUClassifier,
):
    model = cls(numIterations=2, random_state=42)
    model.fit(X, y)
    assert model.predict(X).shape == y.shape
"""

    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, (
        result.stdout + result.stderr
    )
