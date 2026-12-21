# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit tests for RFMSU supervised discretization."""

import numpy as np
import pandas as pd
import pytest
from rfmsu import disc_utils as du


def _training():
    x = np.r_[np.linspace(-5, -1, 30), np.linspace(1, 5, 30)]
    y = np.r_[np.zeros(30, dtype=int), np.ones(30, dtype=int)]
    return np.column_stack((x, x * 2, np.ones(60))), y


@pytest.mark.parametrize(
    "v,expected", [(0, 0.0), (1, 0.0), (2, 2 * np.log(2)), (-1, 0.0)]
)
def test_xlogx_scalar_values(v, expected):
    np.testing.assert_allclose(du._xlogx_counts(v), expected)


def test_xlogx_vector():
    np.testing.assert_allclose(du._xlogx_counts([0, 1, 2]), [0, 0, 2 * np.log(2)])


@pytest.mark.parametrize(
    "counts,expected",
    [([0, 0], 0.0), ([1, 1], 1.0), ([4, 0], 0.0), ([1, 1, 1, 1], 2.0)],
)
def test_entropy_counts(counts, expected):
    assert du._entropy_counts(counts) == pytest.approx(expected)


def test_conditional_entropy_tables_batched_and_empty():
    tables = np.array([[[2, 0], [0, 2]], [[1, 1], [1, 1]], [[0, 0], [0, 0]]])
    np.testing.assert_allclose(du._conditional_entropy_count_tables(tables), [0, 1, 0])
    assert du._conditional_entropy_count_tables(tables[0]) == pytest.approx(0)


def test_model_thresholds_getter_setter_str():
    model = du.MDLBasedDiscretizationModel([[0.0, 2.0], []])
    assert len(model.get_cut_points()) == 2
    assert "2 feature(s)" in str(model)
    model.set_cut_points([[1.0], [3.0, 4.0]])
    np.testing.assert_array_equal(model._cutpoint_lengths, [1, 2])
    np.testing.assert_allclose(model._cutpoint_matrix[0, :1], [1.0])
    assert np.isinf(model._cutpoint_matrix[0, 1])


def test_model_zero_features_and_no_cuts():
    empty = du.MDLBasedDiscretizationModel([])
    assert empty.transform(np.empty((2, 0)), use_numba=False).shape == (2, 0)
    model = du.MDLBasedDiscretizationModel([[]])
    np.testing.assert_array_equal(
        model.transform([[1], [-1]], use_numba=False), [[0], [0]]
    )


def test_boundary_right_side_and_one_row():
    model = du.MDLBasedDiscretizationModel([[0, 2], [5]])
    X = np.array([[-1, 4], [0, 5], [2, 6], [3, 7]], dtype=float)
    expected = np.array([[0, 0], [1, 1], [2, 1], [2, 1]])
    np.testing.assert_array_equal(model.transform(X, use_numba=False), expected)
    np.testing.assert_array_equal(model.discretize([0, 5]), [1, 1])
    np.testing.assert_array_equal(model.transform(np.array([2, 6])), [2, 1])
    np.testing.assert_array_equal(model.transform(X), expected)


@pytest.mark.parametrize("bad", [np.zeros((1, 1, 2)), np.zeros(())])
def test_transform_wrong_rank(bad):
    with pytest.raises(ValueError, match="matriz 2D"):
        du.MDLBasedDiscretizationModel([[0]]).transform(bad)


def test_transform_wrong_features():
    with pytest.raises(ValueError, match="columnas"):
        du.MDLBasedDiscretizationModel([[0]]).transform(np.zeros((2, 2)))


@pytest.mark.skipif(not du.NUMBA_AVAILABLE, reason="numba not installed")
def test_numba_explicit_and_implicit():
    model = du.MDLBasedDiscretizationModel([[0, 2], [5]])
    X = np.array([[-1, 4], [0, 5], [2, 6]], dtype=float)
    expected = model.transform(X, use_numba=False)
    np.testing.assert_array_equal(model.transform(X, use_numba=True), expected)
    assert du._transform_numba is not None


def test_numba_forced_fallback(monkeypatch):
    monkeypatch.setattr(du, "_transform_numba", None)
    model = du.MDLBasedDiscretizationModel([[1]])
    np.testing.assert_array_equal(model.transform([[1]], use_numba=True), [[1]])


def test_abstract_class_cannot_instantiate():
    X, y = _training()
    with pytest.raises(TypeError):
        du.MDLBasedDiscretization(X, y)


def test_fit_sequential_cutpoint_and_constant_feature():
    X, y = _training()
    mdl = du.FayyadIranisDiscretization(X, y, use_joblib=False)
    assert mdl.num_classes == 2
    assert len(mdl.model.cut_points) == 3
    np.testing.assert_allclose(mdl.model.cut_points[0], [0.0])
    np.testing.assert_allclose(mdl.model.cut_points[1], [0.0])
    assert np.isinf(mdl.model.cut_points[2][0])
    bins = mdl.model.transform(X, use_numba=False)
    assert np.unique(bins[:, 0]).size == 2
    assert np.unique(bins[:, 2]).size == 1


def test_build_model_refit_and_single_feature_helper():
    X, y = _training()
    mdl = du.FayyadIranisDiscretization(X, y)
    np.testing.assert_allclose(mdl._calculate_feature_cut_points(X[:, 0], y), [0])
    mdl.build_discretization_model(X, y)
    np.testing.assert_allclose(mdl.model.cut_points[0], [0])


def test_recursive_segments_no_candidates_and_too_short():
    X, y = _training()
    mdl = du.FayyadIranisDiscretization(X, y)
    assert mdl.calculate_cut_points(np.array([0.0]), np.array([0]), 0, 1) is None
    assert (
        mdl.calculate_cut_points(np.array([0.0, 0.0]), np.array([0, 1]), 0, 2) is None
    )
    assert (
        mdl.calculate_cut_points(np.array([0.0, 1.0]), np.array([0, 0]), 0, 2) is None
    )


def test_mdl_split_test_true_and_false():
    X, y = _training()
    mdl = du.FayyadIranisDiscretization(X, y)
    prior = np.array([30.0, 30.0])
    assert mdl.split_test(prior, np.array([[30.0, 0.0], [0.0, 30.0]]), 60, 59)
    assert not mdl.split_test(prior, np.array([[15.0, 15.0], [15.0, 15.0]]), 60, 59)


def test_parallel_matches_sequential():
    X, y = _training()
    a = du.FayyadIranisDiscretization(X, y, use_joblib=False)
    b = du.FayyadIranisDiscretization(X, y, use_joblib=True, n_jobs=2)
    for aa, bb in zip(a.model.cut_points, b.model.cut_points):
        np.testing.assert_allclose(aa, bb)


def test_parallel_requested_without_joblib_falls_back(monkeypatch):
    monkeypatch.setattr(du, "JOBLIB_AVAILABLE", False)
    X, y = _training()
    mdl = du.FayyadIranisDiscretization(X, y, use_joblib=True)
    assert len(mdl.model.cut_points) == 3


def test_global_discretize_dataframe_outputs():
    X, y = _training()
    df = pd.DataFrame(X, columns=["f1", "f2", "constant"])
    df["class"] = np.where(y == 0, "low", "high")
    output, model = du.discretize(df)
    assert isinstance(output, pd.DataFrame)
    assert list(output.columns) == list(df.columns)
    assert set(output["class"]) == {0, 1}
    np.testing.assert_array_equal(
        output.iloc[:, :-1], model.transform(X, use_numba=False)
    )


def test_single_feature_joblib_request_uses_sequential(monkeypatch):
    X, y = _training()

    def unexpected_parallel(*args, **kwargs):
        pytest.fail("A single feature must not start a parallel executor")

    monkeypatch.setattr(du, "Parallel", unexpected_parallel)
    model = du.FayyadIranisDiscretization(X[:, :1], y, use_joblib=True)
    np.testing.assert_allclose(model.model.cut_points[0], [0.0])


def test_recursive_multiple_thresholds():
    # Three successive pure class segments force recursively accepted splits.
    x = np.arange(90, dtype=float)
    y = np.repeat([0, 1, 0], 30)
    mdl = du.FayyadIranisDiscretization(x[:, None], y)
    np.testing.assert_allclose(mdl.model.cut_points[0], [29.5, 59.5])
    bins = mdl.model.transform(x[:, None], use_numba=False)[:, 0]
    np.testing.assert_array_equal(np.unique(bins), [0, 1, 2])


def test_recursive_split_with_nonempty_left_subtree():
    """A late first threshold must also recurse into the left segment."""
    x = np.arange(80, dtype=float)
    y = np.repeat([0, 1, 0], [10, 10, 60])
    mdl = du.FayyadIranisDiscretization(x[:, None], y, use_joblib=False)
    np.testing.assert_allclose(mdl.model.cut_points[0], [9.5, 19.5])


@pytest.mark.parametrize("unavailable", ["numba", "joblib", "both"])
def test_optional_dependencies_absent_during_import(unavailable, monkeypatch):
    """Check actual import-time fallback paths without uninstalling packages."""
    import builtins
    import runpy

    real_import = builtins.__import__
    disabled = {"numba", "joblib"} if unavailable == "both" else {unavailable}

    def import_without_optional(name, *args, **kwargs):
        if name.partition(".")[0] in disabled:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", import_without_optional)
        namespace = runpy.run_path(
            du.__file__, run_name=f"_optional_missing_{unavailable}"
        )

    assert namespace["NUMBA_AVAILABLE"] == (
        du.NUMBA_AVAILABLE and "numba" not in disabled
    )
    assert namespace["JOBLIB_AVAILABLE"] == (
        du.JOBLIB_AVAILABLE and "joblib" not in disabled
    )
    if "numba" in disabled:
        assert namespace["njit"] is None
        assert namespace["_transform_numba"] is None
    if "joblib" in disabled:
        assert namespace["Parallel"] is None
        assert namespace["delayed"] is None
