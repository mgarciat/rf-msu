# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired RFMSU / RFMSU-LD equivalence and training-time benchmark.

The default protocol matches the real high-dimensional benchmark: 100 trees,
three stratified folds, weighted bootstrap, and per-node discretization.
Use --trees 1 for a quick pilot, not a scientific performance conclusion.
"""

import argparse
from itertools import product
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.datasets import (
    load_iris, load_wine, load_breast_cancer, make_classification,
)
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from rfmsu import TreeMSU, TreeMSULD
from rfmsu.sklearn import RandomForestMSUBase, RandomForestMSULD

from benchmark_real_high_dimensional_data import (
    DATASETS, candidate_features, csv_write, environment, forest_complexity,
    json_write, load_dense_numeric_arff, sha256,
)


CLASSIC = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}


# Reproduce the generators and seeds used by examples 06 and 08.
DATA_SEED = 42
DIMENSIONS = (20, 100, 300)
INTERACTIONS = {
    "xor_numeric": (2, "numeric"),
    "xor_categorical": (2, "categorical"),
    "conditional_numeric": (3, "numeric"),
    "conditional_categorical": (3, "categorical"),
}
SYNTHETIC = {f"synthetic_{d}": d for d in DIMENSIONS}


def make_interaction_data(n_signals):
    rng = np.random.default_rng(DATA_SEED)
    patterns = np.array(list(product([0, 1], repeat=n_signals)), dtype=np.int64)
    signals = np.repeat(patterns, 50, axis=0)
    if n_signals == 2:
        y = signals[:, 0] ^ signals[:, 1]
    else:
        y = signals[:, 2] ^ (signals[:, 0] & signals[:, 1])
    noise = rng.integers(0, 2, size=(len(signals), 4))
    X = np.column_stack((signals, noise))
    order = rng.permutation(len(y))
    return X[order], y[order]


def make_dimensional_data(dimension):
    # All noise dimensions share the same signal, labels and noise prefix.
    X_signal, y = make_classification(
        n_samples=150, n_features=10, n_informative=6, n_redundant=4,
        n_repeated=0, n_classes=2, n_clusters_per_class=2,
        class_sep=1.5, flip_y=0.01, random_state=DATA_SEED, shuffle=False,
    )
    rng = np.random.default_rng(DATA_SEED)
    noise = rng.normal(size=(150, max(DIMENSIONS) - 10))
    return np.column_stack((X_signal, noise[:, :dimension - 10])), y


def count_lazy_columns(node):
    """Count all encoded numeric/categorical columns across a fitted LD tree."""
    return node.n_msu_columns_discretized_ + sum(
        count_lazy_columns(child) for child in node.treeNodes or ()
    )


def compare_nodes(a, b):
    """Fail if the fitted node structure or numerical state differs."""
    assert type(a) is TreeMSU and type(b) is TreeMSULD
    for name in (
        "attribute", "splitPoint", "proportion", "classDistribution",
        "msu_subset", "impurityDecreasees",
    ):
        left, right = getattr(a, name), getattr(b, name)
        if left is None or right is None:
            if left is not right:
                raise AssertionError(f"Different node state: {name}")
        else:
            np.testing.assert_array_equal(left, right, err_msg=name)
    left, right = a.treeNodes or [], b.treeNodes or []
    if len(left) != len(right):
        raise AssertionError("Different numbers of children")
    for child_a, child_b in zip(left, right):
        compare_nodes(child_a, child_b)


def fit_counted(model, X, y, feature_types=None):
    """Fit sequentially and count columns requested by local discretization."""
    count = 0
    original = TreeMSU._discretize_msu_for_node

    def counted(node, rows, target):
        nonlocal count
        count += rows.shape[1]
        return original(node, rows, target)

    # Count eager calls without changing their result or score. LD overrides
    # the method and reports its own counters. No concurrent jobs are used.
    with patch.object(TreeMSU, "_discretize_msu_for_node", counted):
        start = time.perf_counter()
        model.fit(
            X, y,
            feature_types=(
                ["numeric"] * X.shape[1] if feature_types is None else feature_types
            ),
        )
        elapsed = time.perf_counter() - start
    if isinstance(model, RandomForestMSULD):
        count = sum(count_lazy_columns(t.tree) for t in model.estimators_)
    return elapsed, count


def compare_fold(X, y, train, test, params, reverse=False, feature_types=None):
    a = RandomForestMSUBase(**params)
    b = RandomForestMSULD(**params)
    models = [a, b]
    if reverse:
        models.reverse()
    stats = {
        type(model): fit_counted(model, X[train], y[train], feature_types)
        for model in models
    }
    p, q = a.predict_proba(X[test]), b.predict_proba(X[test])
    np.testing.assert_array_equal(a.classes_, b.classes_)
    np.testing.assert_array_equal(p, q)
    pred = a.predict(X[test])
    np.testing.assert_array_equal(pred, b.predict(X[test]))
    for attr in ("bootstrap_indices_", "bootstrap_counts_"):
        for left, right in zip(getattr(a, attr), getattr(b, attr)):
            np.testing.assert_array_equal(left, right)
    for left, right in zip(a.estimators_, b.estimators_):
        compare_nodes(left.tree, right.tree)
    eager_time, eager_columns = stats[RandomForestMSUBase]
    lazy_time, lazy_columns = stats[RandomForestMSULD]
    if lazy_columns > eager_columns:
        raise AssertionError("LD encoded more columns than original RFMSU")
    return {
        "accuracy": float(accuracy_score(y[test], pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
        **forest_complexity(a),
        "rfmsu_fit_seconds": eager_time,
        "rfmsuld_fit_seconds": lazy_time,
        "speedup": eager_time / lazy_time,
        "rfmsu_columns": eager_columns,
        "rfmsuld_columns": lazy_columns,
        "column_reduction_percent": (
            100.0 * (1.0 - lazy_columns / eager_columns)
            if eager_columns else 0.0
        ),
        "max_probability_difference": float(np.max(np.abs(p - q))),
        "trees_identical": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset", choices=[*DATASETS, *CLASSIC, *INTERACTIONS, *SYNTHETIC],
        action="append",
    )
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cv-seed", type=int, default=42)
    args = parser.parse_args()
    if args.trees < 1 or args.folds < 2:
        parser.error("Require at least one tree and two folds.")

    selected = list(dict.fromkeys(args.dataset or DATASETS))
    if args.data_dir is None and any(name in DATASETS for name in selected):
        parser.error("--data-dir is required for external ARFF datasets.")

    params = dict(
        numIterations=args.trees, kValue=0, minNum=1.0, maxDepth=0,
        bagSizePercent=100, bootstrap_mode="weighted",
        rediscretize_msu_per_node=True, breakTiesRandomly=False,
        seed=args.seed, n_jobs=1, debug=False,
        computeAttributeImportance=True,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Output directory must be empty.")

    # Warm the numerical backend before the timed runs, including optional Numba.
    X_warm, y_warm = load_iris(return_X_y=True)
    for cls in (RandomForestMSUBase, RandomForestMSULD):
        cls(numIterations=1, seed=args.seed).fit(X_warm, y_warm)

    inventory = {}
    rows = []
    summaries = []
    metadata = dict(
        parameters=params, cv_seed=args.cv_seed, folds=args.folds,
        environment=environment(), selected_datasets=selected,
        runner_sha256=sha256(Path(__file__)),
        protocol="Paired sequential fits, alternating order; exact tree comparisons",
        datasets=inventory,
    )
    for dataset in selected:
        feature_type = "numeric"
        if dataset in CLASSIC:
            X, y = CLASSIC[dataset](return_X_y=True)
            file_meta = {"source": "scikit-learn"}
        elif dataset in INTERACTIONS:
            n_signals, feature_type = INTERACTIONS[dataset]
            X, y = make_interaction_data(n_signals)
            file_meta = {
                "source": "example 06", "data_seed": DATA_SEED,
                "signal_features": n_signals, "noise_features": 4,
            }
        elif dataset in SYNTHETIC:
            dimension = SYNTHETIC[dataset]
            X, y = make_dimensional_data(dimension)
            file_meta = {
                "source": "example 08", "data_seed": DATA_SEED,
                "signal_features": 10, "noise_features": dimension - 10,
            }
        else:
            filename, _, n, p = DATASETS[dataset]
            path = args.data_dir / filename
            X, y = load_dense_numeric_arff(path)
            if X.shape != (n, p):
                raise ValueError(f"{path}: expected {(n, p)}, found {X.shape}")
            file_meta = {"file": filename, "sha256": sha256(path)}
        n, p = X.shape
        inventory[dataset] = dict(
            **file_meta, samples=n, features=p,
            candidate_features=candidate_features(p), feature_type=feature_type,
        )
        json_write(output / "experiment.json", metadata)
        print(f"{dataset}: {n} x {p}, k={candidate_features(p)}", flush=True)
        cv = StratifiedKFold(args.folds, shuffle=True, random_state=args.cv_seed)
        dataset_rows = []
        for fold, (train, test) in enumerate(cv.split(X, y), 1):
            print(f"  fold {fold}/{args.folds}...", flush=True)
            result = compare_fold(
                X, y, train, test, params, reverse=fold % 2 == 0,
                feature_types=[feature_type] * p,
            )
            row = dict(dataset=dataset, fold=fold, trees=args.trees, **result)
            rows.append(row)
            dataset_rows.append(row)
            csv_write(output / "fold_results.csv", rows, tuple(row))
            print(
                f"    RFMSU {result['rfmsu_fit_seconds']:.4f}s | "
                f"RFMSU-LD {result['rfmsuld_fit_seconds']:.4f}s | "
                f"{result['speedup']:.2f}x | "
                f"columns {result['rfmsu_columns']} -> {result['rfmsuld_columns']}"
                " | exact equivalence", flush=True,
            )
        eager = sum(row["rfmsu_fit_seconds"] for row in dataset_rows)
        lazy = sum(row["rfmsuld_fit_seconds"] for row in dataset_rows)
        columns = sum(row["rfmsu_columns"] for row in dataset_rows)
        lazy_columns = sum(row["rfmsuld_columns"] for row in dataset_rows)
        summaries.append(dict(
            dataset=dataset, samples=n, features=p, folds=args.folds,
            trees=args.trees, rfmsu_seconds=eager, rfmsuld_seconds=lazy,
            speedup=eager / lazy, rfmsu_columns=columns, rfmsuld_columns=lazy_columns,
            column_reduction_percent=(
                100.0 * (1.0 - lazy_columns / columns) if columns else 0.0
            ),
            max_probability_difference=0.0, trees_identical=True,
        ))
        csv_write(output / "summary.csv", summaries, tuple(summaries[0]))
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
