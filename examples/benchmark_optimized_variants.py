#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired benchmark of RFMSU-LD and three optimized variants."""

import argparse
import csv
import hashlib
import io
import json
import statistics
import platform
import os
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from importlib.metadata import PackageNotFoundError, version
import rfmsu
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from rfmsu.random_forest_msu_ld import RandomForestMSULD
from rfmsu.random_forest_msu_opt import RandomForestMSUOPT
from rfmsu.random_forest_msu_opt_cy import (
    CYTHON_AVAILABLE,
    RandomForestMSUOPTCY,
    RandomForestMSUOPTCYFast,
)


def load_arff(path, class_column=None):
    """Load dense Weka ARFF; do not modify the source file."""
    from scipy.io import arff

    raw = Path(path).read_text(encoding="utf-8-sig")
    # SciPy may retain trailing spaces in simple nominal declarations.
    lines = []
    in_header = True
    for line in raw.splitlines(keepends=True):
        lower = line.lstrip().lower()
        if in_header and lower.startswith("@attribute") and "{" in line and "}" in line:
            before, _, rest = line.partition("{")
            body, sep, after = rest.rpartition("}")
            if sep and '"' not in body and "'" not in body:
                line = (
                    before
                    + "{"
                    + ",".join(v.strip() for v in body.split(","))
                    + "}"
                    + after
                )
        if lower.startswith("@data"):
            in_header = False
        lines.append(line)
    data, meta = arff.loadarff(io.StringIO("".join(lines)))
    names = meta.names()
    target = class_column or names[-1]
    if target not in names:
        raise ValueError(f"{target!r}: class not found in {path}")
    predictors = [name for name in names if name != target]
    X = np.empty((len(data), len(predictors)), dtype=object)
    kinds = []
    for j, name in enumerate(predictors):
        if meta[name][0] == "numeric":
            X[:, j] = data[name].astype(float)
            kinds.append("numeric")
        elif meta[name][0] == "nominal":
            X[:, j] = [None if v in (b"?", "?") else v for v in data[name]]
            kinds.append("categorical")
        else:
            raise ValueError(f"Unsupported ARFF attribute type: {meta[name]}")
    y = np.asarray(data[target])
    if y.dtype.kind in "SU":
        y = y.astype(str)
        if np.any(y == "?"):
            raise ValueError("Missing target labels are not supported")
    elif y.dtype.kind in "fc" and np.any(~np.isfinite(y)):
        raise ValueError("Nonfinite target labels are not supported")
    return X, y, kinds


def arr(value):
    return None if value is None else np.asarray(value).tolist()


def node_signature(node):
    """Ordered tree structure, exact thresholds, MSU path and class counts."""
    return [
        int(node.attribute),
        float(node.splitPoint),
        arr(node.msu_subset),
        arr(node.classDistribution),
        arr(node.proportion),
        None if node.treeNodes is None else [node_signature(c) for c in node.treeNodes],
    ]


def fingerprint(model):
    obj = [node_signature(e.tree) for e in model.estimators_]
    return hashlib.sha256(
        json.dumps(obj, allow_nan=True, separators=(",", ":")).encode()
    ).hexdigest()


def walk(node):
    yield node
    if node.treeNodes is not None:
        for child in node.treeNodes:
            yield from walk(child)


def metrics(model):
    nodes = [node for estimator in model.estimators_ for node in walk(estimator.tree)]

    def depth(node):
        return 0 if not node.treeNodes else 1 + max(depth(c) for c in node.treeNodes)

    return {
        "nodes": len(nodes),
        "leaves": sum(n.treeNodes is None or len(n.treeNodes) == 0 for n in nodes),
        "used_attributes": len({int(n.attribute) for n in nodes if n.attribute >= 0}),
        "mean_depth": statistics.mean(depth(e.tree) for e in model.estimators_),
        "columns_discretized": sum(n.n_msu_columns_discretized_ for n in nodes),
        "numeric_discretizations": sum(n.n_msu_numeric_discretizations_ for n in nodes),
    }


def equal_numeric(a, b):
    if a is None or b is None:
        return a is None and b is None
    return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))


def compare_models(left, right, record_left, record_right):
    p, q = record_left["proba"], record_right["proba"]
    return {
        "structure_equal": fingerprint(left) == fingerprint(right),
        "pred_equal": bool(np.array_equal(record_left["pred"], record_right["pred"])),
        "prob_equal": equal_numeric(p, q),
        "max_prob_diff": float(np.max(np.abs(p - q))),
        "classes_equal": bool(np.array_equal(left.classes_, right.classes_)),
        "bootstrap_equal": (
            len(left.bootstrap_indices_) == len(right.bootstrap_indices_)
            and len(left.bootstrap_counts_) == len(right.bootstrap_counts_)
            and all(
                np.array_equal(a, b)
                for a, b in zip(left.bootstrap_indices_, right.bootstrap_indices_)
            )
            and all(
                np.array_equal(a, b)
                for a, b in zip(left.bootstrap_counts_, right.bootstrap_counts_)
            )
        ),
        "importance_equal": (
            len(left.estimators_) == len(right.estimators_)
            and all(
                equal_numeric(a.impurityDecreasees, b.impurityDecreasees)
                for a, b in zip(left.estimators_, right.estimators_)
            )
        ),
        "oob_equal": equal_numeric(left.oob_score_, right.oob_score_)
        and equal_numeric(left.oob_decision_function_, right.oob_decision_function_),
        "metrics_equal": record_left["metrics"] == record_right["metrics"],
    }


def train(cls, params, Xtr, ytr, Xte, yte, kinds, weights):
    model = cls(**params)
    t = time.perf_counter()
    model.fit(Xtr, ytr, feature_types=kinds, sample_weight=weights)
    fit_seconds = time.perf_counter() - t
    t = time.perf_counter()
    pred = model.predict(Xte)
    predict_seconds = time.perf_counter() - t
    proba = model.predict_proba(Xte)
    return model, {
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "accuracy": float(accuracy_score(yte, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
        "pred": pred,
        "proba": proba,
        "metrics": metrics(model),
    }


MODELS = {
    "RFMSULD": RandomForestMSULD,
    "RFMSUOPT": RandomForestMSUOPT,
    "RFMSUOPTCY": RandomForestMSUOPTCY,
    "RFMSUOPTCYFast": RandomForestMSUOPTCYFast,
}


def synthetic(n, d, seed):
    """Balanced binary Gaussian benchmark, 10% informative features.

    Independent N(0,1) noise; the informative columns have class means
    -0.65 and +0.65. Randomize instance and feature order reproducibly.
    """
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(2), n // 2)
    rng.shuffle(y)
    X = rng.normal(size=(n, d))
    informative = rng.choice(d, size=d // 10, replace=False)
    X[:, informative] += (2 * y[:, None] - 1) * 0.65
    return X, y, ["numeric"] * d


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def optional_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arff", type=Path, help="Local Leukemia ARFF file")
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory with the four real ARFF datasets",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[
            "iris",
            "wine",
            "breast_cancer",
            "leukemia",
            "ovarian",
            "breast_cancer_chin",
            "crohn_burczynski",
            "synthetic100",
            "synthetic500",
        ],
        help="Repeat to select datasets; defaults to both synthetic sets "
        "and Leukemia if supplied",
    )
    parser.add_argument("--bootstrap", choices=["sample", "weighted"], default="sample")
    parser.add_argument("--global-discretization", action="store_true")
    parser.add_argument("--trees", type=int, default=10)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--k", type=int, default=13)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=20261222)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--output", type=Path, default=Path("optimized-benchmark/fold_results.csv")
    )
    args = parser.parse_args()
    if not CYTHON_AVAILABLE:
        parser.error(
            "Cython extension must be loaded; refusing a Python fallback benchmark."
        )
    if (
        args.trees < 1
        or args.folds < 2
        or args.k < 1
        or args.max_depth < 0
        or args.repeat < 1
    ):
        parser.error("Invalid experiment settings")

    datasets = args.dataset or (
        (["leukemia"] if args.arff or args.data_dir else [])
        + ["synthetic100", "synthetic500"]
    )
    if len(set(datasets)) != len(datasets):
        parser.error("Dataset choices must not be repeated")
    if "leukemia" in datasets and not (args.arff or args.data_dir):
        parser.error("--dataset leukemia requires --arff or --data-dir")
    real_names = {
        "leukemia": "Leukemia.arff",
        "ovarian": "Ovarian.arff",
        "breast_cancer_chin": "breast_cancer_chin.arff",
        "crohn_burczynski": "crohn_burczynski.arff",
    }
    if any(n in real_names and n != "leukemia" for n in datasets) and not args.data_dir:
        parser.error("Other real datasets require --data-dir")
    paths = (
        args.output,
        args.output.with_suffix(".json"),
        args.output.with_name(args.output.stem + "_summary.csv"),
    )
    if any(path.exists() for path in paths):
        parser.error(f"An output already exists for {args.output}; choose a new path")
    data_seed = {"synthetic100": args.data_seed, "synthetic500": args.data_seed + 1}
    loaders = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer,
    }
    data = []
    hashes = {}
    for name in datasets:
        if name in real_names:
            path = (
                args.arff
                if name == "leukemia" and args.arff
                else args.data_dir / real_names[name]
            )
            if name == "leukemia":
                # Preserve the loader used by the earlier four-way experiment.
                sample = load_arff(path)
            else:
                from benchmark_real_high_dimensional_data import load_dense_numeric_arff

                X, y = load_dense_numeric_arff(path)
                sample = X, y, ["numeric"] * X.shape[1]
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        elif name == "synthetic100":
            sample = synthetic(100, 500, data_seed[name])
        elif name == "synthetic500":
            sample = synthetic(500, 1000, data_seed[name])
        else:
            X, y = loaders[name](return_X_y=True)
            sample = X, y, ["numeric"] * X.shape[1]
        data.append((name, sample))

    # Save the experimental provenance, including the input hash if applicable.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "rfmsu": rfmsu.__version__,
        "source": str(Path(rfmsu.__file__).resolve()),
        "python": sys.version,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cython": optional_version("Cython"),
        "thread_environment": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "cython_available": CYTHON_AVAILABLE,
        "parameters": vars(args),
        "datasets": datasets,
        "dataset_sha256": hashes,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )

    # Small unmeasured warmup, equal treatment of all models.
    Xw, yw, kw = synthetic(20, 10, args.data_seed)
    params = dict(
        numIterations=1,
        kValue=3,
        maxDepth=2,
        seed=args.seed,
        random_state=args.seed,
        n_jobs=1,
        bootstrap_mode="sample",
        rediscretize_msu_per_node=True,
        computeAttributeImportance=True,
        calcOutOfBag=True,
    )
    for cls in MODELS.values():
        m = cls(**params).fit(Xw, yw, feature_types=kw)
        m.predict_proba(Xw)
    print("Cython loaded; warmup complete", flush=True)

    rows = []
    for data_index, (name, (X, y, kinds)) in enumerate(data):
        fold_split = StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=args.seed
        )
        for fold, (itr, ite) in enumerate(fold_split.split(X, y), 1):
            Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
            params = dict(
                numIterations=args.trees,
                kValue=min(args.k, X.shape[1]),
                maxDepth=args.max_depth,
                seed=args.seed,
                random_state=args.seed,
                n_jobs=1,
                bootstrap_mode=args.bootstrap,
                rediscretize_msu_per_node=not args.global_discretization,
                computeAttributeImportance=True,
                calcOutOfBag=True,
            )
            for rep in range(1, args.repeat + 1):
                labels = list(MODELS)
                shift = (data_index + fold - 1 + rep - 1) % len(labels)
                order = labels[shift:] + labels[:shift]
                fitted, records = {}, {}
                for position, label in enumerate(order, 1):
                    fitted[label], records[label] = train(
                        MODELS[label], params, Xtr, ytr, Xte, yte, kinds, None
                    )
                    print(
                        f"{name} fold={fold} rep={rep} {label}: "
                        f"{records[label]['fit_seconds']:.4f}s "
                        f"acc={records[label]['accuracy']:.4f}",
                        flush=True,
                    )

                for label in labels:
                    rec, model = records[label], fitted[label]
                    checks = compare_models(
                        fitted["RFMSULD"], model, records["RFMSULD"], rec
                    )
                    row = dict(
                        dataset=name,
                        samples=len(y),
                        features=X.shape[1],
                        classes=len(np.unique(y)),
                        train_samples=len(itr),
                        test_samples=len(ite),
                        seed=args.seed,
                        data_seed=data_seed.get(name),
                        fold=fold,
                        repetition=rep,
                        model=label,
                        order=order.index(label) + 1,
                        trees=args.trees,
                        k=min(args.k, X.shape[1]),
                        max_depth=args.max_depth,
                        n_jobs=1,
                        bootstrap=args.bootstrap,
                        discretization="global"
                        if args.global_discretization
                        else "local",
                        oob=True,
                        fit_seconds=rec["fit_seconds"],
                        predict_seconds=rec["predict_seconds"],
                        accuracy=rec["accuracy"],
                        balanced_accuracy=rec["balanced_accuracy"],
                        oob_score=model.oob_score_,
                        forest_fingerprint=fingerprint(model),
                        speedup_vs_ld=records["RFMSULD"]["fit_seconds"]
                        / rec["fit_seconds"],
                        speedup_vs_opt=records["RFMSUOPT"]["fit_seconds"]
                        / rec["fit_seconds"],
                    )
                    row.update(rec["metrics"])
                    row.update(checks)
                    row["all_equal_vs_ld"] = all(
                        v for k, v in checks.items() if k != "max_prob_diff"
                    )
                    rows.append(row)
                write_csv(args.output, rows)
                print(
                    f"Completed {name} fold {fold} rep {rep}: "
                    f"all_equal={all(r['all_equal_vs_ld'] for r in rows[-4:])}",
                    flush=True,
                )

    comparisons = [r for r in rows if r["model"] != "RFMSULD"]
    passes = sum(r["all_equal_vs_ld"] for r in comparisons)
    print(
        f"Exact comparison vs LD: {passes}/{len(comparisons)}; results: {args.output}",
        flush=True,
    )
    # Report aggregate fold times, not an arithmetic average of speedups.
    summary = []
    for name in datasets:
        reference = [
            r for r in rows if r["dataset"] == name and r["model"] == "RFMSULD"
        ]
        base_time = sum(r["fit_seconds"] for r in reference)
        for label in MODELS:
            selected = [r for r in rows if r["dataset"] == name and r["model"] == label]
            total = sum(r["fit_seconds"] for r in selected)
            summary.append(
                dict(
                    dataset=name,
                    model=label,
                    folds=len(selected),
                    total_fit_seconds=total,
                    speedup_vs_ld=base_time / total,
                    mean_accuracy=statistics.mean(r["accuracy"] for r in selected),
                    mean_balanced_accuracy=statistics.mean(
                        r["balanced_accuracy"] for r in selected
                    ),
                    max_prob_diff=max(r["max_prob_diff"] for r in selected),
                    exact_pairs=sum(r["all_equal_vs_ld"] for r in selected),
                )
            )
    write_csv(args.output.with_name(args.output.stem + "_summary.csv"), summary)
    return 0 if passes == len(comparisons) else 1


if __name__ == "__main__":
    raise SystemExit(main())
