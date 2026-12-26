# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare three forests on four external high-dimensional ARFF datasets.

The default experiment uses 100 trees, 3 identical stratified folds, and
Weka-inspired RFMSU settings (weighted bootstrap and node rediscretization).
The datasets are not bundled. Run this benchmark manually, outside the
Sphinx-Gallery numbered filename pattern. Example:

    python examples/benchmark_real_high_dimensional_data.py \
        --data-dir /path/to/arff --output-dir /path/to/results

Use --check-data to validate the input files without fitting models;
use --resume with identical arguments to continue an interrupted run.
A run with fewer trees is a pilot, not the default scientific comparison.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rfmsu
import sklearn
from rfmsu.disc_utils import NUMBA_AVAILABLE
from rfmsu.sklearn import RandomForest, RandomForestMSUBase
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold


DATASETS = {
    "leukemia": ("Leukemia.arff", "Leukemia", 72, 7129),
    "ovarian": ("Ovarian.arff", "Ovarian", 253, 15154),
    "breast_cancer_chin": (
        "breast_cancer_chin.arff", "Breast cancer (Chin)", 118, 22215,
    ),
    "crohn_burczynski": (
        "crohn_burczynski.arff", "Crohn (Burczynski)", 127, 22283,
    ),
}
MODELS = ("RF (scikit-learn)", "RF (Weka-inspired)", "RFMSU")
METRICS = (
    "accuracy", "balanced_accuracy", "nodes", "leaves", "attributes",
    "depth", "forest_attributes", "fit_seconds", "predict_seconds",
)
FIELDS = (
    "dataset", "samples", "features", "classes", "candidate_features",
    "trees", "fold", "train_samples", "test_samples", "model", *METRICS,
)
ATTR = re.compile(
    r"^@attribute\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))\s+(.+)$", re.I,
)


def clean_label(value):
    """Normalize nominal labels with matching single or double quotes."""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1].strip()
    return value


def load_dense_numeric_arff(path):
    """Read dense numeric predictors and a final nominal class column.

    This restricted loader handles the supplied ARFF dialects, including
    differing quotation and whitespace in nominal class declarations and rows.
    Sparse records, missing values and nonnumeric predictors are rejected.
    It is not intended as a general ARFF parser.
    """
    attributes, rows, labels = [], [], []
    allowed = None
    n_features = 0
    with path.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if allowed is None:
                if line.lower().startswith("@relation "):
                    continue
                if line.lower().startswith("@attribute "):
                    match = ATTR.fullmatch(line)
                    if match is None:
                        raise ValueError(f"{path}:{number}: invalid attribute")
                    attributes.append(match.group(4).strip())
                elif line.lower() == "@data":
                    n_features = len(attributes) - 1
                    if n_features < 1:
                        raise ValueError(f"{path}: missing predictors")
                    if any(
                        a.lower() not in {"numeric", "real", "integer"}
                        for a in attributes[:-1]
                    ):
                        raise ValueError(f"{path}: predictors must be numeric")
                    target = attributes[-1]
                    if not (target.startswith("{") and target.endswith("}")):
                        raise ValueError(f"{path}: expected a final nominal class")
                    allowed = {
                        clean_label(item) for item in target[1:-1].split(",")
                    }
                    if "" in allowed or "?" in allowed or len(allowed) < 2:
                        raise ValueError(f"{path}: invalid class declaration")
                else:
                    raise ValueError(f"{path}:{number}: unknown ARFF directive")
                continue

            if line.startswith("{"):
                raise ValueError(f"{path}:{number}: sparse ARFF is unsupported")
            values, sep, label = line.rpartition(",")
            label = clean_label(label)
            if not sep or label not in allowed:
                raise ValueError(f"{path}:{number}: invalid class {label!r}")
            try:
                row = np.asarray(values.split(","), dtype=np.float64)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid numeric value") from exc
            if row.size != n_features or not np.isfinite(row).all():
                raise ValueError(f"{path}:{number}: invalid feature count or value")
            rows.append(row)
            labels.append(label)

    if not rows or set(labels) != allowed:
        raise ValueError(f"{path}: empty data or missing declared class")
    return np.vstack(rows), np.asarray(labels)


def sha256(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_features(p):
    """Match the native automatic kValue=0 convention."""
    return int(math.log2(p)) + 1


def make_model(name, p, trees, seed, jobs):
    common = dict(
        numIterations=trees,
        kValue=0,
        minNum=1.0,
        maxDepth=0,
        bagSizePercent=100,
        breakTiesRandomly=False,
        seed=seed,
        n_jobs=jobs,
        debug=False,
        majority_vote=False,
    )
    if name == MODELS[0]:
        return RandomForestClassifier(
            n_estimators=trees,
            criterion="entropy",
            max_features=candidate_features(p),
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            bootstrap=True,
            max_samples=None,
            random_state=seed,
            n_jobs=jobs,
        )
    if name == MODELS[1]:
        return RandomForest(**common)
    if name == MODELS[2]:
        return RandomForestMSUBase(
            **common,
            bootstrap_mode="weighted",
            rediscretize_msu_per_node=True,
        )
    raise ValueError(f"Unknown model: {name}")


def native_depth(node):
    """Count edges from the root to the deepest leaf."""
    children = getattr(node, "treeNodes", None)
    if node.attribute == -1 or children is None:
        return 0
    return max(
        (1 + native_depth(child) for child in children if child is not None),
        default=0,
    )


def forest_complexity(model):
    """Average tree structure; additionally count the forest feature union."""
    tree_values, union = [], set()
    for estimator in model.estimators_:
        if isinstance(model, RandomForestClassifier):
            tree = estimator.tree_
            used = set(tree.feature[tree.feature >= 0].tolist())
            nodes, leaves, depth = tree.node_count, tree.n_leaves, tree.max_depth
        else:
            used = estimator.used_attributes()
            nodes, leaves = estimator.num_nodes(), estimator.num_leaves()
            depth = native_depth(estimator.tree)
        union.update(used)
        tree_values.append((nodes, leaves, len(used), depth))
    keys = ("nodes", "leaves", "attributes", "depth")
    result = dict(zip(keys, np.mean(tree_values, axis=0).tolist()))
    result["forest_attributes"] = len(union)
    return result


def json_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def csv_write(path, rows, fields):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def environment():
    versions = {}
    for name in ("numpy", "scipy", "pandas", "joblib", "numba", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    source = Path(rfmsu.__file__).resolve().parent
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "rfmsu": rfmsu.__version__,
        "scikit_learn": sklearn.__version__,
        "numba_available": bool(NUMBA_AVAILABLE),
        "dependencies": versions,
        "rfmsu_source_sha256": {
            p.name: sha256(p) for p in sorted(source.glob("*.py"))
        },
        "runner_sha256": sha256(Path(__file__)),
        "thread_environment": {
            name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            )
        },
    }


def summarize(rows, selected, folds, trees):
    summary = []
    for dataset in selected:
        for model in MODELS:
            group = [r for r in rows if r["dataset"] == dataset
                     and r["model"] == model]
            if len(group) != folds:
                raise RuntimeError(f"Incomplete result: {dataset}, {model}")
            result = {
                "dataset": dataset, "model": model, "folds": folds,
                "trees": trees,
            }
            for metric in METRICS:
                values = np.asarray([float(r[metric]) for r in group])
                result[f"{metric}_mean"] = float(values.mean())
                result[f"{metric}_std"] = float(values.std(ddof=1))
            summary.append(result)
    return summary


def plot_results(summary, selected, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {(r["dataset"], r["model"]): r for r in summary}
    positions = np.arange(len(selected))
    colors = ("#4c78a8", "#f58518", "#54a24b")
    labels = [DATASETS[d][1] for d in selected]

    def panels(metrics, titles, filename, ncols, limits=None, log=False):
        nrows = math.ceil(len(metrics) / ncols)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(7.1 * ncols, 4.1 * nrows + 0.6),
            squeeze=False, layout="constrained",
        )
        for ax, metric, title in zip(axes.flat, metrics, titles):
            for i, (model, color) in enumerate(zip(MODELS, colors)):
                mean = np.array([by_key[d, model][metric + "_mean"]
                                 for d in selected])
                std = np.array([by_key[d, model][metric + "_std"]
                                for d in selected])
                # Time bars use a logarithmic axis. Limit lower error bars
                # to positive values while retaining the upper deviations.
                err = np.vstack((np.minimum(std, mean * 0.99), std)) if log else std
                ax.bar(positions + (i - 1) * 0.25, mean, width=0.25,
                       yerr=err, capsize=3, color=color, label=model)
            ax.set_title(title)
            ax.set_xticks(positions, labels, rotation=15, ha="right")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            if limits is not None:
                ax.set_ylim(*limits)
            if log:
                ax.set_yscale("log")
        handles, legend = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legend, loc="outside upper center", ncol=3)
        for ax in list(axes.flat)[len(metrics):]:
            ax.remove()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)

    panels(
        ("accuracy", "balanced_accuracy"), ("Accuracy", "Balanced accuracy"),
        "predictive_performance.png", 2, limits=(0, 1.05),
    )
    panels(
        ("nodes", "leaves", "attributes", "depth"),
        ("Nodes per tree", "Leaves per tree", "Distinct features per tree",
         "Maximum depth per tree (mean)"),
        "model_complexity.png", 2,
    )
    panels(
        ("forest_attributes",), ("Distinct features in the entire forest",),
        "forest_feature_usage.png", 1,
    )
    panels(
        ("fit_seconds", "predict_seconds"), ("Fit time (s)", "Predict time (s)"),
        "execution_time.png", 2, log=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results"))
    parser.add_argument("--dataset", choices=DATASETS, action="append",
                        help="Select a dataset; repeat to select several.")
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.trees < 1 or args.folds < 2 or args.jobs < 1:
        parser.error("Require trees >= 1, folds >= 2, jobs >= 1")
    if min(args.seed, args.cv_seed) < 0 or max(args.seed, args.cv_seed) >= 2**32:
        parser.error("Seeds must be in [0, 2**32 - 1]")

    selected = list(dict.fromkeys(args.dataset or DATASETS))
    data = {}
    inventory = {}
    for dataset in selected:
        filename, title, n, p = DATASETS[dataset]
        path = args.data_dir / filename
        X, y = load_dense_numeric_arff(path)
        if X.shape != (n, p):
            raise ValueError(f"{path}: expected {(n, p)}, found {X.shape}")
        classes = Counter(y.tolist())
        if min(classes.values()) < args.folds:
            raise ValueError(f"{title}: too few samples for {args.folds} folds")
        print(f"\n{title}: {n} samples, {p} features, k={candidate_features(p)}")
        print(f"Classes: {dict(sorted(classes.items()))}", flush=True)
        inventory[dataset] = {
            "file": filename, "sha256": sha256(path), "samples": n,
            "features": p, "classes": dict(sorted(classes.items())),
            "candidate_features": candidate_features(p),
        }
        data[dataset] = (X, y)
    if args.check_data:
        print("\nAll selected datasets validated. No models trained.")
        return

    metadata = {
        "protocol": "Matched stratified CV; no external feature selection",
        "trees": args.trees, "folds": args.folds, "seed": args.seed,
        "cv_seed": args.cv_seed, "jobs": args.jobs,
        "model_parameters": {
            d: {name: make_model(name, data[d][0].shape[1], args.trees,
                                 args.seed, args.jobs).get_params()
                for name in MODELS} for d in selected
        },
        "datasets": inventory, "selected_datasets": selected,
        "environment": environment(),
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    meta_path, fold_path = output / "experiment.json", output / "fold_results.csv"
    rows = []
    if args.resume:
        if not meta_path.is_file() or json.loads(meta_path.read_text()) != metadata:
            raise ValueError("Cannot resume: experiment metadata differs or is absent")
        if fold_path.exists():
            with fold_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
    else:
        if any(output.iterdir()):
            raise ValueError("Output directory is not empty; use a new directory")
        json_write(meta_path, metadata)
    seen = {(r["dataset"], int(r["fold"]), r["model"]) for r in rows}
    if len(seen) != len(rows):
        raise ValueError("Duplicate rows in existing results")
    folds_path = output / "cv_splits.json"
    splits = {
        d: [(tr.tolist(), te.tolist()) for tr, te in StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=args.cv_seed,
        ).split(*data[d])] for d in selected
    }
    json_write(folds_path, splits)

    if args.trees != 100:
        print("\nNon-default number of trees: pilot/alternative experiment.")
    for dataset in selected:
        X, y = data[dataset]
        n, p = X.shape
        for fold, (train, test) in enumerate(splits[dataset], 1):
            X_train, X_test = X[train], X[test]
            y_train, y_test = y[train], y[test]
            for name in MODELS:
                key = (dataset, fold, name)
                if key in seen:
                    continue
                print(f"\n[{dataset} | fold {fold}/{args.folds}] {name}", flush=True)
                model = make_model(name, p, args.trees, args.seed, args.jobs)
                begin = time.perf_counter()
                if name == MODELS[0]:
                    model.fit(X_train, y_train)
                else:
                    model.fit(X_train, y_train, feature_types=["numeric"] * p)
                fit_seconds = time.perf_counter() - begin
                begin = time.perf_counter()
                prediction = model.predict(X_test)
                predict_seconds = time.perf_counter() - begin
                row = {
                    "dataset": dataset, "samples": n, "features": p,
                    "classes": len(np.unique(y)),
                    "candidate_features": candidate_features(p),
                    "trees": args.trees, "fold": fold,
                    "train_samples": len(train), "test_samples": len(test),
                    "model": name, "accuracy": accuracy_score(y_test, prediction),
                    "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
                    **forest_complexity(model),
                    "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                }
                rows.append(row)
                csv_write(fold_path, rows, FIELDS)
                seen.add(key)
                print(f"Accuracy: {row['accuracy']:.3f} | Balanced accuracy: "
                      f"{row['balanced_accuracy']:.3f} | Nodes: {row['nodes']:.2f} | "
                      f"Attributes: {row['attributes']:.2f} | Fit: "
                      f"{fit_seconds:.2f} s", flush=True)
                del model

    summary = summarize(rows, selected, args.folds, args.trees)
    csv_write(output / "summary.csv", summary, tuple(summary[0]))
    plot_results(summary, selected, output)
    for result in summary:
        print(f"\n{result['dataset']} - {result['model']}")
        for metric in METRICS:
            print(f"  {metric:20s} {result[metric + '_mean']:.3f} +/- "
                  f"{result[metric + '_std']:.3f}")
    print(f"\nResults and figures: {output.resolve()}")


if __name__ == "__main__":
    main()
