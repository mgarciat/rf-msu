# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired Fast vs. Fast2 benchmark; no timing threshold in regression tests."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import StratifiedKFold

import rfmsu
from benchmark_optimized_variants import (
    compare_models,
    fingerprint,
    load_arff,
    synthetic,
    train,
    write_csv,
)
from benchmark_real_high_dimensional_data import load_dense_numeric_arff

MODELS = {
    "RFMSUOPTCYFast": rfmsu.RandomForestMSUOPTCYFast,
    "RFMSUOPTCYFast2": rfmsu.RandomForestMSUOPTCYFast2,
}
REAL = {
    "leukemia": "Leukemia.arff",
    "ovarian": "Ovarian.arff",
    "breast_cancer_chin": "breast_cancer_chin.arff",
    "crohn_burczynski": "crohn_burczynski.arff",
}
BUNDLED = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
}
SYNTHETIC = {"synthetic100": (100, 500), "synthetic500": (500, 1000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", action="append", choices=[*BUNDLED, *SYNTHETIC, *REAL]
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--trees", type=int, default=3)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--k", type=int, default=13)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--bootstrap", choices=["sample", "weighted"], default="sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=20261222)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not rfmsu.CYTHON_AVAILABLE:
        parser.error("Build the Cython extension (python -m rfmsu.build_opt_kernels)")
    if (
        args.trees < 1
        or args.folds < 2
        or args.k < 1
        or args.repeat < 1
        or args.max_depth < 0
    ):
        parser.error("Invalid experiment settings")
    datasets = args.dataset or list(BUNDLED) + list(SYNTHETIC)
    if len(set(datasets)) != len(datasets):
        parser.error("Dataset choices must not be repeated")
    if any(d in REAL for d in datasets) and args.data_dir is None:
        parser.error("Real datasets require --data-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        args.output_dir / name
        for name in ("fold_results.csv", "summary.csv", "experiment.json")
    ]
    if any(p.exists() for p in outputs):
        parser.error("An output file already exists; choose a fresh directory")
    data = []
    hashes = {}
    for name in datasets:
        if name in BUNDLED:
            X, y = BUNDLED[name](return_X_y=True)
            kinds = ["numeric"] * X.shape[1]
        elif name in SYNTHETIC:
            seed = args.data_seed + int(name == "synthetic500")
            X, y, kinds = synthetic(*SYNTHETIC[name], seed)
        else:
            path = args.data_dir / REAL[name]
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if name == "leukemia":
                X, y, kinds = load_arff(path)
            else:
                X, y = load_dense_numeric_arff(path)
                kinds = ["numeric"] * X.shape[1]
        if any(k not in ("numeric", "real") for k in kinds):
            parser.error(f"{name} has nonnumeric attributes")
        # Use the same input representation for both estimators.
        X = np.asarray(X, dtype=np.float64)
        if not np.all(np.isfinite(X)):
            parser.error(
                f"{name} has nonfinite predictors; this benchmark targets Fast2"
            )
        data.append((name, X, y, kinds))
    metadata = dict(
        rfmsu=rfmsu.__version__,
        python=sys.version,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        platform=platform.platform(),
        cython_available=rfmsu.CYTHON_AVAILABLE,
        parameters={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        datasets=datasets,
        dataset_sha256=hashes,
        thread_environment={
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )
    outputs[2].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # Identical untimed warmup; rotate model order within the experiment.
    Xw, yw = load_iris(return_X_y=True)
    for cls in MODELS.values():
        cls(numIterations=1, kValue=2, seed=1, n_jobs=1).fit(Xw, yw)
    rows = []
    failed = False
    for dataset_index, (name, X, y, kinds) in enumerate(data):
        split = StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=args.seed
        )
        for fold, (itr, ite) in enumerate(split.split(X, y), 1):
            params = dict(
                numIterations=args.trees,
                kValue=min(args.k, X.shape[1]),
                maxDepth=args.max_depth,
                seed=args.seed,
                random_state=args.seed,
                n_jobs=1,
                bootstrap_mode=args.bootstrap,
                rediscretize_msu_per_node=True,
                computeAttributeImportance=True,
                calcOutOfBag=True,
            )
            for rep in range(1, args.repeat + 1):
                order = list(MODELS)
                if (dataset_index + fold + rep) % 2:
                    order.reverse()
                fitted, results = {}, {}
                for model in order:
                    fitted[model], results[model] = train(
                        MODELS[model],
                        params,
                        X[itr],
                        y[itr],
                        X[ite],
                        y[ite],
                        kinds,
                        None,
                    )
                fast, fast2 = MODELS
                a, b = results[fast], results[fast2]
                checks = compare_models(fitted[fast], fitted[fast2], a, b)
                exact = all(v for k, v in checks.items() if k != "max_prob_diff")
                exact = exact and bool(checks["max_prob_diff"] == 0.0)
                accelerated = fitted[fast2].fast2_numeric_path_
                failed |= not exact or not accelerated
                row = dict(
                    dataset=name,
                    samples=X.shape[0],
                    features=X.shape[1],
                    fold=fold,
                    repetition=rep,
                    trees=args.trees,
                    k=params["kValue"],
                    bootstrap=args.bootstrap,
                    max_depth=args.max_depth,
                    seed=args.seed,
                    first_model=order[0],
                    fast_fit_seconds=a["fit_seconds"],
                    fast2_fit_seconds=b["fit_seconds"],
                    speedup_vs_fast=a["fit_seconds"] / b["fit_seconds"],
                    fast_accuracy=a["accuracy"],
                    fast2_accuracy=b["accuracy"],
                    fast_balanced_accuracy=a["balanced_accuracy"],
                    fast2_balanced_accuracy=b["balanced_accuracy"],
                    fast_fingerprint=fingerprint(fitted[fast]),
                    fast2_fingerprint=fingerprint(fitted[fast2]),
                    fast2_numeric_path=accelerated,
                    **checks,
                    all_equal=exact,
                )
                rows.append(row)
                print(
                    f"{name} fold={fold} rep={rep}: "
                    f"Fast {a['fit_seconds']:.4f}s | "
                    f"Fast2 {b['fit_seconds']:.4f}s | "
                    f"{row['speedup_vs_fast']:.2f}x | exact={exact}",
                    flush=True,
                )
                write_csv(outputs[0], rows)
    summaries = []
    for name in datasets:
        subset = [r for r in rows if r["dataset"] == name]
        fast_time = sum(r["fast_fit_seconds"] for r in subset)
        fast2_time = sum(r["fast2_fit_seconds"] for r in subset)
        summaries.append(
            dict(
                dataset=name,
                paired_fits=len(subset),
                exact_pairs=sum(r["all_equal"] for r in subset),
                fast_fit_seconds=fast_time,
                fast2_fit_seconds=fast2_time,
                speedup_vs_fast=fast_time / fast2_time,
                max_prob_diff=max(r["max_prob_diff"] for r in subset),
            )
        )
    write_csv(outputs[1], summaries)
    if failed:
        raise SystemExit("Mismatch or Fast2 numeric route not active; inspect the CSV.")
    print(f"All {len(rows)} pairs exactly matched. Results: {args.output_dir}")


if __name__ == "__main__":
    main()
