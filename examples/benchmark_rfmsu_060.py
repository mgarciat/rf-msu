#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired RFMSU 0.6.0 release benchmark; run from examples/."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import rfmsu
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from benchmark_real_high_dimensional_data import (
    DATASETS,
    load_dense_numeric_arff,
    forest_complexity,
    sha256,
    csv_write,
    json_write,
    environment,
)
from benchmark_optimized_variants import synthetic, fingerprint, equal_numeric

CYTHON_AVAILABLE = bool(rfmsu.CYTHON_AVAILABLE)
DEFAULT_REFERENCE = "RFMSU-Fast2" if CYTHON_AVAILABLE else "RFMSU-OPT"
MODELS = {
    "RFMSU-Base": rfmsu.RandomForestMSUBase,
    "RFMSU-LD": rfmsu.RandomForestMSULD,
    "RFMSU-OPT": rfmsu.RandomForestMSUOPT,
}
if CYTHON_AVAILABLE:
    MODELS.update(
        {
            "RFMSU-OPTCY": rfmsu.RandomForestMSUOPTCY,
            "RFMSU-Fast": rfmsu.RandomForestMSUOPTCYFast,
            "RFMSU-Fast2": rfmsu.RandomForestMSUOPTCYFast2,
        }
    )
MODELS["RFMSU"] = rfmsu.RandomForestMSU

SYN = {"synthetic100": (100, 500), "synthetic500": (500, 1000)}
BASE = "RFMSU-Base"


def digest_arrays(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(
            json.dumps(
                [a.shape, a.dtype.str, a.tolist()],
                separators=(",", ":"),
                allow_nan=True,
            ).encode()
        )
    return h.hexdigest()


def run_model(cls, params, Xtr, ytr, Xte, yte):
    m = cls(**params)
    t = time.perf_counter()
    m.fit(Xtr, ytr, feature_types=["numeric"] * Xtr.shape[1])
    fit = time.perf_counter() - t
    t = time.perf_counter()
    pred = m.predict(Xte)
    predict = time.perf_counter() - t
    prob = np.asarray(m.predict_proba(Xte))
    return dict(
        fit_seconds=fit,
        predict_seconds=predict,
        accuracy=float(accuracy_score(yte, pred)),
        balanced_accuracy=float(balanced_accuracy_score(yte, pred)),
        **forest_complexity(m),
        structure=fingerprint(m),
        bootstrap=digest_arrays([*m.bootstrap_indices_, *m.bootstrap_counts_]),
        importance=digest_arrays([e.impurityDecreasees for e in m.estimators_]),
        oob=digest_arrays([m.oob_score_, m.oob_decision_function_]),
        classes=np.asarray(m.classes_).tolist(),
        pred=np.asarray(pred).tolist(),
        prob=prob.tolist(),
        numeric_path=bool(getattr(m, "fast2_numeric_path_", False)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset", action="append", choices=[*DATASETS, *SYN, "iris"])
    p.add_argument("--trees", type=int, default=10)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--seed", type=int, action="append")
    p.add_argument("--bootstrap", action="append", choices=["sample", "weighted"])
    p.add_argument("--k", type=int, default=13)
    p.add_argument("--max-depth", type=int, default=4)
    p.add_argument("--data-seed", type=int, default=20261222)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-data", action="store_true")
    a = p.parse_args()
    if MODELS["RFMSU"] is not MODELS[DEFAULT_REFERENCE]:
        p.error(f"Expected RFMSU default to be {DEFAULT_REFERENCE}")
    print(
        f"Cython available: {CYTHON_AVAILABLE}; default: {DEFAULT_REFERENCE}",
        flush=True,
    )
    if min(a.trees, a.k) < 1 or a.folds < 2 or a.max_depth < 0:
        p.error("Invalid settings")
    names = a.dataset or [*DATASETS, *SYN]
    seeds = a.seed or [42]
    modes = a.bootstrap or ["sample"]
    if any(len(x) != len(set(x)) for x in (names, seeds, modes)):
        p.error("Duplicate selections")
    data, inventory, splits = {}, {}, {}
    for name in names:
        if name in DATASETS:
            filename, _, n, d = DATASETS[name]
            path = a.data_dir / filename
            X, y = load_dense_numeric_arff(path)
            if X.shape != (n, d):
                raise ValueError(f"{name}: unexpected shape {X.shape}")
            source = sha256(path)
        elif name in SYN:
            X, y, _ = synthetic(*SYN[name], a.data_seed + int(name == "synthetic500"))
            source = None
        else:
            X, y = load_iris(return_X_y=True)
            source = None
        X = np.ascontiguousarray(X, dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError(f"{name}: nonfinite data")
        data[name] = X, y
        inventory[name] = dict(
            shape=list(X.shape),
            file_sha256=source,
            array_sha256=hashlib.sha256(
                X.tobytes() + json.dumps(y.tolist()).encode()
            ).hexdigest(),
        )
        splits[name] = {
            str(s): [
                (tr.tolist(), te.tolist())
                for tr, te in StratifiedKFold(
                    n_splits=a.folds, shuffle=True, random_state=s
                ).split(X, y)
            ]
            for s in seeds
        }
        print(name, X.shape, flush=True)
    if a.check_data:
        return 0
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    env["runner_sha256"] = sha256(Path(__file__))
    env["helpers"] = {
        n: sha256(Path(__file__).with_name(n))
        for n in (
            "benchmark_real_high_dimensional_data.py",
            "benchmark_optimized_variants.py",
        )
    }
    env["extensions"] = {
        f.name: sha256(f)
        for f in Path(rfmsu.__file__).parent.glob("_opt_kernels*")
        if f.is_file()
    }
    meta = dict(
        environment=env,
        datasets=inventory,
        seeds=seeds,
        bootstrap=modes,
        cython_available=CYTHON_AVAILABLE,
        default_reference=DEFAULT_REFERENCE,
        trees=a.trees,
        folds=a.folds,
        k=a.k,
        max_depth=a.max_depth,
        data_seed=a.data_seed,
        model_classes={n: c.__name__ for n, c in MODELS.items()},
        n_jobs=1,
        local_discretization=True,
        importance=True,
        oob=True,
    )
    mp = out / "experiment.json"
    if a.resume:
        if json.loads(mp.read_text()) != meta or json.loads(
            (out / "cv_splits.json").read_text()
        ) != json.loads(json.dumps(splits)):
            raise ValueError("Resume metadata or splits differ")
    else:
        if any(out.iterdir()):
            raise ValueError("Output directory not empty")
        json_write(mp, meta)
        json_write(out / "cv_splits.json", splits)
    cache = out / "checkpoints"
    cache.mkdir(exist_ok=True)
    Xw, yw = load_iris(return_X_y=True)
    for cls in MODELS.values():
        cls(numIterations=1, kValue=2, maxDepth=2, n_jobs=1).fit(Xw, yw)
    rows, comparisons = [], []
    for di, name in enumerate(names):
        X, y = data[name]
        for si, seed in enumerate(seeds):
            for bi, mode in enumerate(modes):
                for fold, (tr, te) in enumerate(splits[name][str(seed)], 1):
                    params = dict(
                        numIterations=a.trees,
                        kValue=min(a.k, X.shape[1]),
                        maxDepth=a.max_depth,
                        seed=seed,
                        random_state=seed,
                        n_jobs=1,
                        bootstrap_mode=mode,
                        rediscretize_msu_per_node=True,
                        computeAttributeImportance=True,
                        calcOutOfBag=True,
                    )
                    labels = list(MODELS)
                    shift = (di + si + bi + fold - 1) % len(labels)
                    order = labels[shift:] + labels[:shift]
                    records = {}
                    for pos, label in enumerate(order, 1):
                        key = f"{name}_{seed}_{mode}_{fold}_{label}.json"
                        path = cache / key
                        if path.exists():
                            rec = json.loads(path.read_text())
                        else:
                            rec = run_model(
                                MODELS[label], params, X[tr], y[tr], X[te], y[te]
                            )
                            json_write(path, rec)
                        records[label] = rec
                        print(
                            f"{name} seed={seed} {mode} fold={fold} "
                            f"{label}: {rec['fit_seconds']:.3f}s",
                            flush=True,
                        )
                        row = dict(
                            dataset=name,
                            seed=seed,
                            bootstrap=mode,
                            fold=fold,
                            model=label,
                            order=pos,
                            samples=len(y),
                            features=X.shape[1],
                            trees=a.trees,
                            k=params["kValue"],
                        )
                        row.update(
                            {
                                ("bootstrap_fingerprint" if k == "bootstrap" else k): v
                                for k, v in rec.items()
                                if k not in ("pred", "prob", "classes")
                            }
                        )
                        rows.append(row)
                        csv_write(out / "fold_results.csv", rows, list(rows[0]))
                    for label in labels[1:]:
                        ref = DEFAULT_REFERENCE if label == "RFMSU" else BASE
                        r, b = records[label], records[ref]
                        checks = {
                            k + "_equal": r[k] == b[k]
                            for k in (
                                "structure",
                                "bootstrap",
                                "importance",
                                "oob",
                                "classes",
                                "pred",
                            )
                        }
                        checks["prob_equal"] = equal_numeric(r["prob"], b["prob"])
                        diff = float(
                            np.max(
                                np.abs(np.asarray(r["prob"]) - np.asarray(b["prob"]))
                            )
                        )
                        requires_fast2_path = CYTHON_AVAILABLE and label in (
                            "RFMSU-Fast2",
                            "RFMSU",
                        )
                        checks["numeric_path_ok"] = (
                            not requires_fast2_path or r["numeric_path"]
                        )
                        comparisons.append(
                            dict(
                                dataset=name,
                                seed=seed,
                                bootstrap=mode,
                                fold=fold,
                                model=label,
                                reference=ref,
                                **checks,
                                max_prob_diff=diff,
                                all_equal=all(checks.values()) and diff == 0,
                            )
                        )
                    csv_write(
                        out / "equivalence.csv", comparisons, list(comparisons[0])
                    )
    summary, speed = [], []
    metrics = (
        "accuracy",
        "balanced_accuracy",
        "nodes",
        "leaves",
        "attributes",
        "depth",
        "forest_attributes",
        "fit_seconds",
        "predict_seconds",
    )
    for name in names:
        for mode in modes:
            group = [r for r in rows if r["dataset"] == name and r["bootstrap"] == mode]
            base = sum(r["fit_seconds"] for r in group if r["model"] == BASE)
            for label in MODELS:
                g = [r for r in group if r["model"] == label]
                if len(g) != len(seeds) * a.folds:
                    raise RuntimeError(
                        f"Incomplete group: {name}, {mode}, {label}: {len(g)} fits"
                    )
                s = dict(dataset=name, bootstrap=mode, model=label, fits=len(g))
                for k in metrics:
                    s[k + "_mean"] = statistics.mean(r[k] for r in g)
                    s[k + "_std"] = statistics.stdev(r[k] for r in g)
                summary.append(s)
                if label != "RFMSU":
                    total = sum(r["fit_seconds"] for r in g)
                    speed.append(
                        dict(
                            dataset=name,
                            bootstrap=mode,
                            model=label,
                            total_fit_seconds=total,
                            speedup=base / total,
                            time_reduction=100 * (1 - total / base),
                        )
                    )
    csv_write(out / "summary.csv", summary, list(summary[0]))
    csv_write(out / "speedup.csv", speed, list(speed[0]))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    for records, metric, filename, log in [
        (summary, "accuracy_mean", "accuracy", False),
        (summary, "balanced_accuracy_mean", "balanced_accuracy", False),
        (summary, "fit_seconds_mean", "fit_time", True),
        (speed, "speedup", "speedup", True),
        (speed, "time_reduction", "time_reduction", False),
        (summary, "nodes_mean", "model_complexity", False),
    ]:
        df = pd.DataFrame(records)
        df = df[df.model != "RFMSU"]
        ax = df.pivot(
            index=["dataset", "bootstrap"], columns="model", values=metric
        ).plot.bar(figsize=(12, 6), logy=log)
        ax.set_ylabel(metric)
        ax.figure.tight_layout()
        ax.figure.savefig(out / (filename + ".png"), dpi=180)
        plt.close(ax.figure)
    passed = sum(r["all_equal"] for r in comparisons)
    print(
        f"Fits: {len(rows)}; exact comparisons: {passed}/{len(comparisons)}", flush=True
    )
    return int(passed != len(comparisons))


if __name__ == "__main__":
    raise SystemExit(main())
