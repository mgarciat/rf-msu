"""Audit the archived 100-tree RFMSU benchmark without retraining."""
# SPDX-License-Identifier: GPL-3.0-or-later

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


MODELS = ("RFMSULD", "RFMSUOPT", "RFMSUOPTCY", "RFMSUOPTCYFast")
DATASETS = {
    "synthetic100": (100, 500, 13, "sample", 4, 42, "20261222"),
    "synthetic500": (500, 1000, 13, "sample", 4, 42, "20261223"),
    "leukemia": (72, 7129, 13, "weighted", 0, 1, ""),
    "ovarian": (253, 15154, 14, "weighted", 0, 1, ""),
    "breast_cancer_chin": (118, 22215, 15, "weighted", 0, 1, ""),
    "crohn_burczynski": (127, 22283, 15, "weighted", 0, 1, ""),
}
FLAGS = (
    "structure_equal",
    "pred_equal",
    "prob_equal",
    "classes_equal",
    "bootstrap_equal",
    "importance_equal",
    "oob_equal",
    "metrics_equal",
    "all_equal_vs_ld",
)
EQUAL_FIELDS = (
    "forest_fingerprint",
    "accuracy",
    "balanced_accuracy",
    "oob_score",
    "nodes",
    "leaves",
    "used_attributes",
    "mean_depth",
    "columns_discretized",
    "numeric_discretizations",
    "samples",
    "features",
    "classes",
    "train_samples",
    "test_samples",
    "seed",
    "data_seed",
    "trees",
    "k",
    "max_depth",
    "n_jobs",
    "bootstrap",
    "discretization",
    "oob",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(a, b):
    # Tolerance is for decimal summary arithmetic only, not probabilities.
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def check_archive(archive):
    """Check completeness, provenance, logged equivalence and arithmetic."""
    archive = Path(archive)
    meta = json.loads((archive / "experiment.json").read_text(encoding="utf-8"))
    require(meta["rfmsu"] == "0.4.0.dev0", "Unexpected source version")
    for filename in ("fold_results.csv", "summary.csv"):
        digest = hashlib.sha256((archive / filename).read_bytes()).hexdigest()
        require(digest == meta["archive_sha256"][filename], f"Hash: {filename}")

    # Confirm that original run metadata agrees with the recorded protocol.
    covered = []
    require(len(meta["runs"]) == 5, "Expected five source runs")
    first = meta["runs"][0]["metadata"]
    for run in meta["runs"]:
        entry = run["metadata"]
        params = entry["parameters"]
        require(entry["rfmsu"] == meta["rfmsu"], "Run version mismatch")
        require(entry["cython_available"] is True, "Cython was not loaded")
        require(
            all(
                entry[k] == first[k]
                for k in (
                    "python",
                    "numpy",
                    "sklearn",
                    "cython",
                    "platform",
                    "processor",
                )
            ),
            "Recorded environments differ",
        )
        require(
            all(
                entry["thread_environment"][key] == "1"
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
            ),
            "Thread environment mismatch",
        )
        for name in entry["datasets"]:
            _, _, k, bootstrap, depth, seed, data_seed = DATASETS[name]
            require(name not in covered, f"Repeated run: {name}")
            covered.append(name)
            require(
                params["trees"] == 100
                and params["folds"] == 3
                and params["repeat"] == 1
                and params["k"] == k
                and params["bootstrap"] == bootstrap
                and params["max_depth"] == depth
                and params["seed"] == seed
                and not params["global_discretization"],
                f"Run protocol mismatch: {name}",
            )
            if data_seed:
                offset = 1 if name == "synthetic500" else 0
                require(
                    params["data_seed"] + offset == int(data_seed),
                    f"Generation seed mismatch: {name}",
                )
            else:
                h = entry["dataset_sha256"].get(name, "")
                require(
                    len(h) == 64 and all(c in "0123456789abcdef" for c in h),
                    f"Missing data hash: {name}",
                )
    require(set(covered) == set(DATASETS), "Incomplete run metadata")

    records = read_csv(archive / "fold_results.csv")
    summaries = read_csv(archive / "summary.csv")
    groups = defaultdict(dict)
    for row in records:
        name, model = row["dataset"], row["model"]
        require(name in DATASETS and model in MODELS, "Unexpected dataset/model")
        n, d, k, boot, depth, seed, data_seed = DATASETS[name]
        key = (name, int(row["fold"]))
        require(key[1] in (1, 2, 3), f"Invalid fold: {key}")
        require(model not in groups[key], f"Duplicate fit: {key}, {model}")
        require(
            (
                int(row["samples"]),
                int(row["features"]),
                int(row["k"]),
                row["bootstrap"],
                int(row["max_depth"]),
                int(row["seed"]),
                row["data_seed"],
            )
            == (n, d, k, boot, depth, seed, data_seed),
            f"Protocol mismatch: {key}, {model}",
        )
        require(
            row["trees"] == "100"
            and row["repetition"] == "1"
            and row["n_jobs"] == "1"
            and row["discretization"] == "local"
            and row["oob"] == "True"
            and int(row["train_samples"]) + int(row["test_samples"]) == n,
            f"Invalid fit parameters: {key}, {model}",
        )
        require(
            math.isfinite(float(row["fit_seconds"])) and float(row["fit_seconds"]) > 0,
            f"Invalid fit time: {key}, {model}",
        )
        groups[key][model] = row

    pairs = 0
    require(len(groups) == 18 and len(records) == 72, "Incomplete fold fits")
    by_model = defaultdict(list)
    for key, models in groups.items():
        require(set(models) == set(MODELS), f"Missing models: {key}")
        require(
            {int(row["order"]) for row in models.values()} == {1, 2, 3, 4},
            f"Invalid execution order: {key}",
        )
        ref = models[MODELS[0]]
        fingerprint = ref["forest_fingerprint"]
        require(
            len(fingerprint) == 64
            and all(c in "0123456789abcdef" for c in fingerprint),
            f"Invalid forest fingerprint: {key}",
        )
        for model, row in models.items():
            label = f"{key}, {model}"
            require(all(row[f] == "True" for f in FLAGS), f"Mismatch: {label}")
            require(float(row["max_prob_diff"]) == 0.0, f"Probability diff: {label}")
            require(all(row[f] == ref[f] for f in EQUAL_FIELDS), f"State: {label}")
            require(
                close(
                    row["speedup_vs_ld"],
                    float(ref["fit_seconds"]) / float(row["fit_seconds"]),
                ),
                f"Fold speedup: {label}",
            )
            by_model[(key[0], model)].append(row)
            if model != MODELS[0]:
                pairs += 1
    require(pairs == 54, "Incomplete pair comparisons")

    found = set()
    for row in summaries:
        name, model = row["dataset"], row["model"]
        key = (name, model)
        require(key in by_model and key not in found, f"Invalid summary: {key}")
        found.add(key)
        selected = by_model[key]
        baseline = by_model[(name, MODELS[0])]
        total = sum(float(r["fit_seconds"]) for r in selected)
        base_time = sum(float(r["fit_seconds"]) for r in baseline)
        expected = {
            "total_fit_seconds": total,
            "speedup_vs_ld": base_time / total,
            "mean_accuracy": statistics.mean(float(r["accuracy"]) for r in selected),
            "mean_balanced_accuracy": statistics.mean(
                float(r["balanced_accuracy"]) for r in selected
            ),
        }
        require(
            row["folds"] == "3" and row["exact_pairs"] == "3", f"Summary count: {key}"
        )
        require(float(row["max_prob_diff"]) == 0.0, f"Summary probability diff: {key}")
        for field, value in expected.items():
            require(close(row[field], value), f"Summary mismatch: {key}, {field}")
    require(len(found) == 24 and found == set(by_model), "Incomplete summaries")
    print("Archive OK: 6 datasets, 72 fits, 18 paired folds, 54/54 exact comparisons.")
    print("All recorded probability differences are 0.0; summary arithmetic verified.")
    print("Archived measurements only; no models were retrained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs"
        / "benchmarks"
        / "optimized_variants_100",
    )
    args = parser.parse_args()
    check_archive(args.archive)
