"""Audit Fast2 benchmark provenance and recorded checks without retraining."""
# SPDX-License-Identifier: GPL-3.0-or-later

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


DATASETS = {
    "iris": (150, 4),
    "wine": (178, 13),
    "breast_cancer": (569, 30),
    "synthetic100": (100, 500),
    "synthetic500": (500, 1000),
    "leukemia": (72, 7129),
    "ovarian": (253, 15154),
    "breast_cancer_chin": (118, 22215),
    "crohn_burczynski": (127, 22283),
}
SYNTHETIC = ("synthetic100", "synthetic500")
REAL = ("leukemia", "ovarian", "breast_cancer_chin", "crohn_burczynski")
# datasets, trees, k, bootstrap, max_depth, seed
RUNS = {
    "fast2-pilot": (tuple(DATASETS)[:5], 3, 13, "sample", 4, 42),
    "fast2-synthetic-100": (SYNTHETIC, 100, 13, "sample", 4, 42),
    "fast2-synthetic-weighted-100": (SYNTHETIC, 100, 13, "weighted", 0, 1),
    **{
        f"fast2-{name}-100": ((name,), 100, k, "weighted", 0, 1)
        for name, k in zip(REAL, (13, 14, 15, 15))
    },
}
FLAGS = (
    "fast2_numeric_path",
    "structure_equal",
    "pred_equal",
    "prob_equal",
    "classes_equal",
    "bootstrap_equal",
    "importance_equal",
    "oob_equal",
    "metrics_equal",
    "all_equal",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_string(value):
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(a, b):
    # Tolerance covers reported summary arithmetic, never equivalence checks.
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def check_archive(archive):
    archive = Path(archive)
    meta = json.loads((archive / "experiment.json").read_text(encoding="utf-8"))
    require(meta["rfmsu"] == "0.5.0.dev0", "Unexpected source version")
    require(sha256_string(meta["source_archive_sha256"]), "Invalid archive hash")
    for filename in ("fold_results.csv", "summary.csv"):
        digest = hashlib.sha256((archive / filename).read_bytes()).hexdigest()
        require(digest == meta["archive_sha256"][filename], f"Hash: {filename}")

    covered = set()
    environment_keys = ("python", "numpy", "sklearn", "platform")
    first = meta["runs"][0]["metadata"]
    for entry in meta["runs"]:
        run = entry["run"]
        require(run in RUNS and run not in covered, f"Unexpected run: {run}")
        covered.add(run)
        datasets, trees, k, boot, depth, seed = RUNS[run]
        m = entry["metadata"]
        p = m["parameters"]
        require(m["rfmsu"] == meta["rfmsu"], f"Version: {run}")
        require(m["cython_available"] is True, f"Missing Cython: {run}")
        require(all(m[key] == first[key] for key in environment_keys), "Environment")
        require(
            all(
                m["thread_environment"][key] == "1"
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
            ),
            f"Threads: {run}",
        )
        require(
            tuple(m["datasets"]) == datasets
            and (
                p["dataset"] is None
                if run == "fast2-pilot"
                else tuple(p["dataset"]) == datasets
            )
            and (p["trees"], p["k"], p["bootstrap"], p["max_depth"], p["seed"])
            == (trees, k, boot, depth, seed)
            and p["folds"] == 3
            and p["repeat"] == 1
            and p["data_seed"] == 20261222,
            f"Protocol: {run}",
        )
        require(
            set(m["dataset_sha256"]) == set(datasets) & set(REAL)
            and all(sha256_string(h) for h in m["dataset_sha256"].values()),
            f"Dataset hashes: {run}",
        )
        require(
            set(entry["original_file_sha256"])
            == {"fold_results.csv", "summary.csv", "experiment.json"}
            and all(sha256_string(h) for h in entry["original_file_sha256"].values()),
            f"Original input hashes: {run}",
        )
    require(covered == set(RUNS), "Incomplete source metadata")

    expected = {
        (run, name, fold)
        for run, spec in RUNS.items()
        for name in spec[0]
        for fold in (1, 2, 3)
    }
    seen = set()
    groups = defaultdict(list)
    for row in read_csv(archive / "fold_results.csv"):
        run, name, fold = row["run"], row["dataset"], int(row["fold"])
        key = (run, name, fold)
        require(key in expected and key not in seen, f"Invalid pair: {key}")
        seen.add(key)
        datasets, trees, k, boot, depth, seed = RUNS[run]
        n, d = DATASETS[name]
        protocol = (
            int(row["samples"]),
            int(row["features"]),
            int(row["trees"]),
            int(row["k"]),
            row["bootstrap"],
            int(row["max_depth"]),
            int(row["seed"]),
        )
        require(
            protocol == (n, d, trees, min(k, d), boot, depth, seed), f"Protocol: {key}"
        )
        expected_first = (
            "RFMSUOPTCYFast2"
            if (datasets.index(name) + fold + 1) % 2
            else "RFMSUOPTCYFast"
        )
        require(
            row["repetition"] == "1" and row["first_model"] == expected_first,
            f"Fit order: {key}",
        )
        require(all(row[f] == "True" for f in FLAGS), f"Equivalence: {key}")
        require(float(row["max_prob_diff"]) == 0.0, f"Probability difference: {key}")
        require(
            sha256_string(row["fast_fingerprint"])
            and row["fast_fingerprint"] == row["fast2_fingerprint"],
            f"Structure fingerprint: {key}",
        )
        for metric in ("accuracy", "balanced_accuracy"):
            left, right = float(row[f"fast_{metric}"]), float(row[f"fast2_{metric}"])
            require(0.0 <= left <= 1.0 and left == right, f"{metric}: {key}")
        a, b = float(row["fast_fit_seconds"]), float(row["fast2_fit_seconds"])
        require(
            math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0,
            f"Fit time: {key}",
        )
        require(close(row["speedup_vs_fast"], a / b), f"Fold ratio: {key}")
        groups[(run, name)].append(row)
    require(seen == expected, "Missing fold pairs")

    found = set()
    for row in read_csv(archive / "summary.csv"):
        key = row["run"], row["dataset"]
        require(key in groups and key not in found, f"Invalid summary: {key}")
        found.add(key)
        rows = groups[key]
        a = sum(float(r["fast_fit_seconds"]) for r in rows)
        b = sum(float(r["fast2_fit_seconds"]) for r in rows)
        require(
            int(row["paired_fits"]) == int(row["exact_pairs"]) == len(rows),
            f"Summary counts: {key}",
        )
        require(float(row["max_prob_diff"]) == 0.0, f"Summary probability: {key}")
        require(
            close(row["fast_fit_seconds"], a)
            and close(row["fast2_fit_seconds"], b)
            and close(row["speedup_vs_fast"], a / b),
            f"Summary arithmetic: {key}",
        )
    require(found == set(groups), "Incomplete summaries")
    print(
        f"Fast2 archive: {len(seen)}/{len(expected)} exact recorded pairs, "
        f"{2 * len(seen)} fits, {len(found)} dataset-run summaries, "
        "all numeric paths active; maximum probability difference 0.0"
    )
    real_rows = [
        r for (run, name), rows in groups.items() if name in REAL for r in rows
    ]
    a = sum(float(r["fast_fit_seconds"]) for r in real_rows)
    b = sum(float(r["fast2_fit_seconds"]) for r in real_rows)
    print(
        f"Real datasets: Fast {a:.2f} s, Fast2 {b:.2f} s, "
        f"{a / b:.2f}x, {100 * (1 - b / a):.2f}% less fit time"
    )
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1] / "docs/benchmarks/fast2_maintainer"
        ),
    )
    check_archive(parser.parse_args().archive)
