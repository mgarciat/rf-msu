# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate the archived RFMSU 0.6.0 benchmark."""

import csv
from pathlib import Path


ROOT = (
    Path(__file__).resolve().parents[1]
    / "docs" / "benchmarks" / "v0.6.0"
)

EXPERIMENTS = {
    "cython-sample": (126, 108),
    "cython-weighted": (126, 108),
    "without-cython": (144, 108),
}

KEYS = ("dataset", "seed", "bootstrap", "fold", "model")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_duplicates(rows, name):
    keys = [tuple(row[k] for k in KEYS) for row in rows]
    require(len(keys) == len(set(keys)), f"{name}: duplicates")


def main():
    total_fits = 0
    total_pairs = 0

    for name, (expected_fits, expected_pairs) in EXPERIMENTS.items():
        directory = ROOT / name

        folds = read_csv(directory / "fold_results.csv")
        pairs = read_csv(directory / "equivalence.csv")

        require(len(folds) == expected_fits, f"{name}: fit count")
        require(len(pairs) == expected_pairs, f"{name}: pair count")

        check_duplicates(folds, name)
        check_duplicates(pairs, name)

        for row in pairs:
            require(
                row["all_equal"].lower() == "true",
                f"{name}: failed equivalence",
            )
            require(
                float(row["max_prob_diff"]) == 0,
                f"{name}: probability difference",
            )

        total_fits += len(folds)
        total_pairs += len(pairs)

        print(f"{name}: PASSED")

    require(total_fits == 396, "Unexpected total fit count")
    require(total_pairs == 324, "Unexpected total pair count")

    print(f"Total fits: {total_fits}")
    print(f"Exact comparisons: {total_pairs}")
    print("RFMSU 0.6.0 ARCHIVE VALIDATION: PASSED")


if __name__ == "__main__":
    main()
