"""Run all scikit-learn checks, with explicit, scientifically justified xfails.

Run from the root of the source tree after pip install ".[sklearn]":
    python scripts/check_sklearn.py
"""
import argparse
from collections import Counter
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.utils.estimator_checks import check_estimator
import rfmsu
from rfmsu.sklearn import (
    RandomForest,
    RandomForestMSU,
    RandomForestMSULD,
    RandomForestMSUOPT,
    RandomForestMSUOPTCY,
    RandomForestMSUOPTCYFast,
    RandomForestMSUOPTCYFast2,
    TreeClassifier,
    TreeClassifierMSU,
    TreeClassifierMSULD,
    TreeClassifierMSUOPT,
    TreeClassifierMSUOPTCY,
    TreeClassifierMSUOPTCYFast,
    TreeClassifierMSUOPTCYFast2,
)

CHECK = "check_sample_weight_equivalence_on_dense_data"
BOOTSTRAP_REASON = (
    "An exact equivalence between observation weights and repeated/removed "
    "observations is not guaranteed by the original bootstrap procedure."
)
MSU_REASON = (
    "Native MSU selection uses unweighted empirical frequencies, whereas "
    "weights affect splitting and class distributions. Repeating/removing "
    "rows can change the MSU estimate as well as the splits."
)
CASES = {
    "RandomForest": (RandomForest(), {CHECK: BOOTSTRAP_REASON}),
    "RandomForestMSU_sample": (
        RandomForestMSU(bootstrap_mode="sample"),
        {CHECK: BOOTSTRAP_REASON + " " + MSU_REASON},
    ),
    "RandomForestMSU_weighted": (
        RandomForestMSU(bootstrap_mode="weighted"),
        {CHECK: BOOTSTRAP_REASON + " " + MSU_REASON},
    ),
    "RandomForestMSULD_sample": (
        RandomForestMSULD(bootstrap_mode="sample"),
        {CHECK: BOOTSTRAP_REASON + " " + MSU_REASON},
    ),
    "RandomForestMSULD_weighted": (
        RandomForestMSULD(bootstrap_mode="weighted"),
        {CHECK: BOOTSTRAP_REASON + " " + MSU_REASON},
    ),
    "TreeClassifierMSULD": (TreeClassifierMSULD(), {CHECK: MSU_REASON}),
    "TreeClassifier": (TreeClassifier(), {}),
    "TreeClassifierMSU": (TreeClassifierMSU(), {CHECK: MSU_REASON}),
}


for forest, tree in (
    (RandomForestMSUOPT, TreeClassifierMSUOPT),
    (RandomForestMSUOPTCY, TreeClassifierMSUOPTCY),
    (RandomForestMSUOPTCYFast, TreeClassifierMSUOPTCYFast),
    (RandomForestMSUOPTCYFast2, TreeClassifierMSUOPTCYFast2),
):
    for mode in ("sample", "weighted"):
        CASES[f"{forest.__name__}_{mode}"] = (
            forest(bootstrap_mode=mode),
            {CHECK: BOOTSTRAP_REASON + " " + MSU_REASON},
        )
    CASES[tree.__name__] = (tree(), {CHECK: MSU_REASON})


def main():
    expected = (
        RandomForestMSUOPTCYFast2
        if rfmsu.CYTHON_AVAILABLE
        else RandomForestMSUOPT
    )

    if rfmsu.RFMSUClassifier is not expected:
        raise RuntimeError("Unexpected default RFMSU classifier")

    if rfmsu.RFMSUBaseClassifier is not RandomForestMSU:
        raise RuntimeError("Unexpected base RFMSU classifier")

    print("Public sklearn aliases: PASSED", flush=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--json", type=Path, help="write the complete result as JSON")
    args = parser.parse_args()
    unavailable = [
        name for name in CASES if "OPTCY" in name and not rfmsu.CYTHON_AVAILABLE
    ]
    if args.case and any(name in unavailable for name in args.case):
        parser.error("Build the Cython extension before requesting an OPTCY case")
    selected = args.case or [name for name in CASES if name not in unavailable]
    report = {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "rfmsu": rfmsu.__version__,
        "cython_available": rfmsu.CYTHON_AVAILABLE,
        "unavailable_cases": unavailable,
        "cases": {},
    }
    print({k: v for k, v in report.items() if k != "cases"}, flush=True)
    failed = False
    for name in selected:
        model, expected_failures = CASES[name]
        results = check_estimator(
            model,
            expected_failed_checks=expected_failures,
            on_fail=None,
            on_skip=None,
        )
        records = []
        for result in results:
            record = {
                "check_name": result["check_name"],
                "status": result["status"],
                "expected_to_fail": result["expected_to_fail"],
                "expected_to_fail_reason": result["expected_to_fail_reason"],
                "exception": str(result["exception"])
                if result["exception"] is not None
                else None,
            }
            records.append(record)
            if record["status"] != "passed":
                print(
                    f"{name}: {record['check_name']} -> {record['status']}", flush=True
                )
                print(record["exception"], flush=True)
            elif record["expected_to_fail"]:
                print(
                    f"{name}: {record['check_name']} "
                    "unexpectedly passed; review xfail.",
                    flush=True,
                )
        counts = dict(Counter(r["status"] for r in records))
        report["cases"][name] = {
            "total": len(records), "counts": counts, "checks": records,
            "params": model.get_params(),
        }
        print(name, counts, flush=True)
        failed |= bool(counts.get("failed", 0))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, default=str) + "\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
