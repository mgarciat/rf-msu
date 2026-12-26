# RFMSU-Fast2 (experimental variant)

RFMSU 0.5.0 introduces `RandomForestMSUOPTCYFast2`,
`TreeClassifierMSUOPTCYFast2` and `TreeMSUOPTCYFast2` as separate
classes. RFMSU 0.4.0 and every existing classifier remain available.
Fast2 is available as an optional Cython-accelerated classifier.

Starting with RFMSU 0.6.0, the public forest aliases `rfmsu.RandomForestMSU`
and `rfmsu.RFMSUClassifier` select Fast2 when the compiled Cython kernels
are available, and OPT otherwise. The original implementation remains
available as `RandomForestMSUBase` and `RFMSUBaseClassifier`, respectively.
Selection occurs at import time; restart Python after compiling the kernels.
Use explicit variant names for reproducible experiments. Fast2 retains its
experimental status and its internal Fast fallback for unsupported inputs.

## Implementation

- **Fayyad–Irani:** fit and transform a single column directly using
  prefix class counts, the original entropy functions and the original
  MDL test. Reuse an existing node sort when available. For small
  nodes (at most 64 observations), cache up to 4096 patterns of sorted
  class codes and strict adjacent-value boundaries; these determine
  accepted cut positions independently of numeric magnitudes.
  Midpoints are computed separately for each attribute.
- **Type conversion:** validate a dense numeric array once and convert
  to float64 only when necessary. Infer numeric types directly on the
  guarded route. Avoid object-column conversion and missing-value
  scans on the verified finite path.
- **Row views:** retain one shared training matrix and ordered row
  indices through bootstrap and tree induction. Preserve duplicate
  sample indices and sorted branch order. Split the target, weights
  and indices as before, but do not copy all predictor columns.
  Prediction and OOB evaluation retain the reference implementation.
- **MSU:** compute lexicographic ranks of the ordered path once per
  node, extend the ranks with each candidate and the target, and count
  the resulting integer keys in lexicographic order. Use bounded
  bincount or unique, with overflow-safe lexicographic fallback.
  Repeated or constant attributes can reuse the joint histogram;
  their marginal entropy contributions and summation order are
  unchanged.

Fast2 reuses the Cython split kernel of Fast, including its near-tie
reference safeguard. No new fast-math flags or approximate logarithm
formulas are introduced. Exact agreement is an empirical test result,
not a universal proof of floating-point equivalence. The new caches
are local to training and are not retained in the fitted model.

## Supported fast path

Fast2 accelerates finite, dense NumPy real numeric matrices under
local MSU discretization. Only losslessly convertible ordinary numeric
dtypes and bounded nonnegative finite observation weights enter the
indexed path. Missing or extreme values, mixed/categorical or object
inputs, and global discretization use the original Fast implementation.
The classifier still requires the compiled Cython kernels in both
routes, as Fast does.

Use `model.fast2_numeric_path_` after fitting the native classifier to
verify route selection. For the scikit-learn interface use
`model.native_estimator_.fast2_numeric_path_`. For known exclusively
numeric ARFF data, convert the input to a finite float64 matrix before
fitting. Do not convert genuinely mixed or categorical data merely
to enable the fast route.

## Execution

From this checkout, install the optional dependencies and build the
existing Cython kernels:

```bash
python -m pip install -e ".[test,cython]"
python -m rfmsu.build_opt_kernels
```

```python
import numpy as np
from sklearn.datasets import load_iris
from rfmsu.sklearn import RandomForestMSUOPTCYFast, RandomForestMSUOPTCYFast2

X, y = load_iris(return_X_y=True)
params = dict(numIterations=10, random_state=42, n_jobs=1)
fast = RandomForestMSUOPTCYFast(**params).fit(X, y)
fast2 = RandomForestMSUOPTCYFast2(**params).fit(X, y)
assert fast2.native_estimator_.fast2_numeric_path_
np.testing.assert_array_equal(fast.predict_proba(X), fast2.predict_proba(X))
```

The native names in `rfmsu` and adapter names in `rfmsu.sklearn`
are identical. `rfmsu.RFMSUOPTCYFast2Classifier` selects the adapter.

## Paired performance benchmark

The standalone runner uses the same inputs, seeds, folds, bootstrap
mode, and tree parameters for Fast and Fast2. It rotates fit order,
checks structure, probabilities, classes, bootstrap, importance,
OOB scores and metrics, and fails if the indexed path is not active
or an equivalence check fails. Timing is descriptive and is not an
assertion in regression tests.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u examples/benchmark_fast2.py \
    --trees 3 --folds 3 --k 13 \
    --output-dir "$HOME/rfmsu-results/fast2-pilot"
```

For the previous real-data protocol, select each dataset and its k
value explicitly, use 100 trees, weighted bootstrap, unlimited
depth and seed 1. For example:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u examples/benchmark_fast2.py \
    --data-dir "$HOME/rfmsu-datasets" --dataset leukemia \
    --trees 100 --folds 3 --k 13 --bootstrap weighted \
    --max-depth 0 --seed 1 \
    --output-dir "$HOME/rfmsu-results/fast2-leukemia-100"
```

Use k=14 for Ovarian and k=15 for Breast Cancer Chin and Crohn
Burczynski. The maintainer's completed experiment is archived in {doc}`fast2-benchmark`.

## Preliminary local results (development environment)

The initial small benchmark used three trees, three stratified folds,
sample bootstrap, depth four, seed 42, k=min(13, dimensionality)
and single-thread execution. Python 3.12.16, NumPy 2.3.5 and
scikit-learn 1.8.0 were used. This is a local development-source
measurement, not the maintainer's earlier 100-tree experiment.

| Dataset | Fast total (s) | Fast2 total (s) | Speedup | Exact pairs |
|---|---:|---:|---:|---:|
| Iris | 0.1001 | 0.0986 | 1.02x | 3/3 |
| Wine | 0.5155 | 0.4235 | 1.22x | 3/3 |
| Breast Cancer Wisconsin | 0.7789 | 0.6205 | 1.26x | 3/3 |
| Synthetic 100 x 500 | 1.3260 | 0.9523 | 1.39x | 3/3 |
| Synthetic 500 x 1000 | 1.9809 | 1.2147 | 1.63x | 3/3 |

All 15 variant comparisons matched exactly in all recorded checks,
with maximum probability difference zero. Times are hardware- and
workload-dependent; the very small Iris difference is not a robust
speedup claim. Do not combine these ratios with the previously
published real-data speedups. The maintainer's subsequent 39-pair
study, using a distinct software environment, is documented in
{doc}`fast2-benchmark`.

- {download}`Fold results <benchmarks/fast2_pilot/fold_results.csv>`
- {download}`Summary <benchmarks/fast2_pilot/summary.csv>`
- {download}`Experiment metadata <benchmarks/fast2_pilot/experiment.json>`

## RFMSU 0.6.0 benchmark

The archived 0.6.0 benchmark covers six datasets, two bootstrap modes, 396 fits and 324 exact paired comparisons. Fast2 achieved a 37.89x aggregate training speedup over Base with Cython (97.36% reduction); without Cython, OPT achieved 12.43x (91.96% reduction). These are measured results for the tested configurations, not universal guarantees.

Fast2 also reduced aggregate training time by 45.54% relative to Fast.
See the [benchmark report](rfmsu-060-benchmark.md).

## Regression validation

```bash
python -m pytest -v tests/test_fast2.py
python scripts/check_sklearn.py \
    --case RandomForestMSUOPTCYFast2_sample \
    --case RandomForestMSUOPTCYFast2_weighted \
    --case TreeClassifierMSUOPTCYFast2
```

Tests cover exact cut points and encodings, ordered joint histograms,
repeated and constant features, sample and weighted bootstrap,
fractional and zero weights, tree structure, OOB, parallel fitting,
serialization, categorical/missing/global fallback, and the absence
of full predictor-matrix materialization during eligible tree fitting.
The initial full suite passed 665 tests, with one optional skip
and 637 passing subtests. Four additional no-materialization tests
passed separately (28 focused Fast2 tests in total). The three new
scikit-learn 1.8.0 estimator configurations completed 183 checks:
180 passed, three documented sample-weight-equivalence expected
failures, and no unexpected failures or skips. Fast2 inherits the
existing sample-weight equivalence limitation and the Fast split
entropy heuristic.
