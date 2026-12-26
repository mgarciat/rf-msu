# RFMSU: scikit-learn compatibility

## Design

RFMSU 0.2.0 introduced a separate `rfmsu.sklearn` module based on
composition. The native interfaces remain available.

RFMSU 0.2.1 adds a native conventional RandomForest fallback for
unseen categorical values and rejects all-zero weights at the adapter
boundary, without changing the original MSU criterion, split selection
or bootstrap algorithm. RFMSU 0.3.0 adds separate experimental lazy MSU
forest and tree adapters; RFMSU 0.4.0 also adds OPT, CY and CY-Fast
forest and tree adapters. The original estimators remain available.

| Native API | Scikit-learn API |
| --- | --- |
| `rfmsu.RandomForest` | `rfmsu.sklearn.RandomForest` |
| `rfmsu.RandomForestMSU` | `rfmsu.RFMSUClassifier` (automatic) |
| `rfmsu.RandomForestMSUBase` | `rfmsu.RFMSUBaseClassifier` (original) |
| `rfmsu.TreeClassifier` | `rfmsu.sklearn.TreeClassifier` |
| `rfmsu.TreeClassifierMSU` | `rfmsu.sklearn.TreeClassifierMSU` |
| `rfmsu.RandomForestMSULD` | `rfmsu.sklearn.RandomForestMSULD` (also `rfmsu.RFMSULDClassifier`) |
| `rfmsu.TreeClassifierMSULD` | `rfmsu.sklearn.TreeClassifierMSULD` |
| `rfmsu.RandomForestMSUOPT` | `rfmsu.sklearn.RandomForestMSUOPT` |
| `rfmsu.RandomForestMSUOPTCY` | `rfmsu.sklearn.RandomForestMSUOPTCY` |
| `rfmsu.RandomForestMSUOPTCYFast` | `rfmsu.sklearn.RandomForestMSUOPTCYFast` |
| `rfmsu.TreeClassifierMSUOPT` | `rfmsu.sklearn.TreeClassifierMSUOPT` |
| `rfmsu.TreeClassifierMSUOPTCY` | `rfmsu.sklearn.TreeClassifierMSUOPTCY` |
| `rfmsu.TreeClassifierMSUOPTCYFast` | `rfmsu.sklearn.TreeClassifierMSUOPTCYFast` |
| `rfmsu.RandomForestMSUOPTCYFast2` | `rfmsu.sklearn.RandomForestMSUOPTCYFast2` |
| `rfmsu.TreeClassifierMSUOPTCYFast2` | `rfmsu.sklearn.TreeClassifierMSUOPTCYFast2` |

The new classes derive from `ClassifierMixin` and `BaseEstimator`, use
explicit constructor parameters, defer validation and model construction
until `fit`, validate data with `validate_data`, and use
`check_is_fitted` before prediction. A new native estimator is constructed
on every fit. Learning does not modify the adapter's hyperparameters.

All original forest hyperparameters, both bootstrap modes, optional sample
weights, the parallelization and out-of-bag configuration and the MSU
discretization options are forwarded. The native tree's fit-time parameter
`rediscretize_msu_per_node` is exposed in the MSU tree's constructor as well,
making it available to model selection. Tree debug output is off by default
in the adapters; the native API defaults are unchanged. The tree's native
constructor arguments `weights`, `X_msu_discrete_`, and `msu_encoding_` are
not adapter hyperparameters; supply sample weights and precomputed MSU data
with `fit`. For standalone trees the native RNG is seeded using `seed`;
`random_state` is forwarded but does not replace that seed in the original
implementation. Forests use `random_state` in preference to `seed` when
provided. These legacy semantics are retained by the adapters.

Starting with RFMSU 0.6.0, the public forest aliases `rfmsu.RandomForestMSU`
and `rfmsu.RFMSUClassifier` select Fast2 when the compiled Cython kernels
are available, and OPT otherwise. The original implementation remains
available as `RandomForestMSUBase` and `RFMSUBaseClassifier`, respectively.
Selection occurs at import time; restart Python after compiling the kernels.
Use explicit variant names for reproducible experiments. Fast2 retains its
experimental status and its internal Fast fallback for unsupported inputs.

The historical imports `rfmsu.random_forest_msu.RandomForestMSU` and
`rfmsu.sklearn.RandomForestMSU` still identify the original implementation.
Within `rfmsu.sklearn`, `RandomForestMSUBase` is the original adapter and
`RandomForestMSUDefault` is the automatic alias. These names are aliases,
not additional estimator classes. Individual tree names are unchanged.

See {doc}`migration-060`.

## Input and learned attributes

The adapter deliberately implements the dense finite numerical
scikit-learn interface. It rejects sparse, complex and nonfinite inputs,
and continuous or invalid classification targets. The original interface
remains available to use the original missing-value and mixed-category
logic. Use a numeric preprocessing pipeline (e.g. one-hot or ordinal
encoding and imputation) for mixed data in the adapter API. Such preprocessing
can alter the learned model relative to the native mixed-feature procedure.

The adapter exposes `n_features_in_`, `classes_`, and, when string column names
are supplied by a DataFrame, `feature_names_in_`. It also exposes
`feature_types_`, `feature_names_` and the fitted `native_estimator_`.
Forests expose the native tree list, bootstrap indices/counts, and out-of-bag
attributes when computed. Trees expose `tree_`, `categorical_values_` and
`impurity_decreases_`. For all original inspection/reporting methods,
use the fitted `native_estimator_`.

The proxy uses the original classifier's probabilities (not a reconstructed
or normalized replacement); `predict` selects the maximum probability in
the original class order. Some native implementation-specific edge cases
remain outside the scope of the API check suite. RFMSU 0.2.1
corrected the zero-mass fallback for unseen categorical values
in the native conventional RandomForest.

## Sample weights

Since RFMSU 0.2.1, `sample_weight` must be a one-dimensional
vector of finite nonnegative weights of length `n_samples`, containing
at least one positive value. A completely zero vector raises
`ValueError` in the scikit-learn adapters. Partially zero weights
remain accepted, but their effect on MSU is subject to the limitations
described below.

The check `check_sample_weight_equivalence_on_dense_data` compares a model
trained with integer weights against a model trained with physical row
repetition/removal. This is stronger than accepting sample weights or
verifying that they influence learning.

- The original bootstrapped forests do not guarantee this exact
  equivalence because weighting observations and changing the training
  population do not generally generate identical bootstrap samples.
- The MSU tree uses unweighted empirical frequencies in its MSU score.
  Observation weights influence class and split distributions, but do
  not directly weight the MSU score or supervised discretization.
- The same named equivalence check also fails for scikit-learn's
  `RandomForestClassifier(bootstrap=True)` in local tests with versions
  1.7.2 and 1.8.0; it passes with `bootstrap=False`.

The stochastic nature of the check is discussed in
[scikit-learn issue #16298](https://github.com/scikit-learn/scikit-learn/issues/16298).
Starting with version 1.9, [PR #31529](https://github.com/scikit-learn/scikit-learn/pull/31529)
changed how scikit-learn's forests use weights for bootstrap sampling.
RFMSU retains the original behavior for reproducibility. The standalone
MSU tree failure is not explained by bootstrap randomness, and
fully weight-aware MSU selection remains a separate development task.

The test runner executes the equivalence check and records it as an
expected failure for seven affected RFMSU 0.3.0 configurations (including
three LD configurations). The 0.4.0 runner additionally registers
three OPT and six compiled CY/CY-Fast configurations with the same
documented limitation. When the extension is not built, the six CY cases
are explicitly listed as unavailable, not counted as passes. Compiled
CI runs them separately. Expected failures are not passes. In the archived
RFMSU 0.2.1 / scikit-learn 1.10.0 run, five Array API checks were
also skipped because `SCIPY_ARRAY_API` was not configured; general
Array API support is not claimed. See the [validation report](validation-report.md)
for the isolated sample-weight experiments.

## Installation and verification

Install the published Python package with the optional compatibility
interface:

```bash
python -m pip install "rfmsu[sklearn]>=0.4.0"
```

For validation of the current development checkout, use a separate
environment and run the following from the source project root:

```bash
python -m pip install ".[test]" pytest-cov
python -m pytest tests -ra
python scripts/check_sklearn.py --json estimator-checks.json
```

The source can also be imported directly without installing any RFMSU
distribution, after installing the dependencies independently. Restart
the Jupyter kernel if an older RFMSU module has already been imported:

```python
import sys
sys.path.insert(0, "/path/to/rfmsu-0.4.0/src")
import rfmsu
print(rfmsu.__version__, rfmsu.__file__)
from rfmsu import RFMSUClassifier
from sklearn.utils.estimator_checks import check_estimator
results = check_estimator(
    RFMSUClassifier(),
    expected_failed_checks={
        "check_sample_weight_equivalence_on_dense_data":
            "Exact repetition equivalence is not guaranteed under bootstrap "
            "or unweighted MSU selection.",
    },
    on_fail="warn",
)
from collections import Counter
print(Counter(r["status"] for r in results))
```

## Validated environments and continuous integration

The RFMSU 0.3.0.dev0 source validation on Python 3.10.19 / scikit-learn
1.7.2 reports 481 passing estimator checks, seven expected failures,
zero unexpected failures and zero skips. The local regression suite
reports 566 passing tests and 110 passing subtests, with 94.24%
statement coverage and 93% combined statement/branch coverage
(rounded). The CI matrix also covers scikit-learn 1.8.0 and 1.10.0.
See the validation report and workflow logs for precise scope.

### Historical RFMSU 0.2.1 validation

| Python | Scikit-learn | Passed | Xfail | Failed | Skipped |
|---|---|---:|---:|---:|---:|
| 3.10.19 | 1.7.2 | 301 | 4 | 0 | 0 |
| 3.12.16 | 1.8.0 | 301 | 4 | 0 | 0 |
| 3.12.16 | 1.10.0 | 301 | 4 | 0 | 5 |

The first two rows report earlier local validation. The third row
reports the development-branch result on 21 December 2026 following
the all-zero weight correction. The expanded CI matrix revalidates
all three configurations. Scikit-learn 1.10.0 requires Python 3.12
or later.

The RFMSU 0.2.1 local scientific and software regression suite collected
556 tests, of which 555 passed and one was skipped because the optional
Numba backend was not installed.
Statement coverage was 94.04%, branch coverage 90.94%, and
combined coverage 93.19% (93% rounded).
The public coverage report uses the Python 3.12 /
scikit-learn 1.8.0 CI configuration for continuity.

See the [validation report](validation-report.md) for precise scope;
[API reference](api-reference.md) for estimator parameters and methods;
and [example gallery](examples.md) for executable examples.

## Before submission to scikit-learn-contrib

- The Python distribution declares GPL-3.0-or-later and includes
  [LICENSE](https://github.com/mgarciat/rf-msu/blob/main/LICENSE)
  and [NOTICE.md](https://github.com/mgarciat/rf-msu/blob/main/NOTICE.md).
  Complete the remaining provenance and license review of the Java
  implementation and bundled legacy libraries.
- Maintain automated style checks, tests, coverage, documentation,
  and reproducible validation of the source and built distribution.
- Document the sample-weight expected failures transparently when seeking
  review. The maintainers of scikit-learn-contrib decide whether these
  documented exceptions are acceptable.
- Do not claim acceptance or membership until the project has been
  reviewed. Publication does not imply acceptance into scikit-learn-contrib.

Official project criteria and procedure:
[scikit-learn-contrib workflow](https://github.com/scikit-learn-contrib/scikit-learn-contrib/blob/master/workflow.md).
