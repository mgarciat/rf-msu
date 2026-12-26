# Validation report — RFMSU

## RFMSU 0.6.0 development validation

Local source-checkout validation with compiled Cython kernels passed 697
pytest tests and 637 subtests, including 27 new public API tests.
Separate alias checks covered 144 paired comparisons across compiled and
uncompiled environments, with exact agreement within each environment.
Serialization checks recovered 44 pickle/joblib model instances from
0.5.0 with identical predictions and probabilities in the tested compatible
environments. These checks do not establish universal numerical equivalence
or cross-version dependency compatibility. Historical reports below retain
their original version labels.

Without compiled kernels, 638 tests passed, 59 were skipped and 116 subtests passed.
All 28 gallery examples ran successfully in each environment, both independently
and during strict Sphinx builds. The final targeted scikit-learn checks passed
120 checks with two documented expected failures and no unexpected failures.
The archived benchmark contains 396 fits and 324 exact comparisons. Complete-run
checkpoint recovery preserved all six result files byte for byte.
See the [0.6.0 benchmark report](rfmsu-060-benchmark.md).

## RFMSU 0.5.0.dev0 Fast2 development validation

The {doc}`fast2` guide reports exact-equivalence tests, preliminary
paired timing measurements, three new estimator-check configurations,
and the finite numeric route restrictions. These local results are
development validation; no new PyPI release is implied.

The {doc}`fast2-benchmark` report archives seven maintainer runs
reported on 25 December 2026. Its audit confirms 39/39 exact recorded
pairs, 78 fits, all Fast2 numeric paths active and zero maximum
probability differences. The 12 real-data pairs reduced aggregate
fit time by 48.95% (1.96x) relative to Fast; archive checks verify the
recorded evidence, not an independent rerun.

## RFMSU 0.4.0.dev0 optimized variants

The {doc}`optimized-variants` guide describes the focused scientific
and regression tests, optional compiled-kernel validation and
numerical restrictions of the three additional classifiers.

The completed {doc}`optimized-variants-100-benchmark` archives the
maintainer's six-dataset experiment reported on 24 December 2026.
It used 100 trees per fit and three paired folds per dataset.
The archive audit confirms 72 fits, 54/54 exact variant-versus-LD
comparisons and zero recorded maximum probability differences,
including agreement of the recorded structural fingerprints.
These results verify the archived records rather than recomputing
the fitted estimators. Earlier validation records below are retained.

## RFMSU 0.3.0.dev0 source validation

Local development-candidate validation reported by the maintainer on
23 December 2026 used Python 3.10.19, NumPy 1.26.4 and scikit-learn 1.7.2.
These results do not replace the historical 0.2.1 validation below.

| Metric | Result |
|---|---:|
| Collected tests | 566 |
| Passed | 566 |
| Passing subtests (reported separately) | 110 |
| Failed / skipped / expected failures in pytest | 0 / 0 / 0 |
| Statement coverage | 94.24% (2,766 / 2,935) |
| Combined statement and branch coverage (rounded) | 93% |
| Combined coverage, `random_forest_msu_ld.py` | 83% |
| Combined coverage, `random_tree_msu_ld.py` | 95% |

The coverage console summary does not give the exact overall branch
coverage percentage; only the rounded combined score is recorded here.

| Estimator configuration | Passed | Expected failures |
|---|---:|---:|
| RandomForest | 60 | 1 |
| RandomForestMSU (sample) | 60 | 1 |
| RandomForestMSU (weighted) | 60 | 1 |
| RandomForestMSULD (sample) | 60 | 1 |
| RandomForestMSULD (weighted) | 60 | 1 |
| TreeClassifier | 61 | 0 |
| TreeClassifierMSU | 60 | 1 |
| TreeClassifierMSULD | 60 | 1 |
| **Total** | **481** | **7** |

All 488 estimator checks completed with zero unexpected failures and
zero skips. Each expected failure is
`check_sample_weight_equivalence_on_dense_data`. The three new LD
configurations reproduce the corresponding original MSU diagnostics;
they do not introduce a new category of expected failure. The CI matrix
also covers scikit-learn 1.8.0 and 1.10.0; this section records only
the detailed local results for 1.7.2.

The {doc}`small and synthetic <lazy-discretization-benchmark>` and
{doc}`real high-dimensional <lazy-discretization-real-benchmark>`
benchmarks report 42 exactly matching pairs in total (100 trees per fit).
The paired checks cover predictions, class probabilities, bootstrap
state and recursively checked tree state; they are not a general proof
of implementation equivalence.

## RFMSU 0.2.1 source validation

Release-candidate validation performed on 22 December 2026
using the RFMSU 0.2.1 source checkout. These measurements
complement the earlier development and distribution validation
following the RFMSU 0.2.0 release.

### Estimator compatibility

| Python | Scikit-learn | Checks | Passed | Xfail | Failed | Skipped |
|---|---|---:|---:|---:|---:|---:|
| 3.10.19 | 1.7.2 | 305 | 301 | 4 | 0 | 0 |
| 3.12.16 | 1.8.0 | 305 | 301 | 4 | 0 | 0 |
| 3.12.16 | 1.10.0 | 310 | 301 | 4 | 0 | 5 |

The first and third rows were reproduced locally with the
RFMSU 0.2.1 source checkout. The second row summarizes earlier
validation with scikit-learn 1.8.0. The CI matrix covers all
three environments.

The five skipped checks in scikit-learn 1.10.0 concern Array API
validation when `SCIPY_ARRAY_API` is not configured. General Array API
support is not claimed.

### Scientific and software regression tests

The latest local environment used Python 3.12.16, NumPy 2.5.5,
SciPy 1.18.1 and scikit-learn 1.10.0.

| Metric | Result |
|---|---:|
| Collected tests | 556 |
| Passed | 555 |
| Failed | 0 |
| Skipped | 1 |
| Expected failures | 0 |
| Statement coverage | 94.04% (2,684 / 2,854) |
| Branch coverage | 90.94% (984 / 1,082) |
| Combined coverage | 93.19% (93% rounded) |

The skipped test requires the optional Numba backend, which is
validated separately in CI with scikit-learn 1.8.0.

The previous local suite collected 524 tests (523 passed, one
optional skip), with 86.26% statement and 78.74% branch coverage.
The 32 additional tests cover weighted distributions, missing values,
numeric split boundaries, induction and stopping conditions, MSU
discretization and row alignment, depth limits, tie policies and
diagnostic output. No classifier source code was changed.

Earlier development changes corrected two edge cases:

- Previously unseen categorical values in the native conventional
  RandomForest use the class distribution of the current categorical
  node. Regression tests cover probability averaging and majority voting.
- All scikit-learn adapters reject all-zero sample weights with a
  ValueError while retaining support for partially zero weights.
  A seventh integration test covers the five estimator configurations.

Neither correction changes the MSU criterion or the bootstrap algorithm.
The published coverage report continues to use the Python 3.12 /
scikit-learn 1.8.0 CI artifact, rather than switching baselines.

### Sample-weight equivalence audit

The four expected failures remain instances of
`check_sample_weight_equivalence_on_dense_data`. The maintainer
reproduced the official check against scikit-learn 1.7.2:
the conventional `RandomForestClassifier(bootstrap=True)` failed
with 43 of 45 probability entries differing (maximum absolute
difference 0.27), while `bootstrap=False` passed. A separate local
check against scikit-learn 1.8.0 reproduced the same pass/fail pattern.

To distinguish bootstrap effects from MSU selection, a further local
experiment compared training with integer weights against physical
row repetition/removal. The input was generated with
`numpy.random.RandomState(42)`: 15 rows, 30 numerical features, three
possible class labels, and integer weights from 0 to 4, drawn in that
order. We used the same original observations for evaluation and
did not shuffle the weighted input. The three weight vectors were
the positive-weight indicator, the original weights plus one, and
the original weights, respectively. Scikit-learn estimators used
`random_state=0`; RFMSU tree adapters used `seed=3417`.

| Classifier | Zero weights | Positive integer weights | Combined weights |
|---|---:|---:|---:|
| Scikit-learn DecisionTree | 0 | 0 | 0 |
| Scikit-learn RandomForest | 0.08 | 0.34 | 0.30 |
| Scikit-learn RandomForest without bootstrap | 0 | 0 | 0 |
| RFMSU TreeClassifier | 0 | 0 | 0 |
| RFMSU TreeClassifierMSU, local discretization | 1.0 | 0.95454545 | 1.0 |
| RFMSU TreeClassifierMSU, global discretization | 1.0 | 0.83333333 | 1.0 |

Entries are maximum absolute differences between predicted class
probabilities, not accuracy differences or statistical equivalence tests.

The forest results are consistent with changes in the bootstrap
population and weight representation. The standalone MSU tree does
not bootstrap: its unweighted empirical MSU frequencies and
weight-independent supervised discretization are separate limitations.
These experiments do not establish mathematical or statistical
equivalence beyond the tested cases.

Scikit-learn's [issue #16298](https://github.com/scikit-learn/scikit-learn/issues/16298)
discusses testing sample-weight equivalence for stochastic estimators.
In scikit-learn 1.9, [PR #31529](https://github.com/scikit-learn/scikit-learn/pull/31529)
changed forest sampling to use observation weights as sampling
probabilities when bootstrapping. This improves the statistical
interpretation of weights; it does not imply exact agreement at
a fixed random seed. RFMSU retains its original sampling and MSU
semantics for reproducibility. A fully weight-aware MSU and
discretization procedure would require separate methodological
validation.

For the current checkout, reproduce the software and scientific tests
in a separate environment:

```bash
python -m pip install ".[test]" pytest-cov
python -m pytest tests --cov=rfmsu --cov-branch -ra
python scripts/check_sklearn.py --json estimator-checks.json
```

The [CI workflow history](https://github.com/mgarciat/rf-msu/actions/workflows/sklearn-compatibility.yml)
provides the latest status and machine-readable artifacts. The
[scientific validation report](statistical-validation.md) describes the
additional tests and coverage infrastructure.

## Historical validation: RFMSU 0.1.4.dev0

The following records document the original adapter development
candidate. Their version labels, local measurements and release
conditions describe that historical stage, not the current release
status. Use the current reproduction instructions above for the
expanded test suite.

Development candidate. Results obtained on 20 December 2026.

### 1. Official estimator API checks

The candidate wraps the original classifiers without changing the seven
implementation modules from the supplied RFMSU 0.1.3 source archive.

Two local environments were tested:

| Environment | Python | scikit-learn | NumPy |
|---|---|---|---|
| A (maintainer) | 3.10.19 | 1.7.2 | 1.26.4 |
| B (development) | 3.12.16 | 1.8.0 | 2.3.5 |

Both environments produced the same counts with the default 100 trees
for each forest:

| Model/configuration | Total | Passed | Expected failures | Unexpected failures | Skipped |
|---|---:|---:|---:|---:|---:|
| RandomForest | 61 | 60 | 1 | 0 | 0 |
| RandomForestMSU, sample | 61 | 60 | 1 | 0 | 0 |
| RandomForestMSU, weighted | 61 | 60 | 1 | 0 | 0 |
| TreeClassifier | 61 | 61 | 0 | 0 | 0 |
| TreeClassifierMSU | 61 | 60 | 1 | 0 | 0 |
| **Total per environment** | **305** | **301** | **4** | **0** | **0** |

The pass rate is 98.69% per environment. Expected failures are genuine
executed checks, not passes or skips. All four expected failures are
`check_sample_weight_equivalence_on_dense_data`:

- Forest bootstrap sampling does not guarantee exact equivalence between
  observation weights and physical repetition/removal of observations.
  The same check failed for scikit-learn's own bootstrapped random forest
  during the corresponding local comparison.
- MSU scoring uses unweighted empirical frequencies, so observation
  weights and row replication need not yield the same MSU selection.

The machine-readable [estimator-check-results.json](estimator-check-results.json)
currently in this directory records the local scikit-learn 1.8.0 run.
The maintainer's 1.7.2 report is available separately. GitHub CI produces
reports for both tested configurations as downloadable artifacts.

### 2. Software regression tests

All six test methods in `tests/test_sklearn_integration.py` passed
locally in both tested environments:

1. Cloning, unfitted state, DataFrame feature names, pickle, and refitting.
2. Exact equality of predictions/probabilities between new adapters and
   native implementations on Iris and synthetic data; both bootstrap
   modes and local/global MSU discretization; with and without
   nonuniform/zero weights. Bootstrap indices and counts are compared.
3. The native mixed-category interface remains available.
4. Threaded parallel training, OOB probabilities and score, and
   native impurity/complexity statistics.
5. Pipeline, cross-validation, and GridSearchCV.
6. Nonuniform sample weights alter predicted probabilities for all five
   tested configurations.

The maintainer's final local run in Python 3.10.19 completed six tests
in 6.821 seconds with status OK.

### 3. Cross-version algorithmic equivalence

The maintainer ran the separate `compare_rfmsu_versions.py --adapter`
program to compare the installed RFMSU 0.1.3 distribution (verified via
distribution metadata) with the 0.1.4.dev0 source. The program loaded
the alternatives in independent Python processes.

The datasets included Iris, Wine, Breast Cancer, synthetic higher-dimensional
and imbalanced data, XOR, and mixed categorical/numeric data. The experiment
varied ten configurations and two seeds (13 and 42). Configurations included
both bootstrap modes, local/global discretization, observation weights
(including zeros), parameter changes, parallel training, and majority voting.

| Comparison | Datasets | Configurations | Seeds | Exact passes | Failures |
|---|---:|---:|---:|---:|---:|
| 0.1.3 native vs 0.1.4 native | 7 | 10 | 2 | 140 | 0 |
| 0.1.3 native vs 0.1.4 scikit-learn adapter | 6 | 10 | 2 | 120 | 0 |
| **Total** | | | | **260** | **0** |

The reported maximum absolute test-probability difference was **0.0**.
The mixed textual category dataset was only used with the native API,
since the adapter requires finite numerical predictors.

This exhaustive comparison concerns **RandomForestMSU** under the tested
conditions. The six regression tests supply additional native-adapter
comparisons for the other classifiers. The script's results do not prove
mathematical equality for every possible dataset or configuration. Some
XOR configurations score 0.5 in both versions, which predates the adapter
and is not evidence of an adaptation-induced regression.

The maintainer retained the original CSV and JSON reports from this run.

### 4. GitHub Actions

The workflow was executed successfully on the `sklearn-compatibility`
branch of the original project:

- Workflow: **Scikit-learn compatibility**.
- Commit: `9b42864` (updated action versions to support Node.js 24).
- Status: Success; Python 3.10 / scikit-learn 1.7.2 and Python 3.12 /
  scikit-learn 1.8.0 jobs both completed successfully.
- Two estimator-check report artifacts were produced.
- Total wall time shown in GitHub: 3 minutes 20 seconds.

The supplied CI status confirms both jobs completed; the exact local check
counts above come from their respective local reports. For subsequent
commits consult the [workflow history](https://github.com/mgarciat/rf-msu/actions/workflows/sklearn-compatibility.yml).

To reproduce the tests after installation from the source root:

```bash
python -m pip install ".[sklearn]"
python -m unittest discover -s tests -v
python scripts/check_sklearn.py --json estimator-checks.json
```

### 5. Scope and release readiness

The tested code is the supplied 0.1.3-based candidate, not a separate
RBOOT-enhanced distribution. Test outcomes do not establish all
mathematical properties, predictive validity on every dataset, or
acceptance by scikit-learn-contrib. Remaining release gates include
source-provenance and license verification, complete documentation,
style review, and validation of the final distribution.
