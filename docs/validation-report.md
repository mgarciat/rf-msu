# Validation report — RFMSU 0.1.4.dev0

Development candidate. Results obtained on 20 December 2026.

## 1. Official estimator API checks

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

## 2. Software regression tests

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

## 3. Cross-version algorithmic equivalence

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

## 4. GitHub Actions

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

## 5. Scope and release readiness

The tested code is the supplied 0.1.3-based candidate, not a separate
RBOOT-enhanced distribution. Test outcomes do not establish all
mathematical properties, predictive validity on every dataset, or
acceptance by scikit-learn-contrib. Remaining release gates include
source-provenance and license verification, complete documentation,
style review, and validation of the final distribution.
