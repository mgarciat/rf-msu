# Local validation report, RFMSU 0.1.4.dev0

## Environment

Python 3.12.16; scikit-learn 1.8.0; NumPy 2.3.5; pandas 2.2.3;
joblib 1.5.3. Source baseline: the supplied rfmsu 0.1.3 distribution.

## Official estimator checks

Executed with the default 100 trees for the forests.

| Model/configuration | Passed | Expected failure (xfail) | Unexpected failures | Skipped |
|---|---:|---:|---:|---:|
| RandomForest | 60 | 1 | 0 | 0 |
| RandomForestMSU, sample | 60 | 1 | 0 | 0 |
| RandomForestMSU, weighted | 60 | 1 | 0 | 0 |
| TreeClassifier | 61 | 0 | 0 | 0 |
| TreeClassifierMSU | 60 | 1 | 0 | 0 |
| **Total** | **301** | **4** | **0** | **0** |

The four expected failures are all the same named test,
`check_sample_weight_equivalence_on_dense_data`, with documented causes.
The test runner executes that check. The full machine-readable output
is in `estimator-check-results.json`.

## Regression tests

All six test methods in `tests/test_sklearn_integration.py` passed:

1. Cloning, unfitted state, DataFrame feature names, pickle, and refitting.
2. Exact equality of predictions/probabilities between new adapters and native
   implementations, on Iris and a synthetic dataset. Both bootstrap modes and
   local/global MSU discretization, with and without nonuniform/zero weights,
   are included. Forest bootstrap indices and counts are also compared.
3. Native mixed-category interface remains available.
4. Threaded parallel training, OOB probabilities and score, and
   native impurity/complexity statistics.
5. Pipeline, cross-validation, and GridSearchCV.
6. Nonuniform sample weights alter the predicted probabilities, for all five
   tested configurations.

The seven original implementation modules are byte-for-byte unchanged
relative to the supplied source archive.

## Scope and limitations

These results demonstrate the tested API behavior, not all mathematical or
statistical properties of the classifier. The full suite must be rerun on
the author's Python 3.10 / scikit-learn 1.7.2 environment. The proposed GitHub
Actions workflow has not yet been executed remotely. The adaptation is based
on the uploaded 0.1.3 release, not a separate RBOOT-enhanced distribution.
