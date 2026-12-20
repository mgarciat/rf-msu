# RFMSU 0.1.4.dev0: scikit-learn compatibility candidate

## Design

The candidate adds a separate `rfmsu.sklearn` module, based on composition.
The original implementations in `random_forest.py`, `random_forest_msu.py`,
`random_tree.py`, `random_tree_msu.py` and the information-theory and
discretization modules have not been edited.

| Native API (unchanged) | New scikit-learn API |
| --- | --- |
| `rfmsu.RandomForest` | `rfmsu.sklearn.RandomForest` |
| `rfmsu.RandomForestMSU` | `rfmsu.sklearn.RandomForestMSU` (also `rfmsu.RFMSUClassifier`) |
| `rfmsu.TreeClassifier` | `rfmsu.sklearn.TreeClassifier` |
| `rfmsu.TreeClassifierMSU` | `rfmsu.sklearn.TreeClassifierMSU` |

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
remain outside the scope of the API check suite.

## Sample weights

The check `check_sample_weight_equivalence_on_dense_data` compares a model
trained with integer weights against a model trained with physical row
repetition/removal. This is stronger than accepting sample weights or
verifying that they influence learning.

- The original bootstrapped forests do not guarantee this exact
  equivalence because weighting observations and changing the training
  population do not generally generate identical bootstrap samples.
- The MSU tree explicitly uses unweighted empirical frequencies in its MSU
  score (`random_tree_msu.py`); weights affect split distributions, not the
  MSU score itself. Repetition and removal alter those frequencies.
- The same named equivalence check also fails for scikit-learn's
  `RandomForestClassifier(bootstrap=True)` in both 1.7.2 (as observed in
  the author's notebook) and the 1.8.0 environment used for this candidate;
  it passes with `bootstrap=False`.

The test runner executes this check and records it as an expected failure
for the affected model configurations. No other check is suppressed. An
expected failure is not a passed check or a guarantee of backward/forward
compatibility.

## Installation and verification

The following commands refer to the development candidate, not an already published PyPI release. Install its wheel normally (no editable development install needed), or work in a separate environment:

```bash
python -m pip install "/path/to/rfmsu-0.1.4.dev0-py3-none-any.whl[sklearn]"
```

Or enter the source project root (extracted distribution or checked-out development branch), install it, and execute its checks:

```bash
cd rfmsu-0.1.4.dev0
python -m pip install ".[sklearn]"
python -m unittest discover -s tests -v
python scripts/check_sklearn.py --json estimator-checks.json
```

The source can also be imported directly without installing any RFMSU
distribution, after installing the dependencies independently. Restart
the Jupyter kernel if an older RFMSU module has already been imported:

```python
import sys
sys.path.insert(0, "/path/to/rfmsu-0.1.4.dev0/src")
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

The complete estimator suite has been run locally with Python 3.10.19 /
scikit-learn 1.7.2 and Python 3.12.16 / scikit-learn 1.8.0. In each
environment, 301 checks passed, four were documented expected failures,
and none were unexpected failures or skipped. The six integration tests
also passed. The Python 3.10/1.7.2 and Python 3.12/1.8.0 GitHub Actions
jobs both completed successfully on the development branch.

See the [validation report](validation-report.md) for precise scope;
[API reference](api-reference.md) for estimator parameters and methods;
and [example gallery](examples.md) for executable examples.

## Before submission to scikit-learn-contrib

- Resolve source provenance and applicable licenses, including translated
  or adapted Weka source, and include appropriate copyright notices and
  license texts. The supplied 0.1.3 distribution and candidate currently
  declare MIT in metadata; there is no standalone license file. That
  metadata is not, by itself, confirmation that MIT applies to the whole
  distribution.
- Review remaining style and documentation requirements, including PEP 8,
  and publish a navigable user guide, API reference and example gallery.
- Decide on the stable package version only after the license review and
  repeat the release checks against the final source and built distribution.
- Document the sample-weight expected failures transparently when seeking
  review. The maintainers of scikit-learn-contrib decide whether these
  documented exceptions are acceptable.
- Do not claim acceptance or membership until the project has been
  reviewed. The current development branch is available in its original
  repository; the candidate has not been published on PyPI or submitted
  to scikit-learn-contrib.

Official project criteria and procedure:
[scikit-learn-contrib workflow](https://github.com/scikit-learn-contrib/scikit-learn-contrib/blob/master/workflow.md).
