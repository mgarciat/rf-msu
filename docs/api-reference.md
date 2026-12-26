# Python API reference — RFMSU 0.6.0

This reference documents the scikit-learn adapters, not the low-level
native tree implementation. For native internals see the
[historical technical manual](https://github.com/mgarciat/rf-msu/blob/main/manual/manual-0.1.2.pdf).
Import the
adapters from `rfmsu.sklearn` after installing the `sklearn` extra.

## Class index

| Class | Purpose |
|---|---|
| `RandomForest` | Conventional native RFMSU random forest, exposed as a scikit-learn estimator. |
| `RandomForestMSU` | Random forest with MSU-based feature selection at tree nodes. |
| `TreeClassifier` | A single random tree. |
| `TreeClassifierMSU` | A single random tree with MSU-based feature selection. |
| `RandomForestMSULD` | Experimental forest with lazy MSU discretization. |
| `TreeClassifierMSULD` | Experimental tree with lazy MSU discretization. |
| `RandomForestMSUOPT` | Experimental forest with cached marginal entropy and column-only sorting. |
| `TreeClassifierMSUOPT` | Individual optimized tree. |
| `RandomForestMSUOPTCY` | Experimental optimized forest with optional compiled kernels. |
| `TreeClassifierMSUOPTCY` | Individual optimized tree with compiled kernels. |
| `RandomForestMSUOPTCYFast` | Experimental optimized forest with compiled split entropy. |
| `TreeClassifierMSUOPTCYFast` | Individual optimized tree with compiled split entropy. |
| `RandomForestMSUOPTCYFast2` | Fast2 forest. |
| `TreeClassifierMSUOPTCYFast2` | Fast2 tree. |

Starting with RFMSU 0.6.0, the public forest aliases `rfmsu.RandomForestMSU`
and `rfmsu.RFMSUClassifier` select Fast2 when the compiled Cython kernels
are available, and OPT otherwise. The original implementation remains
available as `RandomForestMSUBase` and `RFMSUBaseClassifier`, respectively.
Selection occurs at import time; restart Python after compiling the kernels.
Use explicit variant names for reproducible experiments. Fast2 retains its
experimental status and its internal Fast fallback for unsupported inputs.

| Variant | Native (`rfmsu`) | Adapter (`rfmsu`) |
|---|---|---|
| Default | `RandomForestMSU` | `RFMSUClassifier` |
| Original (Base) | `RandomForestMSUBase` | `RFMSUBaseClassifier` |
| LD | `RandomForestMSULD` | `RFMSULDClassifier` |
| OPT | `RandomForestMSUOPT` | `RFMSUOPTClassifier` |
| CY | `RandomForestMSUOPTCY` | `RFMSUOPTCYClassifier` |
| Fast | `RandomForestMSUOPTCYFast` | `RFMSUOPTCYFastClassifier` |
| Fast2 | `RandomForestMSUOPTCYFast2` | `RFMSUOPTCYFast2Classifier` |

The historical imports `rfmsu.random_forest_msu.RandomForestMSU` and
`rfmsu.sklearn.RandomForestMSU` still identify the original implementation.
Within `rfmsu.sklearn`, `RandomForestMSUBase` is the original adapter and
`RandomForestMSUDefault` is the automatic alias. These names are aliases,
not additional estimator classes. Individual tree names are unchanged.

## Forest constructors

### `rfmsu.sklearn.RandomForest`

```python
RandomForest(
    numIterations=100, bagSizePercent=100, seed=1,
    random_state=None, majority_vote=False, calcOutOfBag=False,
    n_jobs=1, parallel_backend="loky", debug=False, minNum=1.0,
    maxDepth=0, breakTiesRandomly=False, kValue=0,
    computeAttributeImportance=False
)
```

| Parameter (type) | Default | Description |
|---|---|---|
| `numIterations` (int) | 100 | Number of trees. |
| `bagSizePercent` (int) | 100 | Bootstrap sample size as a percentage of the training size. |
| `seed` (int) | 1 | Original seed used when `random_state` is None. |
| `random_state` (int or None) | None | Overrides `seed` for forest random generation. |
| `majority_vote` (bool) | False | Use class vote fractions instead of mean tree probabilities. |
| `calcOutOfBag` (bool) | False | Compute out-of-bag estimates. |
| `n_jobs` (int) | 1 | Joblib workers for forest training. |
| `parallel_backend` (str) | loky | Supported forest backends: loky and threading. |
| `debug` (bool) | False | Enable native training/debug messages. |
| `minNum` (float) | 1.0 | Native minimum weight threshold used by tree induction. |
| `maxDepth` (int) | 0 | Maximum tree depth; 0 means no explicit depth limit. |
| `breakTiesRandomly` (bool) | False | Enable native randomized tie handling. |
| `kValue` (int) | 0 | Candidate attribute setting. 0 requests the native automatic choice. |
| `computeAttributeImportance` (bool) | False | Collect native impurity-decrease statistics. |

### `rfmsu.sklearn.RandomForestMSU`

Accepts all parameters of `RandomForest`, and the following four
additional constructor parameters:

| Parameter | Default | Description |
|---|---|---|
| `rediscretize_msu_per_node` (bool) | True | Learn MSU discretization separately at tree nodes; False reuses the supplied or prepared global representation. |
| `use_joblib_discretization` (bool) | False | Enable joblib feature-level parallelism for global discretization. |
| `discretization_n_jobs` (int) | -1 | Worker count for feature-level discretization when enabled. |
| `bootstrap_mode` (str) | sample | `sample`: physically sampled rows. `weighted`: bootstrap counts represented through observation weights. |

## Tree constructors

### `rfmsu.sklearn.TreeClassifier`

```python
TreeClassifier(
    debug=False, minNum=1.0, maxDepth=0,
    breakTiesRandomly=False, kValue=0, computeImpurityDecreasees=True,
    random_state=None, seed=3417
)
```

The tree parameters `debug`, `minNum`, `maxDepth`,
`breakTiesRandomly` and `kValue` use the corresponding native tree
semantics described above. `computeImpurityDecreasees` enables
collection of impurity statistics. The unusual spelling is retained
from the native implementation for compatibility.

**Randomness:** for the standalone trees, the original random generator
is initialized with `seed`; `random_state` is forwarded but does not
replace `seed` in the native implementation. To vary the standalone
tree's seed, set `seed` explicitly. This differs from forest behavior.

### `rfmsu.sklearn.TreeClassifierMSU`

Accepts all parameters of `TreeClassifier`, plus:

| Parameter | Default | Description |
|---|---|---|
| `rediscretize_msu_per_node` | True | Select the local or global MSU discretization approach. |
| `use_joblib_discretization` | False | Optional global feature-level discretization parallelism. |
| `discretization_n_jobs` | -1 | Discretization worker count. |

## Common estimator methods

| Method | Return value and behavior |
|---|---|
| `fit(X, y, feature_types=None, feature_names=None, sample_weight=None)` | Fits a fresh native classifier and returns the adapter itself. |
| `predict(X)` | Array of predicted class labels, with shape (n_samples,). |
| `predict_proba(X)` | Array of estimated class probabilities, shape (n_samples, n_classes), in `classes_` order. |
| `score(X, y, sample_weight=None)` | Mean classification accuracy, optionally weighted. |
| `get_params(deep=True)` | Dictionary of constructor parameters. |
| `set_params(**params)` | Updates constructor parameters and returns the estimator. |
| `distribution_for_instance(x)` | Native-style probability vector for a single numerical observation. |

### Inputs to fit

- `X`: two-dimensional, dense, finite numerical array-like of shape
  (n_samples, n_features), including compatible pandas DataFrames.
- `y`: one-dimensional classification labels of length n_samples.
- `feature_types`: optional native per-feature type labels; length n_features.
- `feature_names`: optional sequence of n_features names for native reports.
  String DataFrame column names are forwarded by default.
- `sample_weight`: None or a one-dimensional array of finite,
  non-negative weights of length n_samples. Since version 0.2.1,
  at least one weight must be positive. An all-zero vector raises `ValueError` in the
  scikit-learn adapters.

The adapters do not support sparse matrices or nonfinite features.
They do not support continuous regression targets or multioutput
classification. For mixed textual categories or the original
missing-value processing, use the native interface or preprocess the data
inside a scikit-learn pipeline with dense output.

### Additional MSU fit arguments

The two MSU adapters accept `X_msu_discrete=None`,
`rediscretize_msu_per_node=None`, `use_joblib_discretization=None`,
and `discretization_n_jobs=None` as additional fit-time arguments.
Fit-time overrides do not change constructor parameters.

`X_msu_discrete` is an optional precomputed integer-coded array
aligned with the training rows and feature columns, used in the global
discretization mode. It is advanced functionality: compute any
supervised discretization on training data only, never on a full dataset
before splitting or cross-validation.

## Learned attributes

Available after successful fit:

| Classifiers | Attribute | Description |
|---|---|---|
| All | `classes_` | Learned class labels. |
| All | `n_features_in_` | Number of input features. |
| All | `feature_names_in_` | Input names, when present and supported. |
| All | `native_estimator_` | Fitted original RFMSU classifier. |
| All | `feature_names_`, `feature_types_` | Native reporting information. |
| Forests | `estimators_` | Fitted native trees. |
| Forests | `bootstrap_indices_`, `bootstrap_counts_` | Bootstrap information. |
| Forests | `oob_score_`, `oob_decision_function_` | Out-of-bag information when calculated. |
| MSU estimators | `X_msu_discrete_`, `msu_encoding_` | Native discretization state when available. |
| Trees | `tree_`, `categorical_values_`, `impurity_decreases_` | Native tree information and optional statistics. |

Forests also provide `get_estimators()`, `getClassifiers()`,
`compute_average_impurity_decrease_per_attribute()` (requires
`computeAttributeImportance=True`), and `compute_average_metrics()`.
The tree adapters expose `num_leaves()`, `num_nodes()` and
`used_attributes()`. Access other original reporting methods through
`native_estimator_`.

The estimator methods delegate to the native classifier; the probability
estimates are not recalibrated by the adapter. See the
[compatibility guide](sklearn-compatibility.md) for exact sample-weight
equivalence limitations and the [examples](examples.md) for typical usage.


## RFMSU-LD (experimental)

RFMSU 0.3.0 adds distinct native and scikit-learn
`RandomForestMSULD` and `TreeClassifierMSULD` classes. Constructor and
fit arguments are inherited from their original MSU counterparts. The
optional top-level `RFMSULDClassifier` alias selects the scikit-learn
forest adapter; use `RFMSUBaseClassifier` for the original forest.

With `rediscretize_msu_per_node=True`, a node discretizes only the
columns in MSU trial subsets, reusing each encoded column in that node.
The original order and repetition of path attributes, Fayyad-Irani
algorithm, bootstrap, scoring, candidate search and splits are retained.
The temporary cache is not stored in fitted trees or shared with children.
Native LD nodes expose `n_msu_columns_discretized_` and
`n_msu_numeric_discretizations_` as diagnostic counters. These count
local work only, and are zero for nodes in global mode.

With `rediscretize_msu_per_node=False`, LD delegates to the original
global/precomputed discretization path. The local variant retains the
original module-level discretizer defaults, including optional Numba.
It does not correct the known exact sample-weight equivalence limitation.

Run `examples/benchmark_lazy_discretization.py --help` for controlled
comparisons. The variant targets lower training costs, particularly in
high-dimensional problems; no unconditional speedup is claimed.

## RFMSU-OPT, RFMSU-OPT-CY and RFMSU-OPT-CY-Fast (experimental)

| Native and adapter class | Description |
|---|---|
| `RandomForestMSUOPT` | LD plus marginal entropy caching and column-only sorting. |
| `RandomForestMSUOPTCY` | OPT with compiled numeric loops and joint row counting. |
| `RandomForestMSUOPTCYFast` | CY with compiled split conditional entropy and near-tie fallback. |
| `TreeClassifierMSUOPT` | Individual OPT tree. |
| `TreeClassifierMSUOPTCY` | Individual CY tree. |
| `TreeClassifierMSUOPTCYFast` | Individual CY-Fast tree. |

All variants inherit the corresponding RFMSU-LD parameters, fitting and
prediction methods. They preserve class label order and native reporting.
Use the same names in `rfmsu` (native) and `rfmsu.sklearn` (adapters).

The top-level aliases `RFMSUOPTClassifier`, `RFMSUOPTCYClassifier` and
`RFMSUOPTCYFastClassifier` select the respective forest adapters.

Both CY classifiers require a built extension for fitting; consult
`rfmsu.CYTHON_AVAILABLE` or the class attribute `cython_available`.
A saved compiled model can use the native prediction path, but the
extension is needed for renewed training. The global discretization path
uses the original MSU scoring rather than the node-local entropy cache.

See {doc}`optimized-variants` for installation, benchmarks and limitations.

## RFMSU-OPT-CY-Fast2 (experimental)

`RandomForestMSUOPTCYFast2` and `TreeClassifierMSUOPTCYFast2`
inherit the corresponding Fast API and require the same compiled
Cython extension. The new branch accelerates local, finite numeric
training; other inputs follow the original Fast path. The alias
`RFMSUOPTCYFast2Classifier` selects the scikit-learn forest adapter.
See {doc}`fast2` for implementation, limitations and the paired benchmark.
