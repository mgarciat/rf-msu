# Optimized RFMSU variants (experimental)

RFMSU 0.4.0 adds three experimental classifiers without
replacing the original RFMSU or RFMSU-LD. They use the same MSU
selection criterion, bootstrap and tree prediction algorithms.

| Forest | Individual tree | Optimization |
|---|---|---|
| `RandomForestMSUOPT` | `TreeClassifierMSUOPT` | Lazy node-local discretization, cached marginal entropies, column-only sorting |
| `RandomForestMSUOPTCY` | `TreeClassifierMSUOPTCY` | OPT plus compiled split scan, weighted missing-value accumulation and joint histogram counting |
| `RandomForestMSUOPTCYFast` | `TreeClassifierMSUOPTCYFast` | CY plus native C conditional split entropy and near-tie reference retry |

The class names are identical in the native `rfmsu` namespace and
in the optional `rfmsu.sklearn` namespace. The native tree nodes
`TreeMSUOPT`, `TreeMSUOPTCY` and `TreeMSUOPTCYFast` are also public.

Starting with RFMSU 0.6.0, the public forest aliases `rfmsu.RandomForestMSU`
and `rfmsu.RFMSUClassifier` select Fast2 when the compiled Cython kernels
are available, and OPT otherwise. The original implementation remains
available as `RandomForestMSUBase` and `RFMSUBaseClassifier`, respectively.
Selection occurs at import time; restart Python after compiling the kernels.
Use explicit variant names for reproducible experiments. Fast2 retains its
experimental status and its internal Fast fallback for unsupported inputs.

See {doc}`fast2` for the later Fast2 variant.

## Implementation and numerical behavior

OPT caches H(Y) and H(X_j) for the observations at a given node;
the joint entropy is evaluated for each ordered trial subset.
Repeated path attributes continue to contribute their marginal
entropies in the reference order. Caches are neither shared between
nodes nor retained in fitted trees. Sorting and reordering only the
candidate numeric predictor avoids copying every column.

CY uses Cython typed memoryviews and compiled loops to evaluate
numeric cuts and count lexicographically sorted discrete rows.
The information gain and all MSU entropy formulas still use the
reference Python/NumPy functions. Categorical and unsupported
numeric paths use the reference implementation.

CY-Fast also calculates the conditional entropy of the numeric
branch-by-class contingency table in C. The MSU entropy and parent
entropy remain reference calculations. If the two best cut scores
are nearly tied or a score is nonfinite, the scan retries with the
reference information gain. Floating-point log and summation order
can differ: the safeguard is a heuristic, not a proof of universal
bitwise equivalence. Use CY when preserving the reference entropy
implementation is essential; use CY-Fast only with this limitation
understood.

The previously documented exact sample-weight equivalence limitation
is inherited. Neither variant changes the original bootstrap or makes
MSU selection weight-aware. With global discretization, the original
global MSU path is still used.

## Installation from PyPI or source

OPT requires no compiler or additional library. To install the
published distribution with the scikit-learn adapters:

```bash
python -m pip install "rfmsu[sklearn]>=0.4.0"
```

For the optional compiled variants, install a C compiler and Python
development headers, then build the extension inside the installed
package:

```bash
python -m pip install "rfmsu[sklearn,cython]>=0.4.0"
python -m rfmsu.build_opt_kernels
python -c "from rfmsu import CYTHON_AVAILABLE; assert CYTHON_AVAILABLE"
```

To work directly from a source checkout, use the editable installation
commands below.

```bash
python -m pip install -e ".[test]"
```

For the two Cython variants, install a C compiler and Python development
headers for your active interpreter, then:

```bash
python -m pip install -e ".[test,cython]"
python -m rfmsu.build_opt_kernels
python -c "from rfmsu import CYTHON_AVAILABLE; assert CYTHON_AVAILABLE"
```

Run the build command once for each interpreter/environment; start a
fresh Python process after compiling. If your interpreter is configured
to use an unavailable compiler, select one explicitly (for example
`CC=gcc LDSHARED="gcc -shared" python -m rfmsu.build_opt_kernels` on Linux).
A regular installation remains a pure-Python wheel containing the
`.pyx` source. The optional module is built into the selected installed
package or editable checkout. The build tool disables fast-math and
floating-point contraction. Do not commit generated `.so`, `.pyd`, C files
or compiler output. If the extension is missing or cannot be imported,
the two CY public models raise an informative error rather than silently
training OPT. The other models remain available.

## Execution

```python
from sklearn.datasets import load_iris
from rfmsu.sklearn import RandomForestMSUOPT, RandomForestMSUOPTCY
import numpy as np

X, y = load_iris(return_X_y=True)
params = dict(numIterations=10, random_state=42, n_jobs=1,
              bootstrap_mode="weighted")
opt = RandomForestMSUOPT(**params).fit(X, y)
cy = RandomForestMSUOPTCY(**params).fit(X, y)
np.testing.assert_array_equal(opt.predict_proba(X), cy.predict_proba(X))
```

The example gallery includes a direct comparison (20) and archived
performance plots (21). The latter does not require the external data
or repeat the lengthy experiment during the documentation build.

## Reproducible benchmark

The standalone runner uses the same folds, tree seeds, hyperparameters,
and observation order for all four models. It rotates fit order across
folds and performs an unmeasured warmup, with one joblib worker.
It archives fold results, configuration and a summary; the speedup is
the ratio of sums of fit times, not an arithmetic mean of fold ratios.
The structural SHA-256 fingerprint includes ordered split attributes,
thresholds, MSU paths, class distributions and branch proportions.
The comparison additionally requires equal classes, predictions,
probabilities, bootstrap samples/counts, feature importance, OOB
estimates and structural/discretization metrics. A mismatch causes a
nonzero exit code. Timing is not used as a flaky unit-test assertion.

Start with self-contained small datasets:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u examples/benchmark_optimized_variants.py \
    --dataset iris --dataset wine --dataset breast_cancer \
    --trees 3 --folds 3 --k 3 \
    --output "$HOME/rfmsu-results/opt-small/fold_results.csv"
```

For the two seeded synthetic datasets (100 x 500 and 500 x 1000)
and the supplied external Leukemia ARFF:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -u examples/benchmark_optimized_variants.py \
    --arff "$HOME/rfmsu-datasets/Leukemia.arff" \
    --trees 10 --folds 3 --k 13 --max-depth 4 \
    --output "$HOME/rfmsu-results/opt-real-synthetic/fold_results.csv"
```

The two synthetic datasets use independent Gaussian features with a
class-dependent mean shift in 10% of the columns, reproducible data
seeds 20261222 and 20261223, and balanced target classes.
No external dataset is distributed here. To benchmark the other
previously used real datasets, specify `--data-dir` and repeat
`--dataset ovarian`, `--dataset breast_cancer_chin`, or
`--dataset crohn_burczynski`. Set `--bootstrap weighted` to match
the earlier RFMSU-LD protocol, and `--max-depth 0` for unlimited depth.
Choose new result paths for repeated experiments.

## Definitive 100-tree benchmark

The {doc}`optimized-variants-100-benchmark` report archives the six
larger experiments: 54/54 exact optimized-versus-LD comparisons,
zero recorded probability difference, and a 7.07x aggregate
CY-Fast speedup on the four real datasets. Examples 22–24 reproduce
these measurements without training or requiring the external data.

## Recorded development-source results (0.4.0.dev0, 10-tree pilot)

On 23 December 2026, the benchmark was run on Python 3.12.16,
NumPy 2.3.5, scikit-learn 1.8.0, Cython 3.3.2 and GCC 14.2.0
(AMD EPYC 9V74, Linux; one model worker and single-thread environment
variables). The fit order rotated across folds; the host was a
shared execution environment. Absolute times are machine-dependent.

Settings: 10 trees, 3 stratified folds, one repetition, k=13, maximum
depth 4, sample bootstrap, local discretization and seed 42. The
raw per-fold results, summary and experiment metadata are archived
in `docs/benchmarks/optimized_variants/`.

| Dataset | LD (s) | OPT (s) | CY (s) | CY-Fast (s) | OPT speedup | CY speedup | CY-Fast speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Leukemia (72 x 7129) | 126.53 | 27.88 | 26.64 | 15.90 | 4.54x | 4.75x | 7.96x |
| Synthetic (100 x 500) | 14.94 | 10.90 | 10.14 | 6.05 | 1.37x | 1.47x | 2.47x |
| Synthetic (500 x 1000) | 65.63 | 50.30 | 39.43 | 13.47 | 1.30x | 1.66x | 4.87x |

All 27 variant-versus-LD comparisons matched exactly in all recorded
checks, including predictions, probabilities, tree structure,
bootstrap counts, importance, OOB and discretization metrics.
Maximum absolute probability difference: **0.0**.
The earlier three-tree pilot also passed all 27 paired comparisons.
No universal runtime improvement or floating-point equality claim
is made.

The compiled full pytest suite in this environment reported
641 passes, one optional skip (Numba), 637 passing subtests,
and no failures. The new focused regression and integration tests
account for 76 passes. A separate CI matrix is included to
revalidate additional supported environments.

## RFMSU 0.6.0 benchmark

The archived 0.6.0 benchmark covers six datasets, two bootstrap modes, 396 fits and 324 exact paired comparisons. Fast2 achieved a 37.89x aggregate training speedup over Base with Cython (97.36% reduction); without Cython, OPT achieved 12.43x (91.96% reduction). These are measured results for the tested configurations, not universal guarantees.

See the [benchmark report](rfmsu-060-benchmark.md).

## Automated validation

The regression tests cover mixed numerical/categorical features,
missing values, zero and fractional weights, repeated features in MSU,
constant values, near-tie cuts, ordered joint counts, native tree
structure, both bootstrap representations and local/global
discretization. The integration suite also compares each optimized
forest and tree with original RFMSU, checks scikit-learn cloning,
pipelines and serialization, and rejects missing compiled kernels.

```bash
python -m pytest -v tests/test_rfmsuopt.py tests/test_rfmsuopt_cython.py \
    tests/test_optimized_integration.py
python scripts/check_sklearn.py --json estimator-checks.json
```

Without the compiled extension, the dedicated Cython tests and dependent
integration cases report optional skips. The estimator runner lists
unavailable compiled cases separately. The independent GitHub Actions
workflow builds the extension before executing these cases with each
supported Python/scikit-learn combination. It does not interpret
unavailable cases as successful compiled tests.
