# Statistical validation and coverage

The numerical information-theoretic utilities in
`rfmsu.stat_utils` are validated at three complementary levels.
All three suites import the maintained package, not the historical standalone
module in `python/`.

| File | Purpose |
|---|---|
| `tests/test_stat_utils.py` | Unit tests: functions, data types, fixed and inferred category counts, empty inputs and degenerate distributions. |
| `tests/test_stat_utils_math.py` | Analytical and mathematical checks: exact distributions, information identities, bounds, symmetry, conditional-entropy direction, frequency scaling and invariance to observation order and category relabeling. |
| `tests/test_stat_utils_ref.py` | Independent numerical comparisons with SciPy entropy and scikit-learn mutual information and contingency tables, including unused category codes. |

## Scientific conventions

- Inputs to the categorical information measures are integer-encoded,
  nonnegative categories; missing intermediate category codes are allowed.
- Entropy and mutual information are expressed in bits. SciPy entropy is
  evaluated with base 2; scikit-learn mutual information is converted from
  nats by dividing by the natural logarithm of 2.
- Conditional entropy in the paired API means H(X given Y), while the
  row-table API computes H(Y given X) when rows correspond to X.
- Zero-total histograms and tables have entropy zero by RFMSU convention.
  Two zero-entropy variables have symmetrical uncertainty zero by convention.
- Analytical and independent reference checks use absolute tolerance
  1e-10 bits (or 1e-10 for dimensionless SU), with zero relative tolerance.
  Counts are compared exactly.
- Pseudorandom experiments use fixed seeds. Exact analytical distributions
  complement randomized tests; none relies on sampling a particular
  predictive accuracy.

SciPy and scikit-learn are installed as test dependencies so reference tests
fail on missing dependencies instead of silently skipping validation.

## Reproduction

In an isolated Python environment, from the repository root:

```bash
python -m pip install ".[test]"
python -m pytest -v tests/test_stat_utils.py \
    tests/test_stat_utils_math.py tests/test_stat_utils_ref.py \
    --cov=rfmsu --cov-branch --cov-report=
python -m coverage report --include='*/rfmsu/stat_utils.py' -m
```

For coverage of the entire maintained package:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest tests -v --cov=rfmsu --cov-branch \
    --cov-report=term-missing \
    --cov-report=xml:build/coverage/coverage.xml \
    --cov-report=html:build/coverage/html
```

This pytest suite also runs the existing unittest-compatible software
regression and reproducibility tests. The official estimator compatibility
checks remain in their separate workflow.

## Continuous integration

The statistical validation workflow uses the two previously targeted Python
and scikit-learn combinations. Each run produces JUnit, coverage XML, HTML
(full package) and environment metadata artifacts. Test failures fail CI;
no minimum coverage threshold is imposed on the entire package initially.

Coverage quantifies executed lines and branches, not mathematical proof or
complete coverage of the input space. The bivariate tests alone do not validate the multivariate MSU functions,
discretization or classifiers. The additional validation suites below
address these modules using complementary analytical and reference checks.

## Initial validation of the published 0.2.0 distribution

The new tests were run against the installed PyPI wheel
`rfmsu-0.2.0-py3-none-any.whl`, using Python 3.12.16 on Linux,
NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pytest 9.2.0 and
coverage.py 7.18.0.

| Suite | Passed |
|---|---:|
| Statistical unit tests | 39 |
| Mathematical tests | 50 |
| Independent-reference tests | 44 |
| **New statistical tests** | **133** |
| Existing regression and reproducibility tests | 9 |
| **Full pytest suite (excluding separately run estimator checks)** | **142** |

All 142 tests passed, with 31 passing subtests from the existing suite.
The focused run covered all 80 executable lines and all 12 branches in
`stat_utils.py`. The full suite covered 1,888 of 2,852 executable lines
(66.2%) and 550 of 1,080 branches (50.9%) in the maintained package.
Coverage.py's combined line/branch score was 62% (rounded).
These are measurements from this particular run, not permanent thresholds
or a claim about the official estimator checks.

A second focused run on Python 3.12.16 with scikit-learn 1.7.2,
NumPy 1.26.4 and SciPy 1.15.3 also passed all 133 statistical tests,
with 100% line and branch coverage of the module. Python 3.10 will
be checked separately by the CI matrix.


## Extended scientific validation (published 0.2.0)

The original eighteen files supplied for the six other modules were
adapted to pytest discovery and to the public package structure. Each
module has a unit, mathematical and reference-based suite:

| Module | Test files (in `tests/`) | Principal checks |
|---|---|---|
| `mstat_utils` | `test_mstat_utils.py`, `test_mstat_utils_math.py`, `test_mstat_utils_ref.py` | Joint entropy, MSU, independence, identical variables, XOR, constant features, unused codes, fast/legacy equivalence, independent tuple counts and SciPy/scikit-learn references. |
| `disc_utils` | `test_disc_utils.py`, `test_disc_utils_math.py`, `test_disc_utils_ref.py` | Count entropy, candidate-count MDL rule, known cutpoints, recursive splitting, permutation and positive affine invariance, fixed-bin assignment and optional acceleration. |
| `random_tree` | `test_random_tree.py`, `test_random_tree_math.py`, `test_random_tree_ref.py` | Numerical and categorical splits, missing values, weight conservation, information gain, probability validity, and simple reference classification tasks. |
| `random_tree_msu` | `test_random_tree_msu.py`, `test_random_tree_msu_math.py`, `test_random_tree_msu_ref.py` | Local/global discretization, externally supplied discrete matrices, MSU, splits with weights and missing values, and simple reference classification. |
| `random_forest` | `test_random_forest.py`, `test_random_forest_math.py`, `test_random_forest_ref.py` | Bootstrap counts, probability means, majority voting, OOB reconstruction, importance statistics, reproducibility and comparison with conventional scikit-learn RF. |
| `random_forest_msu` | `test_random_forest_msu.py`, `test_random_forest_msu_math.py`, `test_random_forest_msu_ref.py` | Sample/weighted bootstrap, probability aggregation, OOB reconstruction, discretization, parallel execution and seeded binomial bootstrap sanity checks. |

### Interpretation

The multivariate analytical oracle computes normalized total correlation:

```{math}
\operatorname{MSU}(Z_1,\ldots,Z_q)
=\frac{q}{q-1}
\frac{\sum_i H(Z_i)-H(Z_1,\ldots,Z_q)}{\sum_i H(Z_i)}.
```

Here the target is one of the variables. Zero denominator follows
RFMSU's zero convention. The tests include the balanced XOR value
of 0.5 and independence with zero MSU. MSU is not an isolated
measure of synergy. Numerical checks against SciPy use bits, and
scikit-learn mutual information is converted from nats to bits.

The discretization checks compare the implemented candidate-count
variant of the MDL stopping criterion with a direct calculation;
comparisons with KBinsDiscretizer concern bin assignment at fixed
boundaries, not equivalence of the two discretization algorithms.
Forest probability means and out-of-bag estimates are reconstructed
from the individual fitted trees without using the forest's own
probability alignment helper. Seeded bootstrap distribution checks
are sanity checks, not proofs of statistical correctness.

Reference classifier checks concern simple prediction tasks and
common output properties. They do not establish Java/Weka identity,
numerical equivalence with scikit-learn forests, or predictive
superiority. Exact equivalence between observation weights and repeated
rows is not claimed for RFMSU's unweighted MSU selector or bootstrap.
The official scikit-learn estimator checks are still run separately.

### Results and coverage

The following historical measurements were obtained against the
installed 0.2.0 wheel, without Numba, in two environments on Linux
(Python 3.12.16). They describe the original validation suite, not
the subsequent development checkout:

| scikit-learn | NumPy | SciPy | Passed | Expected failure | Optional skip |
|---|---|---|---:|---:|---:|
| 1.7.2 | 1.26.4 | 1.15.3 | 520 | 1 | 1 |
| 1.8.0 | 2.3.5 | 1.17.0 | 520 | 1 | 1 |

Each run also reported 31 passing subtests. Of 522 collected tests,
142 were from the previous statistical and regression suite and 380
from the extended validation. There were no unexpected failures.

Both runs produced the following line and branch coverage with
coverage.py 7.18.0. These measurements exclude the separate
official estimator checks and the optional Numba execution.

| Module | Lines | Branches |
|---|---:|---:|
| `stat_utils.py` | 100.0% | 100.0% |
| `mstat_utils.py` | 100.0% | 100.0% |
| `disc_utils.py` | 91.2% | 81.8% |
| `random_tree.py` | 96.9% | 92.2% |
| `random_tree_msu.py` | 77.7% | 72.8% |
| `random_forest.py` | 78.3% | 67.2% |
| `random_forest_msu.py` | 92.5% | 89.6% |
| `sklearn.py` | 90.0% | 80.0% |
| `__init__.py` | 75.0% | 50.0% |
| **Package total** | **86.3%** | **78.8%** |

The total is 2,461 of 2,852 executable lines and 851 of 1,080
branches. The rounded combined coverage score is 84%, compared
with 62% before the extended suites.

A separate run with Numba 0.68.1 (llvmlite 0.50.0, Python 3.12.16,
NumPy 2.3.5, scikit-learn 1.8.0) passed all 85 discretization tests.
The CI workflow runs the base coverage matrix first and then checks
the optional Numba route only in the Python 3.12 / scikit-learn 1.8.0
job. The test extra does not require Numba; it remains an optional
runtime dependency.

### Current development results

Local validation after the 0.2.0 release used Python 3.12.16,
NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.10.0, without Numba.

| Metric | Result |
|---|---:|
| Collected tests | 556 |
| Passed | 555 |
| Failed | 0 |
| Expected failures | 0 |
| Optional skip | 1 |
| Statement coverage | 94.04% (2,684 / 2,854) |
| Branch coverage | 90.94% (984 / 1,082) |
| Combined coverage | 93.19% (93% rounded) |

The previous local suite collected 524 tests (523 passed, one
optional skip), with 86.26% statement and 78.74% branch coverage.
The 32 additional tests cover weighted distributions, missing values,
numeric split boundaries, induction and stopping conditions, MSU
discretization and row alignment, depth limits, tie policies and
diagnostic output. No classifier source code was changed.

| Module | Previous statement coverage | Current statement coverage |
|---|---:|---:|
| `random_forest.py` | 78.23% | 92.21% |
| `random_tree_msu.py` | 77.68% | 94.19% |
| **Package total** | **86.26%** | **94.04%** |

The two modules have 222 fewer uncovered statements in total.
These results were measured locally on Python 3.12.16 with the
development checkout following RFMSU 0.2.0.

The previous strict expected failure for globally unseen categorical
values is resolved in the development checkout. Additional regression
tests cover that case and the rejection of all-zero sample weights by
the scikit-learn adapters.

The four sample-weight-equivalence expected failures belong to the separate
official estimator checks, not the scientific pytest suite. The expanded
CI matrix includes scikit-learn 1.10.0, while the coverage publication
baseline remains Python 3.12 / scikit-learn 1.8.0.

See the [validation report](validation-report.md) for the estimator
check counts and the sample-weight equivalence audit.

### Previously known categorical-probability limitation

The published native conventional `rfmsu.RandomForest` in 0.2.0
may return an all-zero probability vector when predicting a
categorical value not observed anywhere in training. The original
strict expected-failure test
(`test_globally_unseen_category_has_normalized_probabilities`)
documented this behavior.

The development checkout corrects the fallback by preserving the
class distribution at internal categorical nodes. The regression test
now checks normalized probabilities in ordinary passing cases,
including probability averaging and majority voting. The fix does
not change the MSU criterion or the bootstrap algorithm.

This correction is separate from the four documented exact
sample-weight-equivalence expected failures in the official estimator
checks and is not included in the published 0.2.0 wheel.

## Live coverage reports

The latest successfully published coverage report for the main branch
is available online:

- [Interactive HTML coverage report](https://mgarciat.github.io/rf-msu/coverage/)
- [Machine-readable coverage summary](https://mgarciat.github.io/rf-msu/coverage/summary.json)

The published report corresponds to Python 3.12 and scikit-learn 1.8.0.
The README coverage badge reports statement coverage.
