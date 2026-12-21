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
complete coverage of the input space. These new tests concern bivariate
statistical utilities and do not by themselves validate the multivariate
MSU functions, discretization algorithm or classifiers against independent
scientific references.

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
