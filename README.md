# RFMSU: Multivariate Symmetrical Uncertainty-based Random Forest

[![PyPI version](https://img.shields.io/pypi/v/rfmsu)](https://pypi.org/project/rfmsu/)
[![Line coverage](https://mgarciat.github.io/rf-msu/coverage/badge.svg)](https://mgarciat.github.io/rf-msu/coverage/)
[![Total Downloads](https://static.pepy.tech/badge/rfmsu)](https://pepy.tech/projects/rfmsu)
[![Monthly Downloads](https://static.pepy.tech/badge/rfmsu/month)](https://pepy.tech/projects/rfmsu)
[![Weekly Downloads](https://static.pepy.tech/badge/rfmsu/week)](https://pepy.tech/projects/rfmsu)
[![GitHub stars](https://img.shields.io/github/stars/mgarciat/rf-msu)](https://github.com/mgarciat/rf-msu/stargazers)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2025.111939-blue)](https://doi.org/10.1016/j.patcog.2025.111939)
[![Scikit-learn compatibility](https://github.com/mgarciat/rf-msu/actions/workflows/sklearn-compatibility.yml/badge.svg?branch=main)](https://github.com/mgarciat/rf-msu/actions/workflows/sklearn-compatibility.yml)

## Overview

RFMSU is a Random Forest classifier based on Multivariate Symmetrical
Uncertainty (MSU). Unlike conventional Random Forest algorithms that
rely on univariate splitting criteria, RFMSU considers the interactions
between candidate features and previously selected features during
tree induction.

RFMSU aims to achieve a good trade-off between predictive performance
and model complexity by building simpler models while maintaining
high predictive power. The algorithm is available in Java (Weka) and Python.

RFMSU 0.2.0 introduced a scikit-learn-compatible estimator
interface while retaining the original native Python API.

RFMSU **0.2.1** extends scientific validation, automated code coverage,
documentation and estimator compatibility. It also introduces
comparative benchmarks on four real high-dimensional datasets
and fixes two edge cases while preserving the original MSU algorithm.

## Automatic RFMSU implementation (0.6.0)

Starting with RFMSU 0.6.0, the public forest aliases `rfmsu.RandomForestMSU`
and `rfmsu.RFMSUClassifier` select Fast2 when the compiled Cython kernels
are available, and OPT otherwise. The original implementation remains
available as `RandomForestMSUBase` and `RFMSUBaseClassifier`, respectively.
Selection occurs at import time; restart Python after compiling the kernels.
Use explicit variant names for reproducible experiments. Fast2 retains its
experimental status and its internal Fast fallback for unsupported inputs.

See the [migration guide](docs/migration-060.md).

The archived 0.6.0 benchmark covers six datasets, two bootstrap modes, 396 fits and 324 exact paired comparisons. Fast2 achieved a 37.89x aggregate training speedup over Base with Cython (97.36% reduction); without Cython, OPT achieved 12.43x (91.96% reduction). These are measured results for the tested configurations, not universal guarantees.

See the [0.6.0 benchmark report](docs/rfmsu-060-benchmark.md).

## Experimental RFMSU-LD (0.3.0)

RFMSU 0.3.0 adds a separate experimental classifier,
`RandomForestMSULD`, using lazy (on-demand) local MSU discretization.
The original RFMSU classifier and the 0.2.1 validation record are retained.

```python
from rfmsu.sklearn import RandomForestMSULD

model = RandomForestMSULD(
    numIterations=100, seed=1, bootstrap_mode="weighted",
    rediscretize_msu_per_node=True,
)
model.fit(X_train, y_train)
```

See the [RFMSU-LD API notes](https://mgarciat.github.io/rf-msu/api-reference.html#rfmsu-ld-experimental)
and the [paired benchmark](https://github.com/mgarciat/rf-msu/blob/main/examples/benchmark_lazy_discretization.py).
RFMSU-LD is optional; the original RFMSU remains available unchanged in its algorithm.

## Experimental optimized RFMSU variants (0.4.0)

RFMSU 0.4.0 adds three separate variants of RFMSU-LD.
The original RFMSU and RFMSU-LD classifiers are unchanged.

| Variant | Optimization |
|---|---|
| RFMSU-OPT | Node-local marginal entropy caching and column-only sorting |
| RFMSU-OPT-CY | Compiled counting and numeric split loops; original NumPy entropy |
| RFMSU-OPT-CY-Fast | Compiled split conditional entropy with near-tie reference fallback |

```python
from rfmsu.sklearn import RandomForestMSUOPT

model = RandomForestMSUOPT(numIterations=100, random_state=42, n_jobs=1)
model.fit(X_train, y_train)
```

OPT requires no new dependency. Both CY variants require the optional
compiled extension. Install the optional dependencies and build the
extension in the active Python environment:

```bash
python -m pip install "rfmsu[sklearn,cython]>=0.6.0"
python -m rfmsu.build_opt_kernels
python -c "from rfmsu import CYTHON_AVAILABLE; assert CYTHON_AVAILABLE"
```

A C compiler and Python development headers are required for that
optional build. Start a fresh Python process afterwards. The CY variants
raise an informative error if the extension is missing. They never
silently report Python fallback timings.

See the [optimized variants guide](https://mgarciat.github.io/rf-msu/optimized-variants.html) for
benchmark results, reproduction commands and numerical limitations.
The fast mode's near-tie check is a heuristic, not a proof of
bitwise equivalence on arbitrary floating-point inputs.

The [100-tree benchmark](https://mgarciat.github.io/rf-msu/optimized-variants-100-benchmark.html)
records 54/54 exact optimized-versus-LD comparisons on two synthetic
and four real datasets (three paired folds). In the four real
experiments CY-Fast reduced the total fit time from 8.12 to 1.15 hours
(7.07x aggregate speedup; 85.85% reduction). The archived comparisons
record zero maximum probability difference; timings are
environment-dependent.

## Experimental Fast2 (0.5.0)

RFMSU 0.5.0 introduces a separate
`RandomForestMSUOPTCYFast2` and corresponding tree classifier. Fast2
uses indexed finite-numeric training data, faster Fayyad–Irani,
and cached ordered MSU path ranks, with Fast fallback for unsupported
inputs. All previously available classifiers are retained. See the
[Fast2 development guide](docs/fast2.md) and
[completed paired benchmark](docs/fast2-benchmark.md). The maintainer's
39/39 exact paired comparisons include a 100-tree experiment on four
real high-dimensional datasets: Fast2 reduced aggregate fit time
by 48.95% (1.96x) relative to Fast in that experiment.

## Main features

- Multivariate information-theoretic splitting criterion.
- Consideration of feature interactions during tree induction.
- Construction of simpler decision tree models.
- Applicability to high-dimensional classification problems.
- Local and global MSU discretization.
- Two RFMSU bootstrap representations: explicit sampling and weighting.
- Optional observation weights, out-of-bag evaluation, and parallel execution.
- Scikit-learn adapters for fourteen classifiers, including Pipeline,
  cross-validation, and GridSearchCV support.
- Original Java/Weka implementation and native Python API retained.

## Installation

RFMSU requires Python 3.10 or later.

### Native Python API

```bash
python -m pip install "rfmsu>=0.6.0"
```

### Scikit-learn API

```bash
python -m pip install "rfmsu[sklearn]>=0.6.0"
```

The optional `sklearn` extra requires scikit-learn >= 1.7.2.
The CI matrix includes scikit-learn 1.7.2, 1.8.0
and 1.10.0. See the validation report for the tested environments.

### Installation from source

To install RFMSU from a local checkout of the source repository:

```bash
python -m pip install ".[sklearn]"
```

To test unreleased changes, use the source checkout instead of
the published PyPI distribution.

The package is distributed through
[PyPI](https://pypi.org/project/rfmsu/).

## Quick start: scikit-learn API

The following example uses a dense numeric dataset bundled with scikit-learn:

```python
from rfmsu import RFMSUClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = RFMSUClassifier(numIterations=20, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(accuracy_score(y_test, predictions))
```

## Public classifier API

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

Conventional RandomForest and all seven individual tree classifier classes remain available in the native and scikit-learn namespaces.

The adapters use dense, finite numerical
predictors and classification targets. For textual categorical data or
the original missing-value handling, use the native interface, or apply
suitable preprocessing before using the scikit-learn interface.

## Native Python implementation

The maintained Python package is in `src/rfmsu/`.
The earlier Python files and distribution materials are retained in
`python/` and `python_pip/`.

### Experimental configuration

For a configuration similar to that used in the original paper, use the
native interface and the following parameters:

```python
from rfmsu import RandomForestMSUBase

rf = RandomForestMSUBase(
    numIterations=100,
    kValue=0,
    minNum=1.0,
    maxDepth=0,
    bagSizePercent=100,
    bootstrap_mode="weighted",
    rediscretize_msu_per_node=True,
    breakTiesRandomly=False,
    seed=1,
    n_jobs=1,
    debug=False,
)
```

Train with `rf.fit(X_train, y_train)`.
Exact Java/Python equivalence is not asserted: random-number generation
and implementation details may differ.

## Documentation and examples

- [User guide and scikit-learn compatibility](https://github.com/mgarciat/rf-msu/blob/main/docs/sklearn-compatibility.md)
- [Python API reference](https://github.com/mgarciat/rf-msu/blob/main/docs/api-reference.md)
- [Online documentation](https://mgarciat.github.io/rf-msu/)
- [Executable example gallery](https://mgarciat.github.io/rf-msu/auto_examples/index.html)
- [Validation report and known limitations](https://github.com/mgarciat/rf-msu/blob/main/docs/validation-report.md)
- [Technical manual for version 0.1.2](https://github.com/mgarciat/rf-msu/blob/main/manual/manual-0.1.2.pdf)
- [Contribution and development guide](https://github.com/mgarciat/rf-msu/blob/main/CONTRIBUTING.md)
- [Changelog](https://github.com/mgarciat/rf-msu/blob/main/CHANGELOG.md)

### Scientific example gallery

RFMSU provides twenty-eight reproducible examples:

| Example | Topic |
|---------|-------|
| 01 | Basic classification |
| 02 | Grid search and pipelines |
| 03 | Bootstrap strategies and sample weights |
| 04 | Mixed numerical and categorical data |
| 05 | Comparison with conventional random forests |
| 06 | Multivariate feature interactions |
| 07 | Model complexity |
| 08 | High-dimensional classification |
| 09 | Feature importance and feature usage |
| 10 | Parallel execution and reproducibility |
| 11 | Predictive performance on real high-dimensional datasets |
| 12 | Model complexity and feature usage on real high-dimensional datasets |
| 13 | Computational efficiency on real high-dimensional datasets |
| 14 | Predictive and structural equivalence of RFMSU and RFMSU-LD |
| 15 | Training efficiency of RFMSU-LD |
| 16 | Effect of dimensionality on lazy MSU discretization |
| 17 | Predictive and structural equivalence on real high-dimensional data |
| 18 | Computational efficiency of RFMSU-LD on real datasets |
| 19 | Lazy discretization across synthetic and real datasets |
| 20 | Using the optimized RFMSU variants and checking equivalence |
| 21 | Measured performance of the optimized variants (10-tree pilot) |
| 22 | Training efficiency on six datasets with 100 trees |
| 23 | Exact predictive and structural agreement of optimized variants |
| 24 | Aggregate training-time savings on four real datasets |
| 25 | Fast2 pilot: finite numeric training efficiency |
| 26 | Fast2 training efficiency on four real datasets |
| 27 | Exact Fast/Fast2 agreement in 39 paired comparisons |
| 28 | Historical optimization evolution across independent studies |

The examples cover both practical usage and illustrative scientific
experiments. They include automatically generated figures, execution
outputs and downloadable Jupyter notebooks in the HTML documentation.

The [RFMSU-LD paired benchmark](https://mgarciat.github.io/rf-msu/lazy-discretization-benchmark.html)
records exact predicted probabilities and checked tree state in all 30
pairs on ten small and synthetic cases. The
[real high-dimensional RFMSU-LD benchmark](https://mgarciat.github.io/rf-msu/lazy-discretization-real-benchmark.html)
adds 12 exactly matching pairs on four datasets with 7,129–22,283
predictors. In that experiment, measured total fit time was 52.83%
lower and the encoded column count was 96.41% lower. All six RFMSU-LD
gallery entries reproduce archived measurements without retraining.

## Validation and continuous integration

The GitHub Actions matrix includes:

| Python | Scikit-learn |
|--------|--------------|
| 3.10 | 1.7.2 |
| 3.12 | 1.8.0 |
| 3.12 | 1.10.0 |

RFMSU 0.2.1 estimator validation results:

| Scikit-learn | Checks | Passed | Expected failures | Unexpected failures | Skipped |
|---|---:|---:|---:|---:|---:|
| 1.7.2 | 305 | 301 | 4 | 0 | 0 |
| 1.8.0 | 305 | 301 | 4 | 0 | 0 |
| 1.10.0 | 310 | 301 | 4 | 0 | 5 |

The scikit-learn 1.7.2 and 1.10.0 results were reproduced
with the RFMSU 0.2.1 source checkout. The scikit-learn 1.8.0 row
summarizes earlier validation. The CI matrix covers all three
environments.

The four expected failures concern exact equivalence between sample
weights and repeated or removed observations under the original
bootstrap procedures or unweighted MSU selection. The five skipped
checks concern optional Array API validation. General Array API
support is not claimed.

The RFMSU 0.2.1 local scientific and software regression suite under
scikit-learn 1.10.0 collected 556 tests: 555 passed and one optional
Numba test was skipped.
Statement coverage was 94.04%, branch coverage 90.94%, and
combined coverage 93.19% (93% rounded).
See the [validation report](https://mgarciat.github.io/rf-msu/validation-report.html) for precise
scope and the [public coverage report](https://mgarciat.github.io/rf-msu/coverage/)
for the latest published CI measurements.

For the RFMSU 0.3.0.dev0 development candidate, the local Python 3.10.19 /
scikit-learn 1.7.2 run passed 566 tests and 110 subtests, with no
failures or skips. Statement coverage was 94.24% and combined
statement/branch coverage was 93% (rounded). The estimator suite
reported 481 passes and seven documented sample-weight equivalence
expected failures, with no unexpected failures or skips.
The CI matrix also checks scikit-learn 1.8.0 and 1.10.0; see the
workflow results for those configurations.

In a separate comparison against RFMSU 0.1.3, all 260 tested
RandomForestMSU configurations had exact agreement according to the
comparison script, with a maximum test-probability difference of zero.
These results do not prove equivalence for every possible input.

The continuous integration infrastructure includes:

- Unit, scientific and software integration tests with line and
  branch coverage.
- Automated estimator compatibility checks.
- Independent compiled Cython equivalence and estimator-check workflow.
- Sequential and parallel training reproducibility.
- Code quality validation using Ruff.
- Sphinx documentation builds.
- Execution of the scientific example gallery.

### Running the tests

```bash
python -m pip install ".[test]"
python -m pytest tests -ra
python scripts/check_sklearn.py --json estimator-checks.json
```

See the [validation report](https://github.com/mgarciat/rf-msu/blob/main/docs/validation-report.md)
for additional details and known limitations.

## Java implementation (Weka)

The `code` directory contains the Java implementations of
RFMSU and RandomTreeMSU. Both classes must be added to the
`weka/classifiers/trees` directory together with the required libraries
available in the `lib` directory. A NetBeans project provides an example
of how to integrate and run RFMSU.

## Repository structure

| Directory | Description |
|-----------|-------------|
| `src/rfmsu/` | Maintained Python distribution with native and scikit-learn APIs. |
| `tests/` | Software regression tests for the adapters. |
| `scripts/` | Reproducible estimator compatibility checks. |
| `examples/` | Standalone Python examples. |
| `docs/` | API reference, user guide, examples and validation evidence. |
| `.github/workflows/` | Continuous integration. |
| `code/` | Java implementations of RFMSU and RandomTreeMSU. |
| `lib/` | Libraries required by the Java implementation. |
| `project/` | NetBeans project with a usage example. |
| `python/` | Earlier standalone Python implementation and usage examples. |
| `python_pip/` | Earlier Python package distribution materials. |
| `manual/` | Historical technical manual. |

## Publication and citation

If you use RFMSU in your research, please cite:

García-Torres, M., Saucedo, F., Divina, F., & Gómez-Guerrero, S. (2026).
RFMSU: A multivariate symmetrical uncertainty-based random forest.
*Pattern Recognition*, 169, 111939.

https://doi.org/10.1016/j.patcog.2025.111939

### BibTeX

```bibtex
@article{garcia2026rfmsu,
    title   = {RFMSU: A multivariate symmetrical uncertainty-based random forest},
    author  = {García-Torres, Miguel and Saucedo, Francisco and
               Divina, Federico and Gómez-Guerrero, Santiago},
    journal = {Pattern Recognition},
    volume  = {169},
    pages   = {111939},
    year    = {2026},
    doi     = {10.1016/j.patcog.2025.111939}
}
```


## License

The maintained RFMSU Python package is distributed under the GNU
General Public License,
version 3 or any later version (GPL-3.0-or-later).

The Python implementation includes adaptations of Weka
components and original contributions implementing
Multivariate Symmetrical Uncertainty for random tree
and random forest classification.

See [LICENSE](https://github.com/mgarciat/rf-msu/blob/main/LICENSE) and [NOTICE.md](https://github.com/mgarciat/rf-msu/blob/main/NOTICE.md)
for license terms and copyright acknowledgements.

[![License: GPL v3+](https://img.shields.io/badge/License-GPLv3%2B-blue.svg)](https://github.com/mgarciat/rf-msu/blob/main/LICENSE)

## Download statistics

- [Pepy.tech](https://pepy.tech/projects/rfmsu)
- [PyPI Stats](https://pypistats.org/packages/rfmsu)

## Feedback and contributions

Feedback, suggestions, bug reports, and contributions are welcome. Use
[GitHub Issues](https://github.com/mgarciat/rf-msu/issues) to report problems or
suggest improvements. See the [contribution guide](https://github.com/mgarciat/rf-msu/blob/main/CONTRIBUTING.md).
