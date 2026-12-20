# RFMSU: Multivariate Symmetrical Uncertainty-based Random Forest

[![PyPI version](https://img.shields.io/pypi/v/rfmsu)](https://pypi.org/project/rfmsu/)
[![Total Downloads](https://static.pepy.tech/badge/rfmsu)](https://pepy.tech/projects/rfmsu)
[![Monthly Downloads](https://static.pepy.tech/badge/rfmsu/month)](https://pepy.tech/projects/rfmsu)
[![Weekly Downloads](https://static.pepy.tech/badge/rfmsu/week)](https://pepy.tech/projects/rfmsu)
[![GitHub stars](https://img.shields.io/github/stars/mgarciat/rf-msu)](https://github.com/mgarciat/rf-msu/stargazers)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2025.111939-blue)](https://doi.org/10.1016/j.patcog.2025.111939)
[![Scikit-learn compatibility](https://github.com/mgarciat/rf-msu/actions/workflows/sklearn-compatibility.yml/badge.svg?branch=sklearn-compatibility)](https://github.com/mgarciat/rf-msu/actions/workflows/sklearn-compatibility.yml)

## Overview

RFMSU is a Random Forest classifier based on Multivariate Symmetrical
Uncertainty (MSU). Unlike conventional Random Forest algorithms that
rely on univariate splitting criteria, RFMSU considers the interactions
between candidate features and previously selected features during
tree induction.

RFMSU aims to achieve a good trade-off between predictive performance
and model complexity by building simpler models while maintaining
high predictive power. The algorithm is available in Java (Weka) and Python.

The Python development candidate **0.1.4.dev0** adds a scikit-learn
estimator interface while retaining the existing native API. It is not
yet a stable PyPI release.

## Main features

- Multivariate information-theoretic splitting criterion.
- Consideration of feature interactions during tree induction.
- Construction of simpler decision tree models.
- Applicability to high-dimensional classification problems.
- Local and global MSU discretization.
- Two RFMSU bootstrap representations: explicit sampling and weighting.
- Optional observation weights, out-of-bag evaluation, and parallel execution.
- Scikit-learn adapters for four classifiers, including Pipeline,
  cross-validation, and GridSearchCV support.
- Original Java/Weka implementation and native Python API retained.

## Installation

The published Python package is available from [PyPI](https://pypi.org/project/rfmsu/):

```bash
python -m pip install rfmsu
python -m pip install --upgrade rfmsu
```

To test the **development candidate** in the
`sklearn-compatibility` branch, use the repository source in a
separate environment:

```bash
git clone --branch sklearn-compatibility https://github.com/mgarciat/rf-msu.git
cd rf-msu
python -m pip install ".[sklearn]"
```

Python 3.10 or later is required. The optional `sklearn` extra requires
scikit-learn >= 1.7.2; the compatibility suite currently covers 1.7.2
and 1.8.0. Other versions are not certified by these tests.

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

The four available scikit-learn estimators are:

| Classifier | Native import | Scikit-learn import |
|-----------|---------------|---------------------|
| RandomForest | `rfmsu.RandomForest` | `rfmsu.sklearn.RandomForest` |
| RandomForestMSU | `rfmsu.RandomForestMSU` | `rfmsu.sklearn.RandomForestMSU` |
| TreeClassifier | `rfmsu.TreeClassifier` | `rfmsu.sklearn.TreeClassifier` |
| TreeClassifierMSU | `rfmsu.TreeClassifierMSU` | `rfmsu.sklearn.TreeClassifierMSU` |

`rfmsu.RFMSUClassifier` is an alias for
`rfmsu.sklearn.RandomForestMSU`. The adapters use dense, finite numerical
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
from rfmsu import RandomForestMSU

rf = RandomForestMSU(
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

- [User guide and scikit-learn compatibility](docs/sklearn-compatibility.md)
- [API reference for the four scikit-learn classifiers](docs/api-reference.md)
- [Example gallery](docs/examples.md)
- [Validation report and known limitations](docs/validation-report.md)
- [Technical manual for version 0.1.2 (Spanish and English, PDF)](manual/manual-0.1.2.pdf)
- [Contribution and development guide](CONTRIBUTING.md)

## Validation and continuous integration

The development candidate was tested with Python 3.10 / scikit-learn
1.7.2 and Python 3.12 / scikit-learn 1.8.0. In each local suite, 301
of 305 estimator checks passed; four documented expected failures
concern exact sample-weight equivalence. There were no unexpected
failures or skipped checks.

In a separate comparison against RFMSU 0.1.3, all 260 tested
RandomForestMSU configurations had exact agreement according to the
comparison script, with a maximum test-probability difference of zero.
These results do not prove equivalence for every possible input.

The GitHub Actions workflow runs the six software regression tests
and the estimator API checks in both targeted environments.

```bash
python -m unittest discover -s tests -v
python scripts/check_sklearn.py --json estimator-checks.json
```

See the [validation report](docs/validation-report.md) for scope and details.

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

RFMSU is distributed under the GNU General Public License,
version 3 or any later version (GPL-3.0-or-later).

The Python implementation includes adaptations of Weka
components and original contributions implementing
Multivariate Symmetrical Uncertainty for random tree
and random forest classification.

See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md)
for license terms and copyright acknowledgements.

[![License: GPL v3+](https://img.shields.io/badge/License-GPLv3%2B-blue.svg)](LICENSE)

## Download statistics

- [Pepy.tech](https://pepy.tech/projects/rfmsu)
- [PyPI Stats](https://pypistats.org/packages/rfmsu)

## Feedback and contributions

Feedback, suggestions, bug reports, and contributions are welcome. Use
[GitHub Issues](https://github.com/mgarciat/rf-msu/issues) to report problems or
suggest improvements. See the [contribution guide](CONTRIBUTING.md).
