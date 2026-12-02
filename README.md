# RFMSU: Multivariate Symmetrical Uncertainty-based Random Forest

[![PyPI version](https://img.shields.io/pypi/v/rfmsu)](https://pypi.org/project/rfmsu/)
[![Total Downloads](https://static.pepy.tech/badge/rfmsu)](https://pepy.tech/projects/rfmsu)
[![Monthly Downloads](https://static.pepy.tech/badge/rfmsu/month)](https://pepy.tech/projects/rfmsu)
[![Weekly Downloads](https://static.pepy.tech/badge/rfmsu/week)](https://pepy.tech/projects/rfmsu)
[![GitHub stars](https://img.shields.io/github/stars/mgarciat/rf-msu)](https://github.com/mgarciat/rf-msu/stargazers)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.patcog.2025.111939-blue)](https://doi.org/10.1016/j.patcog.2025.111939)


## Overview

RFMSU is a Random Forest classifier based on Multivariate Symmetrical 
Uncertainty (MSU). Unlike conventional Random Forest algorithms that 
rely on univariate splitting criteria, RFMSU considers the interactions 
between candidate features and previously selected features during 
the tree induction process.

RFMSU aims to achieve a good trade-off between predictive performance 
and model complexity by building simpler models while maintaining 
high predictive power.

The algorithm is available in both Java (Weka) and Python.

## Main features

- Multivariate information-theoretic splitting criterion.
- Consideration of feature interactions during tree induction.
- Construction of simpler decision tree models.
- Applicability to high-dimensional classification problems.
- Java implementation integrated with Weka.
- Python implementation available through PyPI.
- Parallel execution in the Python implementation.

## Installation

The Python implementation can be easily installed using pip:

```bash
pip install rfmsu
```

To update to the latest version:

```bash
pip install --upgrade rfmsu
```

The package is available at:

https://pypi.org/project/rfmsu/

## Python implementation

The Python implementation and usage examples are available in the 
`python` and `python_pip` directories.

### Experimental configuration

To run RFMSU using a configuration similar to that used in the 
original paper, use the following parameters:

```python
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
    debug=False
)
```

## Java implementation (Weka)

The `code` directory contains the Java implementations of 
RFMSU and RandomTreeMSU.

Both classes must be added to the `weka/classifiers/trees` 
directory, together with the required libraries available 
in the `lib` directory.

A NetBeans project is also provided as an example of how to 
integrate and run RFMSU.

## Repository structure

| Directory | Description |
|-----------|-------------|
| `code/` | Java implementations of RFMSU and RandomTreeMSU. |
| `lib/` | Libraries required by the Java implementation. |
| `project/` | NetBeans project with a usage example. |
| `python/` | Python implementation and usage examples. |
| `python_pip/` | Python package distributed through PyPI. |

## Publication and citation

If you use RFMSU in your research, please cite the following paper:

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

## Download statistics

RFMSU download statistics are available at:

- [Pepy.tech](https://pepy.tech/projects/rfmsu)
- [PyPI Stats](https://pypistats.org/packages/rfmsu)

## Feedback and contributions

Feedback, suggestions, bug reports, and contributions are welcome.

Please use the GitHub Issues section to report problems or suggest 
improvements.
