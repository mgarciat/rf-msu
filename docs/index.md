# RFMSU Documentation

**Random Forest based on Multivariate Symmetrical Uncertainty**

RFMSU is a machine learning library for classification
that incorporates multivariate feature interactions
during decision tree induction.

Starting with RFMSU 0.6.0, the public forest aliases `rfmsu.RandomForestMSU`
and `rfmsu.RFMSUClassifier` select Fast2 when the compiled Cython kernels
are available, and OPT otherwise. The original implementation remains
available as `RandomForestMSUBase` and `RFMSUBaseClassifier`, respectively.
Selection occurs at import time; restart Python after compiling the kernels.
Use explicit variant names for reproducible experiments. Fast2 retains its
experimental status and its internal Fast fallback for unsupported inputs.

## Main features

- Multivariate information-theoretic splitting criterion.
- Random Tree and Random Forest classifiers.
- MSU-based Random Tree and Random Forest classifiers.
- Parallel execution.
- Configurable discretization and bootstrap strategies.
- Scikit-learn compatibility.

```{toctree}
:maxdepth: 2
:caption: User Guide

installation
migration-060
sklearn-compatibility
examples
```

```{toctree}
:maxdepth: 2
:caption: Reference

api-reference
validation-report
rfmsu-060-benchmark
statistical-validation
```

## Scientific reference

García-Torres, M., Saucedo, F., Divina, F.,
and Gómez-Guerrero, S. (2026).

RFMSU: A multivariate symmetrical uncertainty-based random forest.
*Pattern Recognition*, 169, 111939.

[Scientific article](https://doi.org/10.1016/j.patcog.2025.111939)

## Resources

- [GitHub repository](https://github.com/mgarciat/rf-msu)
- [PyPI package](https://pypi.org/project/rfmsu/)
- [Issue tracker](https://github.com/mgarciat/rf-msu/issues)
- [License](https://github.com/mgarciat/rf-msu/blob/main/LICENSE)
