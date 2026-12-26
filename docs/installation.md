# Installation

## Requirements

- Python 3.10 or later.
- NumPy.
- pandas.
- joblib.

Scikit-learn 1.7.2 or later is required for the optional
scikit-learn compatibility interface.

## Installation from source

To install the source checkout with scikit-learn support:

```bash
git clone https://github.com/mgarciat/rf-msu.git
cd rf-msu
python -m pip install ".[sklearn]"
```

## Native implementation

The original RFMSU implementation can be installed from
the source repository without the optional scikit-learn
dependency:

```bash
python -m pip install .
```

## Quick start

```python
from sklearn.datasets import load_iris
from rfmsu import RFMSUClassifier

X, y = load_iris(return_X_y=True)

classifier = RFMSUClassifier(
    numIterations=100,
    random_state=42,
    n_jobs=1,
)

classifier.fit(X, y)

predictions = classifier.predict(X)
```

To use experimental local lazy MSU discretization instead, import
`RFMSULDClassifier` from `rfmsu`.

Starting with RFMSU 0.6.0, the public forest aliases `rfmsu.RandomForestMSU`
and `rfmsu.RFMSUClassifier` select Fast2 when the compiled Cython kernels
are available, and OPT otherwise. The original implementation remains
available as `RandomForestMSUBase` and `RFMSUBaseClassifier`, respectively.
Selection occurs at import time; restart Python after compiling the kernels.
Use explicit variant names for reproducible experiments. Fast2 retains its
experimental status and its internal Fast fallback for unsupported inputs.

## PyPI installation

Install the published RFMSU Python distribution with scikit-learn support:

```bash
python -m pip install "rfmsu[sklearn]>=0.6.0"
```


## Optional compiled RFMSU optimizations

Install and build the optional kernels in the active environment:

```bash
python -m pip install "rfmsu[sklearn,cython]>=0.6.0"
python -m rfmsu.build_opt_kernels
python -c "from rfmsu import CYTHON_AVAILABLE; assert CYTHON_AVAILABLE"
```

Install a C compiler and matching Python development headers first.
The package includes the Cython kernel source, not a precompiled
platform-specific extension. Build it once in the active environment,
then start a fresh Python process. From a source checkout, use
`python -m pip install ".[sklearn,cython]"` before the build command.
No compiler is needed for the native RFMSU, LD or OPT variants.
See {doc}`optimized-variants` for the full guide.
