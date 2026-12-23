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
`RFMSULDClassifier` from `rfmsu`. The original alias remains unchanged.

## PyPI installation

Install the published RFMSU Python distribution with scikit-learn support:

```bash
python -m pip install "rfmsu[sklearn]>=0.3.0"
```

