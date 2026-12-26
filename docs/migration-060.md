# Migrating from RFMSU 0.5.0 to 0.6.0

Starting with RFMSU 0.6.0, the public forest aliases `rfmsu.RandomForestMSU`
and `rfmsu.RFMSUClassifier` select Fast2 when the compiled Cython kernels
are available, and OPT otherwise. The original implementation remains
available as `RandomForestMSUBase` and `RFMSUBaseClassifier`, respectively.
Selection occurs at import time; restart Python after compiling the kernels.
Use explicit variant names for reproducible experiments. Fast2 retains its
experimental status and its internal Fast fallback for unsupported inputs.

## Public forest names

| Variant | Native (`rfmsu`) | Adapter (`rfmsu`) |
|---|---|---|
| Default | `RandomForestMSU` | `RFMSUClassifier` |
| Original (Base) | `RandomForestMSUBase` | `RFMSUBaseClassifier` |
| LD | `RandomForestMSULD` | `RFMSULDClassifier` |
| OPT | `RandomForestMSUOPT` | `RFMSUOPTClassifier` |
| CY | `RandomForestMSUOPTCY` | `RFMSUOPTCYClassifier` |
| Fast | `RandomForestMSUOPTCYFast` | `RFMSUOPTCYFastClassifier` |
| Fast2 | `RandomForestMSUOPTCYFast2` | `RFMSUOPTCYFast2Classifier` |

## Preserve the original implementation

```python
from rfmsu import RandomForestMSUBase, RFMSUBaseClassifier

native = RandomForestMSUBase(numIterations=100, random_state=42)
adapter = RFMSUBaseClassifier(numIterations=100, random_state=42)
```

The historical imports `rfmsu.random_forest_msu.RandomForestMSU` and
`rfmsu.sklearn.RandomForestMSU` still identify the original implementation.
Within `rfmsu.sklearn`, `RandomForestMSUBase` is the original adapter and
`RandomForestMSUDefault` is the automatic alias. These names are aliases,
not additional estimator classes. Individual tree names are unchanged.

## Enable Fast2

```bash
python -m pip install "rfmsu[sklearn,cython]>=0.6.0"
python -m rfmsu.build_opt_kernels
```

A C compiler and Python development headers are required. Restart Python,
then inspect the selected implementation:

```python
import rfmsu
print(rfmsu.CYTHON_AVAILABLE)
print(rfmsu.RandomForestMSU.__name__)
print(rfmsu.RFMSUClassifier.__name__)
```

Explicit CY, Fast and Fast2 variants require compiled kernels for training;
they do not automatically select OPT. For a fixed implementation without
compiled kernels, use `RandomForestMSUOPT` or `RFMSUOPTClassifier`.

## Reproducibility and saved models

Record the package and dependency versions, explicit estimator class,
parameters and random seed. Automatic aliases can resolve differently
across environments. Historical benchmark labels are retained; RFMSU in
older original-versus-LD comparisons means Base. Speedups and exact
agreement are empirical, not universal guarantees.

Existing class paths are retained for pickle and joblib compatibility.
Loading a saved original model does not convert it to Fast2. Use compatible
dependencies and only load trusted serialized files. Retraining an explicit
compiled variant requires the extension. See {doc}`validation-report` for
the scope of local validation.
