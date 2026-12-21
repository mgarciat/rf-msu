# Contributing to RFMSU

Bug reports and improvement suggestions can be submitted via
[GitHub Issues](https://github.com/mgarciat/rf-msu/issues). Include the
RFMSU, Python, NumPy and scikit-learn versions, the classifier and its
parameters, and a minimal reproducible example.

## Development

The maintained Python package lives under `src/rfmsu/`. Make changes
in a separate branch, leaving the historical standalone Python and Java
implementations unchanged unless the change explicitly targets them.

```bash
python -m pip install ".[test]"
python -m pytest tests -v --cov=rfmsu --cov-branch --cov-report=term-missing
python scripts/check_sklearn.py --json estimator-checks.json
```

The CI workflow runs these checks on Python 3.10 / scikit-learn 1.7.2
and Python 3.12 / scikit-learn 1.8.0.

- Keep constructor parameters stable and avoid modifying them during fit.
- Include a reproducible test for bug fixes or new behavior.
- Do not silently add an expected failure. Explain any unavoidable
  incompatibility, and differentiate failures from skipped tests.
- Preserve the original native interface when changing the adapter.
- Document changed parameters and update the example gallery.
- Follow PEP 8 for new code; the native historical code has not been
  comprehensively reformatted or audited for PEP 8 compliance.
- Attribute third-party code and do not assume permission to relicense
  it. Licensing and source provenance are under review for this candidate.

See the [compatibility guide](docs/sklearn-compatibility.md) and
[validation report](docs/validation-report.md).

For the analytical and independent-reference tests, see the
[statistical validation guide](docs/statistical-validation.md).
