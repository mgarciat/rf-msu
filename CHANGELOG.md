# Changelog

All notable changes to RFMSU will be documented in this file.

## [0.6.0]

### Changed

- The public forest aliases select Fast2 with compiled Cython kernels and OPT otherwise.
- Scientific examples explicitly select the original implementation where required.

### Added

- `RandomForestMSUBase`, `RFMSUBaseClassifier` and the adapter alias `RandomForestMSUDefault`.
- Public API regression tests and a migration guide.

### Validation

- Archived 396 fits and 324 exact comparisons across six datasets.
- Added public API checks, benchmark smoke tests and archive auditing to CI.
- Validated complete-run checkpoint recovery with identical output files.

### Compatibility

- Historical class paths and explicit optimized variant names are retained.
- Constructor parameters and individual tree names are unchanged.

## [0.5.0]

### Added

- Experimental Fast2 native and scikit-learn forest/tree variants using
  shared numeric row views, cached Fayyad–Irani cut positions and
  ordered MSU path ranks. Original Fast fallback for unsupported inputs.
- Paired Fast/Fast2 benchmark, equivalence regressions, and gallery
  example 25. Preliminary local benchmark: 15 exact pairs.
- Archived the maintainer's completed Fast2 benchmark: 39/39 exact
  comparisons across seven runs, with 48.95% lower aggregate fit time
  on four real datasets; archive audit and gallery examples 26–28.

## [0.4.0]

### Added

- Experimental separate RFMSU-OPT, RFMSU-OPT-CY and RFMSU-OPT-CY-Fast
  forests, individual trees and scikit-learn adapters.
- Optional Cython build command, source kernels and a compiled CI workflow.
- Exact paired equivalence tests and reproducible performance benchmarks
  against RFMSU-LD and the original RFMSU algorithm.
- Gallery examples 20–21 and archived high-dimensional pilot evidence.
- Archived 100-tree benchmark on two synthetic and four real datasets
  (72 fits, 54/54 exact optimized-versus-LD comparisons), with
  gallery examples 22–24 and an archive integrity/equivalence audit.

### Compatibility

- RFMSU and RFMSU-LD remain unchanged; Cython is never required for them.
- CY keeps the original entropy calculation, whereas CY-Fast additionally
  computes conditional split entropy in C. Its near-tie guard is a
  heuristic; exact equivalence is tested, not guaranteed for all inputs.

## [0.3.0]

### Added

- Experimental RFMSU-LD (RandomForestMSULD), a separate native and
  scikit-learn classifier with on-demand node-local discretization.
- TreeClassifierMSULD and TreeMSULD for individual random trees.
- Exact-equivalence tests and a paired benchmark counting discretized
  columns and measuring training time.
- Retained original RFMSU and all existing constructor parameters.
- Archived paired RFMSU/RFMSU-LD benchmark on ten small and synthetic
  cases (100 trees, three folds), with all 30 pairs matching exactly.
- Added three gallery entries reproducing the recorded predictive,
  structural, timing and discretization results without new training.
- Archived the real high-dimensional paired RFMSU/RFMSU-LD benchmark
  (four datasets, 12 exactly matching pairs); added examples 17–19.
- Documented RFMSU 0.3.0.dev0 local validation: 566 passing tests,
  110 passing subtests, and 481 passing estimator checks with seven
  expected sample-weight equivalence failures on scikit-learn 1.7.2.

## [0.2.1]

### Added

- Unit, analytical and independent-reference tests for the bivariate
  information-theoretic utilities (`rfmsu.stat_utils`).
- Automated line and branch coverage reports through GitHub Actions.
- Unit, mathematical and external-reference validation of multivariate
  statistics, discretization and all four native classifier modules.
- Coverage of both MSU bootstrap representations and an independent
  reconstruction of probability aggregation and out-of-bag estimates.
- Separate CI validation of the optional Numba discretization backend.
- Public coverage report integrated into GitHub Pages.
- Local validation with Python 3.12 and scikit-learn 1.10.0, and
  an expanded CI matrix covering scikit-learn 1.7.2, 1.8.0 and 1.10.0.
- Regression tests for unseen categorical values and all-zero sample
  weights.
- Expanded documentation of the four sample-weight equivalence
  expected failures and the independent bootstrap/MSU diagnostics.
- Added 32 regression and scientific tests for the conventional
  random forest and MSU tree, increasing the local suite to 556
  tests and statement coverage to 94.04% without classifier changes.

- Reproducible benchmarks on four real high-dimensional datasets:
  Leukemia, Ovarian, Breast Cancer (Chin), and Crohn (Burczynski).
- Comparative evaluation against scikit-learn Random Forest and
  Weka-inspired Random Forest in terms of predictive performance,
  model complexity, feature usage, and computational efficiency.
- Three additional executable Sphinx-Gallery examples, extending
  the gallery from 10 to 13 examples.
- Archived benchmark results and experimental metadata, including
  estimator parameters, environment versions, and SHA256 fingerprints.
- Scientific documentation reproducing the benchmark figures without
  repeating computationally expensive model training.

### Fixed

- Corrected the documentation of the zero-entropy convention for
  symmetrical uncertainty without changing its numerical implementation.
- Preserved class distributions at internal categorical nodes in the
  native conventional RandomForest to provide valid probability estimates
  for previously unseen categories.
- Reject all-zero sample-weight vectors in the scikit-learn adapters,
  while retaining partially zero weights and the original training
  algorithm.

## [0.2.0]

### Added

- Scikit-learn-compatible RandomForest, RandomForestMSU,
  TreeClassifier and TreeClassifierMSU estimators.
- RFMSUClassifier alias for the scikit-learn interface.
- Support for Pipeline, GridSearchCV and cross-validation.
- Support for estimator cloning and serialization.
- Optional scikit-learn dependency.
- Automated estimator compatibility checks.
- Unit and regression tests.
- Continuous integration using GitHub Actions.
- Validation with scikit-learn 1.7.2 and 1.8.0.
- API reference, compatibility guide and validation report.
- Sphinx documentation published through GitHub Pages.
- Ten executable examples using Sphinx-Gallery.
- Automated code quality validation using Ruff.
- Automated sequential and parallel reproducibility tests.
- Contribution guidelines.
- Software citation metadata.

### Changed

- Improved Python packaging and distribution metadata.
- Clarified the GPL-3.0-or-later license and acknowledgements
  of Weka-derived components.
- Updated licensing notices in current and legacy
  Python implementations.
- Updated GitHub Actions to Node.js 24-compatible versions.
- Extended the README and software documentation.

### Removed

- Obsolete RFMSU 0.1.1 wheel from the current repository tree.

### Compatibility

- The original RFMSU implementations remain available.
- Scikit-learn integration is provided through an optional
  compatibility interface.
- Validation with scikit-learn 1.7.2 includes 305 estimator
  checks: 301 passed, 4 expected failures and no unexpected failures.
- Expected failures concern sample-weight equivalence
  under bootstrap sampling or unweighted MSU selection.
