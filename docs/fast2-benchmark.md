# Fast2 — completed paired benchmark

This report archives the maintainer's RFMSU 0.5.0.dev0 measurements
reported on 25 December 2026. Fast2 is a separate classifier: see
{doc}`fast2` for the four optimizations, API, supported numeric route
and fallback. These measurements are distinct from the initial local
development pilot in that guide (different software environment).

## Experimental design

Fast (RandomForestMSUOPTCYFast) and Fast2 (RandomForestMSUOPTCYFast2)
are fitted on identical training subsets and evaluated on identical
held-out subsets within each pair. The runner compares the finite
float64 data representation for both classifiers, uses local MSU
discretization, one model worker, impurity importance and OOB
evaluation, rotates fit order and performs an unmeasured warmup.

| Protocol | Datasets | Trees | Folds | Bootstrap | Depth | Seed |
|---|---|---:|---:|---|---:|---:|
| Pilot | Iris, Wine, Breast Cancer, two synthetic | 3 | 3 | sample | 4 | 42 |
| Synthetic | 100 x 500 and 500 x 1,000 | 100 | 3 | sample | 4 | 42 |
| Synthetic | 100 x 500 and 500 x 1,000 | 100 | 3 | weighted | unlimited | 1 |
| Real | Four datasets below | 100 | 3 | weighted | unlimited | 1 |

The seed is used for both stratified CV and the estimator in each run.
The pilot and synthetic runs use k=min(13, p); the synthetic data
generation seeds are 20261222 and 20261223.
The real-data protocol uses the following explicitly set k values.

| Dataset | Observations | Predictors | k |
|---|---:|---:|---:|
| Leukemia | 72 | 7,129 | 13 |
| Ovarian | 253 | 15,154 | 14 |
| Breast Cancer Chin | 118 | 22,215 | 15 |
| Crohn Burczynski | 127 | 22,283 | 15 |

All seven supplied experiment metadata files record Python 3.10.19
(conda-forge), NumPy 1.26.4, scikit-learn 1.7.2, Linux x86_64,
available compiled Cython kernels and OMP, OpenBLAS and MKL
thread limits of one. The CPU model, exact source commit and Cython
version were not recorded. Neither private external ARFF datasets
nor fitted estimators are redistributed.

## Training efficiency

Total fit times are sums across the three folds. Each speedup is
the ratio of totals (Fast divided by Fast2), and the reduction
equals one minus Fast2 time divided by Fast time. No fold is pooled
across distinct protocols for a dataset-specific comparison.

### Small and synthetic data

| Dataset and configuration | Fast (s) | Fast2 (s) | Speedup |
|---|---:|---:|---:|
| Iris (3 trees) | 0.0594 | 0.0488 | 1.22x |
| Wine (3 trees) | 0.2329 | 0.1928 | 1.21x |
| Breast Cancer Wisconsin (3 trees) | 0.4060 | 0.3423 | 1.19x |
| Synthetic 100 (3 trees) | 0.6955 | 0.5124 | 1.36x |
| Synthetic 500 (3 trees) | 0.9499 | 0.5568 | 1.71x |
| Synthetic 100 (100 trees, sample) | 35.30 | 23.91 | 1.48x |
| Synthetic 500 (100 trees, sample) | 85.64 | 59.74 | 1.43x |
| Synthetic 100 (100 trees, weighted) | 37.84 | 28.54 | 1.33x |
| Synthetic 500 (100 trees, weighted) | 245.46 | 149.99 | 1.64x |

### Real high-dimensional data (100 trees)

| Dataset | Fast (s) | Fast2 (s) | Speedup | Time reduction |
|---|---:|---:|---:|---:|
| Leukemia | 191.70 | 105.87 | 1.81x | 44.77% |
| Ovarian | 878.38 | 528.22 | 1.66x | 39.86% |
| Breast Cancer Chin | 1,082.34 | 530.19 | 2.04x | 51.01% |
| Crohn Burczynski | 1,241.22 | 568.27 | 2.18x | 54.22% |
| **Aggregate** | **3,393.64** | **1,732.55** | **1.96x** | **48.95%** |

The real-data experiment saved 1,661.09 seconds (27.68 minutes).
Fast2 was faster in every recorded pair in the seven runs. These are
descriptive single-repetition timings, not confidence intervals,
speed guarantees, or a controlled estimate of the causal effect
of dimensionality. The smallest timing differences may be sensitive
to system noise.

## Predictive and structural equivalence

| Protocol | Pairs | Exact | Fast2 numeric route | Max probability difference |
|---|---:|---:|---:|---:|
| 3-tree pilot | 15 | 15 | 15 | 0.0 |
| Synthetic 100-tree, sample | 6 | 6 | 6 | 0.0 |
| Synthetic 100-tree, weighted | 6 | 6 | 6 | 0.0 |
| Real 100-tree, weighted | 12 | 12 | 12 | 0.0 |
| **Total** | **39** | **39** | **39** | **0.0** |

Every pair has matching stored tree fingerprints and true recorded
flags for structure, predictions, probabilities, classes, bootstrap
state, feature importance, OOB outcomes and model metrics. All
per-fold recorded accuracy and balanced accuracy values agree.

| Real dataset | Shared mean accuracy | Shared mean balanced accuracy |
|---|---:|---:|
| Leukemia | 0.9444 | 0.9213 |
| Ovarian | 0.9685 | 0.9589 |
| Breast Cancer Chin | 0.8812 | 0.8462 |
| Crohn Burczynski | 0.7796 | 0.6909 |

The archive audit checks the recorded flags, fingerprints and numerical
summaries. It does not recompute the fitted estimators or reconstruct
unrecorded probability arrays. Exact agreement is an empirical result
for these inputs and parameters, not a proof of universal equivalence.

## Historical evolution of RFMSU

The four external dataset SHA-256 digests match those in the archived
RFMSU-LD and optimized-variant experiments. However, the experiments
were run independently, on different RFMSU development versions.
The LD experiment used a different CV seed; the 0.4.0.dev0 optimized
variant experiment recorded NumPy 2.2.6, whereas this study records
NumPy 1.26.4. The baseline Fast timing is also different between the
latter two studies. Consequently, compare models **within** the
experiment in which they were fitted.

| Experiment | Model | Speedup vs. that experiment's baseline |
|---|---|---:|
| {doc}`RFMSU-LD <lazy-discretization-real-benchmark>` | RFMSU | 1.00x |
| RFMSU-LD | LD | 2.12x |
| {doc}`Optimized variants <optimized-variants-100-benchmark>` | LD | 1.00x |
| Optimized variants | OPT | 4.43x |
| Optimized variants | CY | 5.02x |
| Optimized variants | Fast | 7.07x |
| Fast2 | Fast | 1.00x |
| Fast2 | Fast2 | 1.96x |

Each ratio uses the sum of all 12 real-data fold times of that
experiment. The three panels of example 28 reset the baseline
to 1.00x. Multiplying these ratios would not constitute a measured
cumulative speedup, and no six-model head-to-head claim is made.

## Archive and verification

- {download}`Per-fold measurements <benchmarks/fast2_maintainer/fold_results.csv>`
- {download}`Summary per dataset and protocol <benchmarks/fast2_maintainer/summary.csv>`
- {download}`Experiment metadata and hashes <benchmarks/fast2_maintainer/experiment.json>`

The seven supplied runs are combined with a run identifier; all CSV
record values are preserved. Personal absolute paths in metadata are
replaced by placeholders. Original input-file hashes, dataset digests
and aggregate CSV hashes are recorded.

Run the standard-library-only audit from the repository root:

```bash
python scripts/check_fast2_benchmark_archive.py
```

It verifies checksums, completeness (78 fits, 39 paired comparisons,
13 dataset-run summaries), protocol and recorded equivalence.
The compiled CI workflow runs the audit before building kernels.
Examples 26–28 reproduce this evidence without fitting any classifier,
requiring an external dataset, or compiling the Cython extension.
For an independent new measurement, use the commands in {doc}`fast2`
with a fresh output directory.
