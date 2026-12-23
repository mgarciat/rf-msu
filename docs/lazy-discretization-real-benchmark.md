# RFMSU-LD: paired validation on real high-dimensional datasets

This report records the **RFMSU 0.3.0.dev0** benchmark on four external
numerical ARFF datasets. RFMSU-LD is an additional classifier, not a replacement
for RFMSU. The small and synthetic results are recorded separately in the
{doc}`small and synthetic benchmark <lazy-discretization-benchmark>`.

## Protocol

Both variants use 100 trees, three identical stratified folds (CV seed 42),
estimator seed 1, automatic candidate features (`kValue=0`),
`minNum=1.0`, `maxDepth=0`, `bagSizePercent=100`,
`bootstrap_mode="weighted"`, `rediscretize_msu_per_node=True`,
`breakTiesRandomly=False`, `computeAttributeImportance=True` and one worker.
The script warms the numerical backend and alternates the model fit order
by fold. All input variables are explicitly declared numerical.

The recorded environment was Linux x86_64, Python 3.10.19, NumPy 1.26.4,
scikit-learn 1.7.2, pandas 2.1.4, SciPy 1.15.2 and Numba 0.64.0 available.
OpenMP, OpenBLAS and MKL thread limits were all 1. The source module,
benchmark runner and dataset SHA256 fingerprints in the metadata were
verified against the archived source and input files. The two RFMSU-LD
benchmarks share the recorded software environment and source fingerprints.

| Dataset | Samples | Predictors | Candidate features |
|---|---:|---:|---:|
| Leukemia | 72 | 7,129 | 13 |
| Ovarian | 253 | 15,154 | 14 |
| Breast cancer Chin | 118 | 22,215 | 15 |
| Crohn Burczynski | 127 | 22,283 | 15 |

## Predictive and structural equivalence

All 12 pairs completed the exact comparison (1,200 trees per variant).
The script checks class labels, predictions, class probabilities,
bootstrap indices and counts, and recursive tree state including split
attributes, split points, proportions, class distributions, MSU subsets,
impurity statistics and children. All recorded maximum probability
differences are zero and all tree-equivalence flags are true.

The predictive and structural statistics are shared, not independent
estimates for two algorithms. Values after ± are sample standard
deviations across three folds.

| Dataset | Accuracy (both) | Balanced accuracy (both) |
|---|---:|---:|
| Leukemia | 0.972 ± 0.024 | 0.958 ± 0.036 |
| Ovarian | 0.957 ± 0.018 | 0.942 ± 0.024 |
| Breast cancer Chin | 0.865 ± 0.056 | 0.826 ± 0.082 |
| Crohn Burczynski | 0.803 ± 0.067 | 0.727 ± 0.080 |

| Dataset | Nodes/tree | Leaves/tree | Distinct features/tree | Depth | Distinct features/forest |
|---|---:|---:|---:|---:|---:|
| Leukemia | 8.97 ± 0.31 | 4.98 ± 0.16 | 3.98 ± 0.16 | 3.39 ± 0.10 | 346.67 ± 13.87 |
| Ovarian | 22.71 ± 0.85 | 11.85 ± 0.43 | 10.85 ± 0.43 | 6.03 ± 0.25 | 961.67 ± 35.80 |
| Breast cancer Chin | 14.77 ± 0.65 | 7.88 ± 0.33 | 6.88 ± 0.33 | 4.93 ± 0.21 | 656.67 ± 26.76 |
| Crohn Burczynski | 23.88 ± 0.93 | 12.44 ± 0.47 | 11.44 ± 0.47 | 5.88 ± 0.12 | 1084.67 ± 45.00 |

## Training time and encoded columns

Fit times are wall-clock means and sample standard deviations in seconds.
The time ratio is original RFMSU divided by RFMSU-LD, computed using
the totals over folds. Counts aggregate feature-node encodings, not
unique input features or memory measurements.

| Dataset | RFMSU fit (s) | RFMSU-LD fit (s) | Speedup | Time reduction |
|---|---:|---:|---:|---:|
| Leukemia | 657.51 ± 16.22 | 296.24 ± 45.62 | 2.22× | 54.95% |
| Ovarian | 4203.79 ± 413.26 | 1765.83 ± 439.55 | 2.38× | 57.99% |
| Breast cancer Chin | 4486.60 ± 592.48 | 2534.49 ± 339.85 | 1.77× | 43.51% |
| Crohn Burczynski | 5505.38 ± 229.26 | 2410.27 ± 148.26 | 2.28× | 56.22% |

| Dataset | RFMSU columns | RFMSU-LD columns | Reduction |
|---|---:|---:|---:|
| Leukemia | 8,989,669 | 517,899 | 94.24% |
| Ovarian | 50,250,664 | 1,312,396 | 97.39% |
| Breast cancer Chin | 47,851,110 | 2,190,831 | 95.42% |
| Crohn Burczynski | 78,837,254 | 2,653,034 | 96.63% |

Across all four datasets, total RFMSU fit time was 44,559.83 s
(12.38 h) versus 21,020.50 s (5.84 h) for LD: a **2.12× speedup**
and **52.83% less fit time**. The aggregate encoded column counts
were 185,928,697 versus 6,674,160 (**96.41% fewer**). Every paired
fold was faster for LD. The measured fold-level ratios range from
approximately 1.68× to 2.91×.

The three matched synthetic problems in Example 16 isolate an increase
in noise dimensionality at constant sample size and signal. The four
real problems differ in sample size, class distributions and split
paths; their reductions cannot be attributed solely to dimensionality.
The experiment includes counting instrumentation. It does not show
a universal speedup, quantify memory savings, or establish exact
equivalence for every possible input. No claim of statistical
superiority is made from the three descriptive folds.

## Reproduction

The external ARFF files are not included in the repository. Supply
the corresponding files (filenames and SHA256 hashes in the metadata).
From the repository root, use a new empty output directory:

```bash
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
PYTHONPATH="$PWD/src" \
python examples/benchmark_lazy_discretization.py \
    --data-dir /path/to/ARFF_files \
    --output-dir /tmp/rfmsu-ld-real-100 \
    --dataset leukemia --dataset ovarian \
    --dataset breast_cancer_chin --dataset crohn_burczynski \
    --trees 100 --folds 3
```

The recorded fit times alone sum to over 18 hours for both variants.
The documentation examples use archived data; they do not train models.

## Archived data and generated figures

The original records are preserved with normalized LF line endings:

- {download}`Per-fold measurements <benchmarks/lazy_discretization_real/fold_results.csv>`
- {download}`Summary measurements <benchmarks/lazy_discretization_real/summary.csv>`
- {download}`Experiment metadata <benchmarks/lazy_discretization_real/experiment.json>`

SHA256 of the LF-normalized archive files:

```text
832c4c6dc62de375ec513f8b1808e62ee16680a2d24b803f04367d3b4e99a3b4  fold_results.csv
0fe4a2a476b2fa6fd8c012894a56be4eef43175c5c84ee3d64838c84f84c4e38  summary.csv
b13997d43893c0e0b4716f4fbf962c65b462fdeb7011563767711b81f36d6750  experiment.json

```

- {doc}`Predictive and structural equivalence <auto_examples/17_lazy_real_equivalence>`
- {doc}`Computational efficiency <auto_examples/18_lazy_real_efficiency>`
- {doc}`Synthetic and real datasets <auto_examples/19_lazy_synthetic_real_comparison>`
