# RFMSU-LD: paired validation on small and synthetic datasets

This report records an experiment with the **RFMSU 0.3.0.dev0** development
candidate. RFMSU-LD (`RandomForestMSULD`) is an additional classifier,
not a replacement for `RandomForestMSU`. The two share tree induction,
bootstrap and MSU computation; local discretization is performed on demand
in LD. The four external high-dimensional ARFF datasets are recorded in the
separate {doc}`real high-dimensional benchmark <lazy-discretization-real-benchmark>`. The historical RFMSU 0.2.1 validation record is unchanged.

## Experimental protocol

The ten cases use the scikit-learn bundled datasets, the binary feature
interaction generator from example 06, and the shared-signal synthetic
generator from example 08. Binary variables in the interaction datasets
are explicitly declared numeric or categorical. Both models use 100 trees,
three identical stratified folds (CV seed 42), estimator seed 1,
`kValue=0`, `minNum=1.0`, `maxDepth=0`, `bagSizePercent=100`,
`bootstrap_mode="weighted"`, `rediscretize_msu_per_node=True`,
`breakTiesRandomly=False`, `computeAttributeImportance=True` and one
worker. Fit order alternates by fold.

The recorded environment is Linux x86_64, Python 3.10.19, NumPy 1.26.4,
scikit-learn 1.7.2, with Numba 0.64.0 available. OpenMP, OpenBLAS and MKL
thread limits are all 1. The metadata preserves library versions,
source SHA256 fingerprints, and the exact benchmark runner SHA256.

## Predictive and structural equivalence

The benchmark completed all 30 paired comparisons (3,000 trees per method).
Each pair passed exact equality checks for classes, predicted labels,
class probabilities, bootstrap indices/counts, and recursively checked
tree state (attributes, split points, proportions, class distributions,
MSU subsets, impurity statistics and children). A single common metric
record per pair is therefore archived. Error bars and ± values use
sample standard deviations over the three folds, not confidence intervals.

| Dataset | Samples | Predictors | Accuracy (both) | Balanced accuracy (both) |
|---|---:|---:|---:|---:|
| Iris | 150 | 4 | 0.953 ± 0.042 | 0.953 ± 0.041 |
| Wine | 178 | 13 | 0.983 ± 0.017 | 0.985 ± 0.016 |
| Breast cancer | 569 | 30 | 0.956 ± 0.013 | 0.948 ± 0.023 |
| XOR (numeric) | 200 | 6 | 0.495 ± 0.004 | 0.500 ± 0.000 |
| XOR (categorical) | 200 | 6 | 0.990 ± 0.017 | 0.990 ± 0.017 |
| Conditional (numeric) | 400 | 7 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Conditional (categorical) | 400 | 7 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Synthetic (20) | 150 | 20 | 0.873 ± 0.050 | 0.874 ± 0.052 |
| Synthetic (100) | 150 | 100 | 0.873 ± 0.042 | 0.874 ± 0.043 |
| Synthetic (300) | 150 | 300 | 0.840 ± 0.020 | 0.841 ± 0.022 |

All recorded maximum probability differences are 0.0 and all
`trees_identical` flags are true. Numeric XOR has balanced accuracy
0.5, while categorical XOR achieves about 0.99; the LD optimization
retains rather than changes this behavior.

## Training time and discretization

Fit times are wall-clock means ± sample standard deviations in seconds.
The speedup is the ratio of total (equivalently mean) fit times.
Column counts aggregate feature-node encodings across all trees and folds;
they are not the number of unique input features or memory measurements.

| Dataset | RFMSU fit (s) | RFMSU-LD fit (s) | Speedup | RFMSU columns | LD columns | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| Iris | 1.031 ± 0.120 | 1.017 ± 0.144 | 1.01× | 4,784 | 4,081 | 14.69% |
| Wine | 5.556 ± 0.818 | 4.579 ± 0.532 | 1.21× | 26,442 | 11,828 | 55.27% |
| Breast cancer | 30.076 ± 6.781 | 24.744 ± 6.464 | 1.22× | 104,520 | 39,625 | 62.09% |
| XOR (numeric) | 0.431 ± 0.005 | 0.459 ± 0.002 | 0.94× | 1,800 | 1,800 | 0.00% |
| XOR (categorical) | 2.541 ± 0.137 | 2.409 ± 0.143 | 1.06× | 41,214 | 32,401 | 21.38% |
| Conditional (numeric) | 1.801 ± 0.019 | 1.709 ± 0.010 | 1.05× | 10,500 | 6,893 | 34.35% |
| Conditional (categorical) | 4.029 ± 0.306 | 3.553 ± 0.237 | 1.13× | 56,168 | 42,640 | 24.08% |
| Synthetic (20) | 8.638 ± 0.630 | 7.920 ± 0.495 | 1.09× | 39,000 | 20,844 | 46.55% |
| Synthetic (100) | 34.064 ± 2.325 | 28.611 ± 2.521 | 1.19× | 230,900 | 74,140 | 67.89% |
| Synthetic (300) | 90.121 ± 3.389 | 63.949 ± 2.418 | 1.41× | 804,300 | 156,463 | 80.55% |

The total measured training time falls from 534.86 to 416.85 seconds
(22.06% lower, 1.28× speedup) across these scenarios. Encoded columns fall
from 1,319,628 to 390,715 (70.39% fewer). Nine scenarios are faster.
Numeric XOR has identical column counts and slightly longer LD fit times.
For the matched synthetic 20/100/300 series, the reduction in encoded
columns increases from 46.55% to 67.89% and 80.55%; the reduction in fit
time increases from 8.31% to 16.01% and 29.04%.

These are descriptive results in one environment; they do not establish
a general performance guarantee, a memory reduction, statistical
superiority, or exact equivalence for every possible input.

## Reproduce the benchmark

From the repository root, with the development candidate and the sklearn
extra installed:

```bash
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
PYTHONPATH="$PWD/src" \
python examples/benchmark_lazy_discretization.py \
    --dataset iris --dataset wine --dataset breast_cancer \
    --dataset xor_numeric --dataset xor_categorical \
    --dataset conditional_numeric --dataset conditional_categorical \
    --dataset synthetic_20 --dataset synthetic_100 --dataset synthetic_300 \
    --output-dir /tmp/rfmsu-ld-small-100 \
    --trees 100 --folds 3
```

Use a new empty output directory. No external data files are required.
The documentation examples reproduce the archived results and do not
train the forests again.

## Archived data and generated figures

The original records are preserved with normalized LF line endings:

- {download}`Per-fold measurements <benchmarks/lazy_discretization/fold_results.csv>`
- {download}`Summary measurements <benchmarks/lazy_discretization/summary.csv>`
- {download}`Experiment metadata <benchmarks/lazy_discretization/experiment.json>`

SHA256 of the LF-normalized archive files:

```text
af2ba011de5c58e9b6f88085bde1dd2c1a8ed99a9c7698c18962bcf1e4dcbb3a  fold_results.csv
80bc5a912c929094f223651491c0059ab27bf6ad73015497390d7e5fa9ab8a94  summary.csv
52671f475a3588dad8d5ab4571c10099641de51f6d23136b88fd81b3f62554f9  experiment.json
```

- {doc}`Predictive and structural equivalence <auto_examples/14_lazy_discretization_equivalence>`
- {doc}`Training efficiency <auto_examples/15_lazy_discretization_efficiency>`
- {doc}`Effect of dimensionality <auto_examples/16_lazy_discretization_dimensionality>`
