# Optimized RFMSU: 100-tree benchmark

This report archives the maintainer's completed RFMSU 0.4.0.dev0
experiment, reported on 24 December 2026. It extends the earlier
10-tree pilot in the {doc}`optimized-variants` guide; it does not
replace those measurements or rerun training during the documentation
build.

## Paired experimental design

The four models are RFMSU-LD (baseline), RFMSU-OPT, RFMSU-OPT-CY and
RFMSU-OPT-CY-Fast. They use identical data partitions, tree seeds
and hyperparameters within each fold. All experiments use 100 trees,
three stratified folds, one repetition, local MSU discretization,
OOB evaluation, and one model worker. Fit order rotates across folds;
the runner performs an unmeasured warmup.

| Dataset | Observations | Features | k | Bootstrap | Maximum depth | Seed |
|---|---:|---:|---:|---|---:|---:|
| Synthetic 100 | 100 | 500 | 13 | sample | 4 | 42 |
| Synthetic 500 | 500 | 1,000 | 13 | sample | 4 | 42 |
| Leukemia | 72 | 7,129 | 13 | weighted | unlimited | 1 |
| Ovarian | 253 | 15,154 | 14 | weighted | unlimited | 1 |
| Breast Cancer Chin | 118 | 22,215 | 15 | weighted | unlimited | 1 |
| Crohn Burczynski | 127 | 22,283 | 15 | weighted | unlimited | 1 |

Synthetic observations are generated using seeds 20261222 and
20261223, with independent Gaussian features and a class-dependent
mean shift in 10% of columns. External ARFF data are not included;
their SHA-256 digests are retained in the experiment metadata.
The synthetic and real protocols differ in more than dimensionality,
so the comparison between these groups does not isolate a causal
effect of dimensionality.

The archived environment reports Python 3.10.19 (conda-forge),
NumPy 2.2.6, scikit-learn 1.7.2, Cython 3.3.2 and Linux x86_64.
Cython kernels were available and OMP, OpenBLAS and MKL thread
environment variables were all set to 1. The specific CPU model
and exact source commit hash were not recorded. Absolute timings
depend on the execution environment.

## Training time and speedup

Fit time is summed over the three folds. Speedup is the ratio of
the baseline's total fit time to the variant's total fit time for
the same dataset. These are descriptive measurements, not
confidence intervals or timing assertions in unit tests.

| Dataset | LD (s) | OPT (s) | CY (s) | CY-Fast (s) |
|---|---:|---:|---:|---:|
| Synthetic 100 | 65.57 | 56.49 | 48.66 | 27.54 |
| Synthetic 500 | 357.70 | 228.67 | 216.29 | 79.04 |
| Leukemia | 1,609.87 | 276.78 | 239.90 | 173.62 |
| Ovarian | 8,285.43 | 2,011.43 | 1,725.07 | 1,109.33 |
| Breast Cancer Chin | 10,153.20 | 2,174.00 | 1,880.33 | 1,341.18 |
| Crohn Burczynski | 9,178.39 | 2,135.27 | 1,981.20 | 1,511.20 |

| Dataset | OPT speedup | CY speedup | CY-Fast speedup | CY-Fast time reduction |
|---|---:|---:|---:|---:|
| Synthetic 100 | 1.16x | 1.35x | 2.38x | 58.00% |
| Synthetic 500 | 1.56x | 1.65x | 4.53x | 77.90% |
| Leukemia | 5.82x | 6.71x | 9.27x | 89.22% |
| Ovarian | 4.12x | 4.80x | 7.47x | 86.61% |
| Breast Cancer Chin | 4.67x | 5.40x | 7.57x | 86.79% |
| Crohn Burczynski | 4.30x | 4.63x | 6.07x | 83.54% |

### Aggregate time on four real datasets

Total time is the sum of all 12 real-data fold times for each model.
The aggregate speedup is a ratio of sums, not a mean of ratios.

| Model | Total fit time (h) | Speedup vs. LD | Time reduction |
|---|---:|---:|---:|
| RFMSULD | 8.12 | 1.00x | 0.00% |
| RFMSUOPT | 1.83 | 4.43x | 77.43% |
| RFMSUOPTCY | 1.62 | 5.02x | 80.06% |
| RFMSUOPTCYFast | 1.15 | 7.07x | 85.85% |

CY-Fast reduced the total fit time by approximately 6.97 hours
(85.85%) relative to LD in these four real experiments.

## Predictive and structural equivalence

There are 72 fits, grouped into 18 paired folds. Each of the three
optimized models matches LD in all recorded checks in every fold:
**54 of 54 variant comparisons**, including 18 synthetic and 36
real-data comparisons. All recorded maximum absolute probability
differences are exactly 0.0.

| Dataset | Shared mean accuracy | Shared mean balanced accuracy | Exact optimized-vs-LD comparisons |
|---|---:|---:|---:|
| Synthetic 100 | 1.0000 | 1.0000 | 9/9 |
| Synthetic 500 | 1.0000 | 1.0000 | 9/9 |
| Leukemia | 0.9444 | 0.9213 | 9/9 |
| Ovarian | 0.9685 | 0.9589 | 9/9 |
| Breast Cancer Chin | 0.8812 | 0.8462 | 9/9 |
| Crohn Burczynski | 0.7796 | 0.6909 | 9/9 |

The recorded checks concern ordered tree-structure fingerprints,
predictions, class probabilities, classes, bootstrap samples/counts,
feature importance, OOB outcomes, and model/discretization metrics.
The archive contains their comparison flags and fingerprints,
not the fitted model objects or complete probability arrays.
The audit verifies the recorded evidence and summary arithmetic,
rather than independently recomputing predictions. CY-Fast uses
the near-tie reference retry described in the optimized variants
guide; these results are not a proof of universal bitwise equality.
No claim of superior predictive performance over other algorithms
is made.

## Archive and verification

- {download}`Per-fold measurements <benchmarks/optimized_variants_100/fold_results.csv>`
- {download}`Aggregated results <benchmarks/optimized_variants_100/summary.csv>`
- {download}`Experiment metadata and hashes <benchmarks/optimized_variants_100/experiment.json>`

The five original runs have been combined without changing CSV
record values. Personal absolute paths are replaced by placeholders
in the metadata; dataset hashes and original input-file hashes
are preserved.

From the repository root, the standard-library-only audit checks the
archive hashes, completeness, protocol, logged equivalence and
summary calculations without fitting any classifier:

```bash
python scripts/check_optimized_benchmark_archive.py
```

The compiled CI workflow also runs this audit before building kernels.

Examples 22–24 reproduce plots from the archive and do not require
Cython, access to the external datasets, or retraining.

## Reproduction (optional)

Only for a new independent measurement, first build the optional
Cython kernels as described in {doc}`optimized-variants`. Use a fresh
output directory. The original measurements do not need to be rerun
to validate or build the gallery.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RESULTS="$HOME/rfmsu-results/opt-reproduction"
python -u examples/benchmark_optimized_variants.py \
    --dataset synthetic100 --dataset synthetic500 \
    --trees 100 --folds 3 --k 13 --max-depth 4 \
    --bootstrap sample --seed 42 --data-seed 20261222 \
    --output "$RESULTS/synthetic/fold_results.csv"

for spec in leukemia:13 ovarian:14 breast_cancer_chin:15 crohn_burczynski:15
do
    dataset="${spec%:*}"
    k="${spec#*:}"
    python -u examples/benchmark_optimized_variants.py \
        --data-dir "$HOME/rfmsu-datasets" --dataset "$dataset" \
        --trees 100 --folds 3 --k "$k" --max-depth 0 \
        --bootstrap weighted --seed 1 \
        --output "$RESULTS/$dataset/fold_results.csv"
done
```
