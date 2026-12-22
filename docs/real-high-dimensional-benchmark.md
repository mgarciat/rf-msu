# Benchmark on real high-dimensional datasets

This benchmark compares three Python classifiers on four real, dense numerical
high-dimensional classification datasets. The results are a frozen record of
the measured RFMSU **0.2.0 development checkout**; they do not represent a new
execution of the current installed package during documentation builds.

## Data and experimental protocol

| Dataset | Samples | Predictors | Class counts | Initial candidate features |
|---|---:|---:|---|---:|
| Leukemia | 72 | 7129 | ALL: 47; AML: 25 | 13 |
| Ovarian | 253 | 15154 | Cancer: 162; Normal: 91 | 14 |
| Breast cancer (Chin) | 118 | 22215 | negative: 43; positive: 75 | 15 |
| Crohn (Burczynski) | 127 | 22283 | Crohns disease: 59; normal: 42; ulcerative colitis: 26 | 15 |

The experiment uses 100 trees per forest, three shared stratified folds
(`cv_seed=42`), estimator seed 1 and one worker. All predictors are used
as input, without external feature selection or preprocessing learned on the
full dataset. The three classifiers are scikit-learn RandomForestClassifier
with `criterion="entropy"`, RFMSU's conventional RandomForest
(Weka-inspired), and RandomForestMSU with `bootstrap_mode="weighted"` and
`rediscretize_msu_per_node=True`. The conventional native forest uses its
own bootstrap implementation. Candidates are initially configured with
`kValue=0` for the native estimators and the matching `max_features` value
for scikit-learn. The implementations differ in tree induction and bootstrap
semantics; the Weka-inspired Python forest is not Java Weka.

## Predictive performance

Scores are means ± sample standard deviations across the three test folds.

| Dataset | Classifier | Accuracy | Balanced accuracy |
|---|---|---:|---:|
| Leukemia | RF (scikit-learn) | 0.931 ± 0.087 | 0.896 ± 0.130 |
| Leukemia | RF (Weka-inspired) | 0.917 ± 0.042 | 0.880 ± 0.063 |
| Leukemia | RFMSU | 0.972 ± 0.024 | 0.958 ± 0.036 |
| Ovarian | RF (scikit-learn) | 0.957 ± 0.034 | 0.940 ± 0.046 |
| Ovarian | RF (Weka-inspired) | 0.925 ± 0.036 | 0.903 ± 0.044 |
| Ovarian | RFMSU | 0.957 ± 0.018 | 0.942 ± 0.024 |
| Breast cancer (Chin) | RF (scikit-learn) | 0.856 ± 0.062 | 0.809 ± 0.090 |
| Breast cancer (Chin) | RF (Weka-inspired) | 0.873 ± 0.042 | 0.837 ± 0.063 |
| Breast cancer (Chin) | RFMSU | 0.865 ± 0.056 | 0.826 ± 0.082 |
| Crohn (Burczynski) | RF (scikit-learn) | 0.780 ± 0.026 | 0.696 ± 0.018 |
| Crohn (Burczynski) | RF (Weka-inspired) | 0.764 ± 0.072 | 0.675 ± 0.070 |
| Crohn (Burczynski) | RFMSU | 0.803 ± 0.067 | 0.727 ± 0.080 |

RFMSU improves mean balanced accuracy relative to scikit-learn RF on all
four datasets. Relative to Weka-inspired RF, RFMSU has higher mean accuracy
and balanced accuracy on three datasets, and slightly lower scores on Breast
Cancer (Chin). Ovarian accuracy is almost identical to scikit-learn RF.

## Model complexity and feature usage

Within a fold, node count, leaf count, distinct split features and maximum
depth are averaged over the 100 trees. Forest feature usage is the cardinality
of the union of the split-feature sets of the trees. The following table gives
means across folds; the corresponding standard deviations are available in
the archived CSV and gallery plots.

| Dataset | Classifier | Nodes/tree | Leaves/tree | Features/tree | Depth | Features/forest |
|---|---|---:|---:|---:|---:|---:|
| Leukemia | RF (scikit-learn) | 9.53 | 5.27 | 4.27 | 3.43 | 399.00 |
| Leukemia | RF (Weka-inspired) | 9.18 | 5.09 | 4.09 | 3.36 | 382.00 |
| Leukemia | RFMSU | 8.97 | 4.98 | 3.98 | 3.39 | 346.67 |
| Ovarian | RF (scikit-learn) | 22.70 | 11.85 | 10.84 | 5.70 | 1025.33 |
| Ovarian | RF (Weka-inspired) | 22.29 | 11.65 | 10.64 | 5.79 | 996.67 |
| Ovarian | RFMSU | 22.71 | 11.85 | 10.85 | 6.03 | 961.67 |
| Breast cancer (Chin) | RF (scikit-learn) | 15.32 | 8.16 | 7.15 | 4.69 | 699.67 |
| Breast cancer (Chin) | RF (Weka-inspired) | 15.29 | 8.15 | 7.14 | 4.83 | 694.67 |
| Breast cancer (Chin) | RFMSU | 14.77 | 7.88 | 6.88 | 4.93 | 656.67 |
| Crohn (Burczynski) | RF (scikit-learn) | 24.33 | 12.67 | 11.66 | 5.54 | 1123.00 |
| Crohn (Burczynski) | RF (Weka-inspired) | 23.49 | 12.24 | 11.24 | 5.51 | 1082.67 |
| Crohn (Burczynski) | RFMSU | 23.88 | 12.44 | 11.44 | 5.88 | 1084.67 |

RFMSU uses fewer distinct forest-wide split features than scikit-learn RF
on all four datasets, with reductions from 3.4% to 13.1%. Relative to
Weka-inspired RF, the reductions occur in three datasets; the Crohn counts
are almost identical (RFMSU is slightly higher). Tree-level complexity
differences are generally modest and RFMSU is not always shallower. Feature
usage does not establish feature importance or biological relevance.

## Computational efficiency

The measurements were made on Linux x86_64 with Python 3.10.19, NumPy 1.26.4,
scikit-learn 1.7.2, and the optional Numba 0.64.0 backend available.
The thread limits for OpenMP, OpenBLAS and MKL were set to one. Times in this
table are means across three folds (seconds).

| Dataset | Classifier | Fit (s) | Predict (s) |
|---|---|---:|---:|
| Leukemia | RF (scikit-learn) | 0.078 | 0.0028 |
| Leukemia | RF (Weka-inspired) | 9.997 | 0.0283 |
| Leukemia | RFMSU | 658.887 | 0.0223 |
| Ovarian | RF (scikit-learn) | 0.136 | 0.0042 |
| Ovarian | RF (Weka-inspired) | 106.312 | 0.1055 |
| Ovarian | RFMSU | 4310.740 | 0.1012 |
| Breast cancer (Chin) | RF (scikit-learn) | 0.101 | 0.0037 |
| Breast cancer (Chin) | RF (Weka-inspired) | 64.680 | 0.0481 |
| Breast cancer (Chin) | RFMSU | 4530.997 | 0.0489 |
| Crohn (Burczynski) | RF (scikit-learn) | 0.126 | 0.0041 |
| Crohn (Burczynski) | RF (Weka-inspired) | 99.650 | 0.0671 |
| Crohn (Burczynski) | RFMSU | 6219.662 | 0.0643 |

RFMSU's mean fit time is approximately 41–70 times that of Weka-inspired RF.
With per-node rediscretization, high-dimensional training is expensive in
this implementation. Prediction time is of the same order as the native
conventional forest. These are implementation- and environment-specific
wall-clock measurements, not universal runtime or complexity guarantees.

## Reproduction and scope

The gallery entries reproduce the recorded figures rather than re-running
training:

- {doc}`auto_examples/11_real_high_dimensional_performance`
- {doc}`auto_examples/12_real_high_dimensional_complexity`
- {doc}`auto_examples/13_real_high_dimensional_efficiency`

Download the original aggregate results and the experiment metadata (the CSV
line endings have been normalized for the repository):

- {download}`Summary CSV <benchmarks/real_high_dimensional/summary.csv>`
- {download}`Experiment metadata <benchmarks/real_high_dimensional/experiment.json>`

The metadata includes dataset and source SHA256 fingerprints, estimator
parameters, package versions and thread settings. The training script can be
run manually from the repository root with the matching ARFF files stored
outside the repository:

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH="$PWD/src" python examples/benchmark_real_high_dimensional_data.py \
    --data-dir /path/to/arff \
    --output-dir /path/to/results \
    --trees 100 --folds 3 --seed 1 --cv-seed 42 --jobs 1
```

For exact experimental replication, use the code and environment recorded in
the metadata. The ARFF files are not included; their redistribution terms have
not been established here. Later versions or environments may produce
different measurements. This experiment consists of one three-fold split per
dataset; the error bars are descriptive standard deviations, not confidence
intervals or statistical significance tests. The results should not be used to
claim general predictive superiority or clinical validity.
