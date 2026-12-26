# Example gallery

The gallery uses bundled or generated datasets and archived measurements
from real high-dimensional experiments. No external data or network access
is required to execute the numbered examples after installation. From the
repository root:

```bash
python -m pip install ".[sklearn]"
```

If RFMSU is already installed in another version, use a separate environment.

| Example | Interface | Demonstrates |
|---|---|---|
| {doc}`01_classification.py <auto_examples/01_classification>` | scikit-learn | Iris, held-out accuracy and class probabilities. |
| {doc}`02_grid_search.py <auto_examples/02_grid_search>` | scikit-learn | Pipeline, stratified cross-validation, parameter selection and held-out evaluation. |
| {doc}`03_bootstrap_and_weights.py <auto_examples/03_bootstrap_and_weights>` | scikit-learn | Wine, sample/weighted bootstrap, local/global discretization, observation weights and OOB. |
| {doc}`04_native_mixed_data.py <auto_examples/04_native_mixed_data>` | Native | Textual categorical and numeric features using the original input interface. |
| {doc}`05_classifier_comparison.py <auto_examples/05_classifier_comparison>` | scikit-learn | Comparison of three random forest classifiers across benchmark datasets. |
| {doc}`06_feature_interactions.py <auto_examples/06_feature_interactions>` | scikit-learn | XOR, conditional interactions and multivariate relevance. |
| {doc}`07_model_complexity.py <auto_examples/07_model_complexity>` | Python | Accuracy, nodes, leaves, attributes and tree depth. |
| {doc}`08_high_dimensional_data.py <auto_examples/08_high_dimensional_data>` | scikit-learn / RFMSU | Robustness to increasing numbers of irrelevant features. |
| {doc}`09_feature_importance.py <auto_examples/09_feature_importance>` | scikit-learn / RFMSU | Feature importance, usage and irrelevant variables. |
| {doc}`10_parallel_execution.py <auto_examples/10_parallel_execution>` | scikit-learn / RFMSU | Parallel execution, speedup and reproducibility. |
| {doc}`11_real_high_dimensional_performance.py <auto_examples/11_real_high_dimensional_performance>` | Archived results | Predictive performance on four real high-dimensional datasets. |
| {doc}`12_real_high_dimensional_complexity.py <auto_examples/12_real_high_dimensional_complexity>` | Archived results | Tree complexity and feature usage on real high-dimensional datasets. |
| {doc}`13_real_high_dimensional_efficiency.py <auto_examples/13_real_high_dimensional_efficiency>` | Archived results | Computational efficiency on real high-dimensional datasets. |
| {doc}`14_lazy_discretization_equivalence.py <auto_examples/14_lazy_discretization_equivalence>` | Archived results | Exact predictive and structural agreement of RFMSU and RFMSU-LD. |
| {doc}`15_lazy_discretization_efficiency.py <auto_examples/15_lazy_discretization_efficiency>` | Archived results | Paired fit times and speedup for RFMSU-LD. |
| {doc}`16_lazy_discretization_dimensionality.py <auto_examples/16_lazy_discretization_dimensionality>` | Archived results | Discretization counts and timing as synthetic dimensionality increases. |
| {doc}`17_lazy_real_equivalence.py <auto_examples/17_lazy_real_equivalence>` | Archived results | Predictive and structural equivalence on four real datasets. |
| {doc}`18_lazy_real_efficiency.py <auto_examples/18_lazy_real_efficiency>` | Archived results | Paired fit times and column counts for real datasets. |
| {doc}`19_lazy_synthetic_real_comparison.py <auto_examples/19_lazy_synthetic_real_comparison>` | Archived results | Descriptive comparison across synthetic and real datasets. |
| {doc}`20_optimized_classifiers.py <auto_examples/20_optimized_classifiers>` | scikit-learn | Fit and compare optimized classifiers. |
| {doc}`21_optimized_efficiency.py <auto_examples/21_optimized_efficiency>` | Archived results | 10-tree pilot timing comparison. |
| {doc}`22_optimized_100_efficiency.py <auto_examples/22_optimized_100_efficiency>` | Archived results | 100-tree timing and speedups across six datasets. |
| {doc}`23_optimized_100_equivalence.py <auto_examples/23_optimized_100_equivalence>` | Archived results | Exact agreement and shared predictive performance. |
| {doc}`24_optimized_100_savings.py <auto_examples/24_optimized_100_savings>` | Archived results | Aggregate time savings on real datasets. |
| {doc}`25_fast2_numeric.py <auto_examples/25_fast2_numeric>` | Archived results | Fast2 pilot comparison. |
| {doc}`26_fast2_real_efficiency.py <auto_examples/26_fast2_real_efficiency>` | Archived results | 100-tree real-data fit time and speedup. |
| {doc}`27_fast2_exact_equivalence.py <auto_examples/27_fast2_exact_equivalence>` | Archived results | Exact recorded agreement and shared scores. |
| {doc}`28_rfmsu_optimization_evolution.py <auto_examples/28_rfmsu_optimization_evolution>` | Archived results | Historical improvements within each independent benchmark. |

Examples 01–04 and 10 use the automatic RFMSU forest aliases. Examples 05–09 explicitly use RFMSU-Base for scientific comparisons. Example 20 compares Base and all available explicit optimized variants. Historical archived figures retain their original labels; RFMSU in those older comparisons denotes the original implementation.

## 1. Classification

```bash
python examples/01_classification.py
```

The model is fitted on training data only and evaluated on the held-out
test set. Probability columns follow `classes_`.

## 2. Grid search and pipeline

```bash
python examples/02_grid_search.py
```

The training folds learn the scaler inside the pipeline. GridSearchCV
selects hyperparameters using only the training partition. The held-out
test score is separate from the training cross-validation score.

## 3. Bootstrap representation and weights

```bash
python examples/03_bootstrap_and_weights.py
```

The script holds the split and weights fixed while varying bootstrap
representation and discretization mode. These modes need not give
identical results; the example illustrates their usage, not a superiority
claim. OOB scores are native statistics and must not be interpreted as
independent test scores.

## 4. Native mixed data

```bash
python examples/04_native_mixed_data.py
```

Use the native API when categorical features are supplied as strings.
Its mixed-feature procedures are retained; the scikit-learn adapter
requires finite numerical predictors.

## 5. Classifier comparison

```bash
python examples/05_classifier_comparison.py
```

The example compares three random forest classifiers using identical cross-validation partitions.

## 6. Multivariate feature interactions

```bash
python examples/06_feature_interactions.py
```

The example illustrates the distinction between positive multivariate information scores and the ability of a greedy tree induction procedure to recover interactions.

## 7. Predictive performance and model complexity

```bash
python examples/07_model_complexity.py
```

Accuracy, nodes, leaves, attributes and tree depth.

## RFMSU-LD scientific validation

Examples 14–16 reproduce the archived 0.3.0.dev0 benchmark on ten small
and synthetic cases, with three paired folds and 100 trees per fit.
They do not retrain the classifiers during a documentation build.
See the {doc}`paired experiment and reproduction instructions <lazy-discretization-benchmark>`.
Examples 17–19 extend the comparison to four real datasets and contrast
their measured reductions with the matched synthetic series. See the
{doc}`real high-dimensional RFMSU-LD benchmark <lazy-discretization-real-benchmark>`.

## Optimized RFMSU variants

Example 20 shows how to import the optimized classifiers, fit with
identical parameters and compare exact predictions. Example 21 plots
archived performance measurements; it requires neither private
data nor a compiler during documentation builds.

Examples 22–24 reproduce the completed 100-tree experiment on six
datasets, covering timing, exact agreement and aggregate time savings.
They use archived numerical results only.

See {doc}`optimized-variants` for the optional build and paired benchmark,
and {doc}`optimized-variants-100-benchmark` for the completed experiment.

Example 25 plots the archived Fast2 pilot. See {doc}`fast2` for
training, reproducible comparisons, and the finite-numeric route.
Examples 26–28 plot the completed maintainer benchmark and the
historical comparisons, without retraining. See {doc}`fast2-benchmark`
for the archive and audit.

## Additional material

The [historical technical manual](https://github.com/mgarciat/rf-msu/blob/main/manual/manual-0.1.2.pdf) contains
additional native examples using CSV and ARFF files. Those historical
examples may require the original data and scripts mentioned in that
manual. They are distinct from the self-contained examples here.


## Interactive example gallery

```{toctree}
:maxdepth: 2

auto_examples/index
real-high-dimensional-benchmark
lazy-discretization-benchmark
lazy-discretization-real-benchmark
optimized-variants
optimized-variants-100-benchmark
fast2
fast2-benchmark
```
