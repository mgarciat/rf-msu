# Example gallery

The scripts below run on datasets bundled with scikit-learn or generated
locally. No external data or network access is required after installation.
Use the development candidate in the repository root:

```bash
python -m pip install ".[sklearn]"
```

If RFMSU is already installed in another version, use a separate environment.

| Example | Interface | Demonstrates |
|---|---|---|
| [01_classification.py](../examples/01_classification.py) | scikit-learn | Iris, held-out accuracy and class probabilities. |
| [02_grid_search.py](../examples/02_grid_search.py) | scikit-learn | Pipeline, stratified cross-validation, parameter selection and held-out evaluation. |
| [03_bootstrap_and_weights.py](../examples/03_bootstrap_and_weights.py) | scikit-learn | Wine, sample/weighted bootstrap, local/global discretization, observation weights and OOB. |
| [04_native_mixed_data.py](../examples/04_native_mixed_data.py) | Native | Textual categorical and numeric features using the original input interface. |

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

## Additional material

The [historical technical manual](../manual/manual-0.1.2.pdf) contains
additional native examples using CSV and ARFF files. Those historical
examples may require the original data and scripts mentioned in that
manual. They are distinct from the self-contained examples here.
