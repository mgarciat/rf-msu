"""
Comparing random forest classifiers
===================================

This example compares three random forest classifiers using a
configuration close to the original Weka-based RFMSU-Base implementation.

All classifiers use 100 trees, identical cross-validation partitions
and a common heuristic for the number of candidate features.

RFMSU-Base uses weighted bootstrap representation and node-level
rediscretization.

The experiment is illustrative and does not establish statistical
superiority or exact equivalence between implementations.
"""

import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from rfmsu.sklearn import RandomForest, RandomForestMSUBase


MODEL_SEED = 1
CV_SEED = 42
N_TREES = 100
N_SPLITS = 3

datasets = {
    "Iris": load_iris(),
    "Wine": load_wine(),
    "Breast Cancer": load_breast_cancer(),
}

model_names = [
    "RF (scikit-learn)",
    "RF (Weka-inspired)",
    "RFMSU-Base",
]


def build_classifiers(n_features):

    k = max(1, int(np.log2(n_features)) + 1)

    common = {
        "numIterations": N_TREES,
        "bagSizePercent": 100,
        "kValue": 0,
        "minNum": 1.0,
        "maxDepth": 0,
        "seed": MODEL_SEED,
        "random_state": None,
        "majority_vote": False,
        "breakTiesRandomly": False,
        "n_jobs": 1,
        "debug": False,
    }

    return {
        "RF (scikit-learn)": RandomForestClassifier(
            n_estimators=N_TREES,
            criterion="entropy",
            max_features=k,
            bootstrap=True,
            max_depth=None,
            min_samples_leaf=1,
            random_state=MODEL_SEED,
            n_jobs=1,
        ),
        "RF (Weka-inspired)": RandomForest(
            **common,
        ),
        "RFMSU-Base": RandomForestMSUBase(
            **common,
            bootstrap_mode="weighted",
            rediscretize_msu_per_node=True,
            use_joblib_discretization=False,
        ),
    }


# %%
# Cross-validation experiments
# ----------------------------
#
# All classifiers are evaluated using the same stratified
# cross-validation partitions.

scores = {}

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
}

for dataset_name, dataset in datasets.items():

    X, y = dataset.data, dataset.target

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=CV_SEED,
    )

    splits = list(cv.split(X, y))

    models = build_classifiers(X.shape[1])

    k = max(1, int(np.log2(X.shape[1])) + 1)

    print(f"\nDataset: {dataset_name}")
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print(f"Candidate features: {k}")
    print(f"Number of trees: {N_TREES}")

    for model_name, model in models.items():

        result = cross_validate(
            model,
            X,
            y,
            cv=splits,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        accuracy = result["test_accuracy"]
        balanced = result["test_balanced_accuracy"]

        scores[(dataset_name, model_name)] = {
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
        }

        print(
            f"{model_name:<20} "
            f"Accuracy: {accuracy.mean():.3f} "
            f"+/- {accuracy.std(ddof=1):.3f} | "
            f"Balanced accuracy: {balanced.mean():.3f} "
            f"+/- {balanced.std(ddof=1):.3f}"
        )


# %%
# Visual comparison
# -----------------
#
# Bars show the mean score across folds.
# Error bars represent the standard deviation across folds.

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 4.8),
    layout="constrained",
)

positions = np.arange(len(datasets))
width = 0.25

colors = [
    "#4C78A8",
    "#9C9C9C",
    "#E45756",
]

metrics = [
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Balanced accuracy"),
]

for ax, (metric, label) in zip(axes, metrics):

    for i, model_name in enumerate(model_names):

        values = [
            scores[(dataset_name, model_name)][metric]
            for dataset_name in datasets
        ]

        means = [value.mean() for value in values]

        stds = [
            value.std(ddof=1)
            for value in values
        ]

        ax.bar(
            positions + (i - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=model_name,
            color=colors[i],
        )

    ax.set_xticks(positions, list(datasets))
    ax.set_ylabel(label)
    ax.set_ylim(0, 1.08)
    ax.set_title(label)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="outside lower center",
    ncols=3,
)

fig.suptitle("Random forest comparison: Weka-inspired configuration")

if plt.get_backend().lower() != "agg":
    plt.show()
