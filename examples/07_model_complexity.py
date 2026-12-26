"""
Predictive performance and model complexity
============================================

This example compares the predictive performance and structural
complexity of three random forest classifiers.

All models use 100 trees and identical stratified cross-validation
partitions. RFMSU-Base uses a Weka-inspired configuration with weighted
bootstrap representation and node-level rediscretization.

Structural metrics include the number of nodes, number of leaves,
number of distinct attributes and depth of each tree.

The comparison is descriptive and does not establish statistical
superiority of any classifier.
"""

import matplotlib.pyplot as plt
import numpy as np

from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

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

colors = [
    "#4C78A8",
    "#9C9C9C",
    "#E45756",
]

metric_names = [
    "accuracy",
    "balanced_accuracy",
    "nodes",
    "leaves",
    "attributes",
    "depth",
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
# **Structural complexity metrics.**
#
# A tree with only a root node has depth zero.
# Distinct attributes are counted separately for each tree.

def native_tree_depth(estimator):

    root = estimator.tree

    stack = [(root, 0)]

    max_depth = 0
    visited_nodes = 0

    while stack:

        node, depth = stack.pop()

        visited_nodes += 1
        max_depth = max(max_depth, depth)

        children = getattr(node, "treeNodes", None)

        if children is not None:

            for child in children:

                if child is not None:
                    stack.append((child, depth + 1))

    if visited_nodes != estimator.num_nodes():
        raise RuntimeError(
            "Tree traversal and native node count do not match."
        )

    return max_depth


def forest_metrics(model):

    measurements = []

    for estimator in model.estimators_:

        if isinstance(model, RandomForestClassifier):

            tree = estimator.tree_

            nodes = tree.node_count
            leaves = tree.n_leaves
            depth = tree.max_depth

            attributes = len(
                np.unique(
                    tree.feature[tree.feature >= 0]
                )
            )

        else:

            nodes = estimator.num_nodes()
            leaves = estimator.num_leaves()

            attributes = len(
                estimator.used_attributes()
            )

            depth = native_tree_depth(estimator)

        measurements.append(
            [nodes, leaves, attributes, depth]
        )

    return np.asarray(
        measurements,
        dtype=float,
    ).mean(axis=0)


# %%
# **Cross-validation experiments.**
#
# Predictive performance is measured on held-out folds.
# Complexity is measured on the forests trained for each fold.

results = {}

for dataset_name, dataset in datasets.items():

    X, y = dataset.data, dataset.target

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=CV_SEED,
    )

    splits = list(cv.split(X, y))

    models = build_classifiers(X.shape[1])

    print("\n" + "=" * 65)
    print(f"Dataset: {dataset_name}")
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")

    for model_name, prototype in models.items():

        fold_results = []

        for train, test in splits:

            model = clone(prototype)

            model.fit(
                X[train],
                y[train],
            )

            predictions = model.predict(X[test])

            accuracy = accuracy_score(
                y[test],
                predictions,
            )

            balanced = balanced_accuracy_score(
                y[test],
                predictions,
            )

            complexity = forest_metrics(model)

            fold_results.append([
                accuracy,
                balanced,
                *complexity,
            ])

        values = np.asarray(fold_results)

        results[(dataset_name, model_name)] = dict(
            zip(metric_names, values.T)
        )

        print(f"\n{model_name}")

        for metric, scores in zip(
            metric_names,
            values.T,
        ):

            print(
                f"  {metric:<20} "
                f"{scores.mean():.3f} "
                f"+/- {scores.std(ddof=1):.3f}"
            )


# %%
# **Structural complexity comparison.**
#
# Bars show the mean complexity across cross-validation folds.
# Error bars indicate the standard deviation across folds.

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8),
    layout="constrained",
)

positions = np.arange(len(datasets))
width = 0.25

complexity_metrics = [
    ("nodes", "Mean nodes per tree"),
    ("leaves", "Mean leaves per tree"),
    ("attributes", "Mean distinct attributes per tree"),
    ("depth", "Mean tree depth"),
]

for ax, (metric, label) in zip(
    axes.flat,
    complexity_metrics,
):

    for i, model_name in enumerate(model_names):

        values = [
            results[(dataset_name, model_name)][metric]
            for dataset_name in datasets
        ]

        means = [v.mean() for v in values]

        stds = [
            v.std(ddof=1)
            for v in values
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

    ax.set_xticks(
        positions,
        list(datasets),
    )

    ax.set_ylabel(label)
    ax.set_title(label)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

fig.legend(
    *axes.flat[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncols=3,
)

fig.suptitle("Structural complexity of random forest classifiers")


# %%
# **Predictive performance versus complexity.**
#
# Within each dataset, models towards the upper-left region
# combine higher accuracy with fewer nodes.
#
# Error bars are descriptive standard deviations, not confidence
# intervals.

fig, axes = plt.subplots(
    1,
    len(datasets),
    figsize=(13, 4.5),
    sharey=True,
    layout="constrained",
)

for ax, dataset_name in zip(axes, datasets):

    for i, model_name in enumerate(model_names):

        result = results[
            (dataset_name, model_name)
        ]

        nodes = result["nodes"]
        accuracy = result["accuracy"]

        ax.errorbar(
            nodes.mean(),
            accuracy.mean(),
            xerr=nodes.std(ddof=1),
            yerr=accuracy.std(ddof=1),
            fmt="o",
            markersize=8,
            capsize=3,
            linestyle="none",
            color=colors[i],
            label=model_name,
        )

    ax.set_title(dataset_name)
    ax.set_xlabel("Mean nodes per tree")
    ax.grid(alpha=0.25)

axes[0].set_ylabel("Accuracy")

fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncols=3,
)

fig.suptitle("Predictive performance versus model complexity")

if plt.get_backend().lower() != "agg":
    plt.show()
