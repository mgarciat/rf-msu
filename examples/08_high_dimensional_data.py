"""
Classification with increasing dimensionality
==============================================

This example studies the effect of irrelevant features on random
forest classifiers.

The original ten predictors consist of six informative and four
redundant features. Increasingly large sets of independent random
noise features are appended to the same original data.

All experiments use identical class labels and cross-validation
partitions.

RFMSU-Base uses a Weka-inspired configuration with weighted bootstrap
representation and node-level rediscretization.

The experiment is illustrative and does not establish statistical
superiority in high-dimensional classification.
"""

import matplotlib.pyplot as plt
import numpy as np

from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from rfmsu.sklearn import RandomForest, RandomForestMSUBase


MODEL_SEED = 1
DATA_SEED = 42
CV_SEED = 42

N_SAMPLES = 150
N_SIGNAL = 10
N_TREES = 100
N_SPLITS = 3

DIMENSIONS = [20, 100, 300]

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
    "attributes",
]


# %%
# **Synthetic high-dimensional data**
#
# All datasets share the same informative and redundant predictors.
# Each configuration contains the noise predictors of the previous
# configuration, together with additional independent noise.

X_signal, y = make_classification(
    n_samples=N_SAMPLES,
    n_features=N_SIGNAL,
    n_informative=6,
    n_redundant=4,
    n_repeated=0,
    n_classes=2,
    n_clusters_per_class=2,
    class_sep=1.5,
    flip_y=0.01,
    random_state=DATA_SEED,
    shuffle=False,
)

rng = np.random.default_rng(DATA_SEED)

noise = rng.normal(
    size=(
        N_SAMPLES,
        max(DIMENSIONS) - N_SIGNAL,
    )
)

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=CV_SEED,
)

splits = list(cv.split(X_signal, y))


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


def forest_complexity(model):

    nodes = []
    attributes = []

    for estimator in model.estimators_:

        if isinstance(model, RandomForestClassifier):

            tree = estimator.tree_

            nodes.append(tree.node_count)

            attributes.append(
                len(
                    np.unique(
                        tree.feature[tree.feature >= 0]
                    )
                )
            )

        else:

            nodes.append(estimator.num_nodes())

            attributes.append(
                len(estimator.used_attributes())
            )

    return [
        np.mean(nodes),
        np.mean(attributes),
    ]


# %%
# **Classification experiments**
#
# The candidate feature count follows the Weka-inspired logarithmic
# heuristic. The same cross-validation partitions are used for every
# dimensionality and classifier.

results = {}

for dimension in DIMENSIONS:

    X = np.column_stack((
        X_signal,
        noise[:, :dimension - N_SIGNAL],
    ))

    models = build_classifiers(dimension)

    k = max(1, int(np.log2(dimension)) + 1)

    print("\n" + "=" * 65)
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {dimension}")
    print(f"Signal features: {N_SIGNAL}")
    print(f"Noise features: {dimension - N_SIGNAL}")
    print(f"Candidate features: {k}")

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

            complexity = forest_complexity(model)

            fold_results.append([
                accuracy,
                balanced,
                *complexity,
            ])

        values = np.asarray(fold_results)

        results[(dimension, model_name)] = dict(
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
# **Predictive performance and complexity**
#
# The plots illustrate the effect of progressively increasing
# dimensionality.
#
# Error bars represent the standard deviation across
# cross-validation folds.

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8),
    layout="constrained",
)

metrics = [
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Balanced accuracy"),
    ("nodes", "Mean nodes per tree"),
    ("attributes", "Mean distinct attributes per tree"),
]

for ax, (metric, label) in zip(
    axes.flat,
    metrics,
):

    for i, model_name in enumerate(model_names):

        values = [
            results[(dimension, model_name)][metric]
            for dimension in DIMENSIONS
        ]

        means = [v.mean() for v in values]

        stds = [
            v.std(ddof=1)
            for v in values
        ]

        ax.errorbar(
            DIMENSIONS,
            means,
            yerr=stds,
            marker="o",
            linewidth=2,
            markersize=6,
            capsize=3,
            label=model_name,
            color=colors[i],
        )

    ax.set_xscale("log")

    ax.set_xticks(
        DIMENSIONS,
        [str(d) for d in DIMENSIONS],
    )

    ax.set_xlabel("Total number of features")
    ax.set_ylabel(label)
    ax.set_title(label)
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)

    if metric in ["accuracy", "balanced_accuracy"]:
        ax.set_ylim(0, 1.05)
    else:
        ax.set_ylim(bottom=0)

fig.legend(
    *axes.flat[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncols=3,
)

fig.suptitle("Effects of increasing dimensionality")

if plt.get_backend().lower() != "agg":
    plt.show()
