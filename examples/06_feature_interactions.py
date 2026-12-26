"""
Multivariate feature interactions
=================================

This example illustrates the distinction between marginal relevance,
multivariate interactions and the effect of feature representation.

RFMSU-Base is evaluated with numerical and categorical predictors using
the same native classifier and identical model parameters.

The classifiers use a Weka-inspired configuration with 100 trees.
RFMSU-Base uses weighted bootstrap representation and rediscretization
at each node.

The experiments illustrate model behaviour rather than establishing
statistical superiority.
"""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from rfmsu import RandomForestMSUBase
from rfmsu.sklearn import RandomForest
from rfmsu.stat_utils import symmetrical_uncertainty
from rfmsu.mstat_utils import msuXy


MODEL_SEED = 1
DATA_SEED = 42
CV_SEED = 42

N_TREES = 100
N_SPLITS = 3
N_NOISE = 4
REPEATS = 50


def make_interaction_data(n_signals):

    rng = np.random.default_rng(DATA_SEED)

    patterns = np.array(
        list(product([0, 1], repeat=n_signals)),
        dtype=np.int64,
    )

    signals = np.repeat(patterns, REPEATS, axis=0)

    if n_signals == 2:
        y = signals[:, 0] ^ signals[:, 1]
    else:
        y = signals[:, 2] ^ (
            signals[:, 0] & signals[:, 1]
        )

    noise = rng.integers(
        0,
        2,
        size=(len(signals), N_NOISE),
    )

    X = np.column_stack((signals, noise))

    order = rng.permutation(len(y))

    return X[order], y[order]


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

    msu_params = {
        **common,
        "bootstrap_mode": "weighted",
        "rediscretize_msu_per_node": True,
        "use_joblib_discretization": False,
    }

    return {
        "RF (scikit-learn)": (
            RandomForestClassifier(
                n_estimators=N_TREES,
                criterion="entropy",
                max_features=k,
                bootstrap=True,
                max_depth=None,
                min_samples_leaf=1,
                random_state=MODEL_SEED,
                n_jobs=1,
            ),
            {},
        ),
        "RF (Weka-inspired)": (
            RandomForest(**common),
            {},
        ),
        "RFMSU-Base (numeric)": (
            RandomForestMSUBase(**msu_params),
            {
                "feature_types": ["numeric"] * n_features
            },
        ),
        "RFMSU-Base (categorical)": (
            RandomForestMSUBase(**msu_params),
            {
                "feature_types": ["categorical"] * n_features
            },
        ),
    }


datasets = {
    "Pure XOR": (*make_interaction_data(2), 2),
    "Conditional interaction": (*make_interaction_data(3), 3),
}


# %%
# **Marginal and multivariate relevance**
#
# In a balanced XOR problem, individual predictors provide no
# information about the class, although their joint information
# is positive.

fig, axes = plt.subplots(
    1,
    2,
    figsize=(11, 4.5),
    layout="constrained",
)

for ax, (name, data) in zip(axes, datasets.items()):

    X, y, n_signals = data

    su_values = [
        symmetrical_uncertainty(X[:, i], y)
        for i in range(n_signals)
    ]

    msu_value = msuXy(
        X,
        y,
        list(range(n_signals)),
    )

    labels = [
        f"SU(X{i + 1}, Y)"
        for i in range(n_signals)
    ]

    labels.append("Joint MSU")

    values = su_values + [msu_value]

    print(f"\nDataset: {name}")

    for label, value in zip(labels, values):
        print(f"{label}: {value:.6f}")

    colors = ["#4C78A8"] * n_signals + ["#E45756"]

    bars = ax.bar(
        labels,
        values,
        color=colors,
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
    )

    ax.set_ylim(0, 0.65)
    ax.set_title(name)
    ax.set_ylabel("Information-theoretic score")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.suptitle("Marginal relevance versus multivariate interactions")


# %%
# **Classification and tree induction**
#
# The two RFMSU-Base configurations use identical parameters.
# Only the declared numerical or categorical feature type changes.

model_names = [
    "RF (scikit-learn)",
    "RF (Weka-inspired)",
    "RFMSU-Base (numeric)",
    "RFMSU-Base (categorical)",
]

scores = {}
empty_trees = {}

for name, data in datasets.items():

    X, y, _ = data

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=CV_SEED,
    )

    splits = list(cv.split(X, y))

    print(f"\nClassification: {name}")

    for model_name in model_names:
        scores[(name, model_name)] = []
        empty_trees[(name, model_name)] = []

    for train, test in splits:

        models = build_classifiers(X.shape[1])

        for model_name, (model, fit_params) in models.items():

            model.fit(
                X[train],
                y[train],
                **fit_params,
            )

            predictions = model.predict(X[test])

            score = balanced_accuracy_score(
                y[test],
                predictions,
            )

            scores[(name, model_name)].append(score)

            if model_name.startswith("RFMSU-Base"):

                n_empty = sum(
                    len(tree.used_attributes()) == 0
                    for tree in model.estimators_
                )

                empty_trees[(name, model_name)].append(
                    n_empty
                )

    for model_name in model_names:

        values = np.asarray(scores[(name, model_name)])

        print(
            f"{model_name:<22} "
            f"{values.mean():.3f} "
            f"+/- {values.std(ddof=1):.3f}"
        )

        if model_name.startswith("RFMSU-Base"):

            mean_empty = np.mean(
                empty_trees[(name, model_name)]
            )

            print(
                f"  Mean trees without splits: "
                f"{mean_empty:.1f}"
            )


# %%
# **Visual comparison**
#
# The first panel shows predictive performance. The second shows
# the mean number of RFMSU-Base trees without splits.

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5),
    layout="constrained",
)

positions = np.arange(len(datasets))
width = 0.19

colors = [
    "#4C78A8",
    "#9C9C9C",
    "#F2A541",
    "#E45756",
]

ax = axes[0]

for i, model_name in enumerate(model_names):

    values = [
        np.asarray(scores[(name, model_name)])
        for name in datasets
    ]

    offset = (
        i - (len(model_names) - 1) / 2
    ) * width

    ax.bar(
        positions + offset,
        [v.mean() for v in values],
        width,
        yerr=[v.std(ddof=1) for v in values],
        capsize=3,
        label=model_name,
        color=colors[i],
    )

ax.set_xticks(positions, list(datasets))
ax.set_ylabel("Balanced accuracy")
ax.set_ylim(0, 1.1)

ax.axhline(
    0.5,
    linestyle="--",
    color="black",
    alpha=0.5,
)

ax.set_title("Predictive performance")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

ax = axes[1]

for i, model_name in enumerate(model_names[2:]):

    values = [
        np.mean(empty_trees[(name, model_name)])
        for name in datasets
    ]

    bars = ax.bar(
        positions + (i - 0.5) * 0.3,
        values,
        0.3,
        color=colors[i + 2],
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
    )

ax.set_xticks(positions, list(datasets))
ax.set_ylabel("Mean number of trees")
ax.set_ylim(0, N_TREES + 10)
ax.set_title("RFMSU-Base trees without splits")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncols=2,
)

fig.suptitle("Effect of feature representation on RFMSU-Base")

if plt.get_backend().lower() != "agg":
    plt.show()
