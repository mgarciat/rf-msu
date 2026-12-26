"""
Feature importance and feature usage
====================================

Compare the use of informative, redundant and irrelevant variables in
three random forest classifiers on a synthetic classification problem.

The RFMSU-Base configuration follows the Weka-inspired experimental setup.
Permutation importance is evaluated on held-out cross-validation folds.
The internal split scores are shown separately because the classifiers
use different criteria and aggregation rules.

This is an illustrative experiment, not a feature selection benchmark.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from rfmsu.sklearn import RandomForest, RandomForestMSUBase


N_SAMPLES = 150
N_INFORMATIVE = 6
N_REDUNDANT = 4
N_NOISE = 20
N_TREES = 100
N_SPLITS = 3
N_REPEATS = 3
RANDOM_STATE = 42


def make_data():
    n_signal = N_INFORMATIVE + N_REDUNDANT
    X, y = make_classification(
        n_samples=N_SAMPLES,
        n_features=n_signal,
        n_informative=N_INFORMATIVE,
        n_redundant=N_REDUNDANT,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        class_sep=1.5,
        flip_y=0.01,
        shuffle=False,
        random_state=RANDOM_STATE,
    )
    rng = np.random.default_rng(RANDOM_STATE)
    noise = rng.normal(size=(N_SAMPLES, N_NOISE))
    X = np.column_stack((X, noise))
    groups = {
        "Informative": np.arange(N_INFORMATIVE),
        "Redundant": np.arange(N_INFORMATIVE, n_signal),
        "Noise": np.arange(n_signal, X.shape[1]),
    }
    return X, y, groups


def make_models(n_features):
    k = int(np.log2(n_features)) + 1
    native_params = dict(
        numIterations=N_TREES,
        kValue=0,
        minNum=1.0,
        maxDepth=0,
        bagSizePercent=100,
        breakTiesRandomly=False,
        seed=1,
        random_state=None,
        n_jobs=1,
        debug=False,
        majority_vote=False,
        computeAttributeImportance=True,
    )
    return {
        "RF (scikit-learn)": RandomForestClassifier(
            n_estimators=N_TREES,
            criterion="entropy",
            max_features=k,
            min_samples_leaf=1,
            max_depth=None,
            bootstrap=True,
            random_state=1,
            n_jobs=1,
        ),
        "RF (Weka-inspired)": RandomForest(**native_params),
        "RFMSU-Base": RandomForestMSUBase(
            **native_params,
            bootstrap_mode="weighted",
            rediscretize_msu_per_node=True,
            use_joblib_discretization=False,
        ),
    }


def feature_usage(model, n_features):
    counts = np.zeros(n_features, dtype=float)
    for tree in model.estimators_:
        if isinstance(model, RandomForestClassifier):
            features = tree.tree_.feature
            indices = np.unique(features[features >= 0])
        else:
            indices = np.array(sorted(tree.used_attributes()), dtype=int)
        counts[indices] += 1
    return counts / len(model.estimators_)


def grouped_permutation(model, X, y, groups, baseline, fold):
    rng = np.random.default_rng(RANDOM_STATE + fold)
    orders = [rng.permutation(len(y)) for _ in range(N_REPEATS)]
    result = {}
    for name, columns in groups.items():
        drops = []
        for order in orders:
            shuffled = X.copy()
            shuffled[:, columns] = X[order][:, columns]
            score = balanced_accuracy_score(y, model.predict(shuffled))
            drops.append(baseline - score)
        result[name] = np.mean(drops)
    return result


def evaluate(model, X, y, groups, splits):
    accuracy = []
    balanced = []
    usage = []
    permutation = []
    grouped = []
    internal = []
    split_counts = []
    signal = np.concatenate((groups["Informative"], groups["Redundant"]))
    joint_groups = {"Signal": signal, "Noise": groups["Noise"]}

    for fold, (train, test) in enumerate(splits, 1):
        model.fit(X[train], y[train])
        predictions = model.predict(X[test])
        accuracy.append(accuracy_score(y[test], predictions))
        balanced.append(balanced_accuracy_score(y[test], predictions))
        usage.append(feature_usage(model, X.shape[1]))
        result = permutation_importance(
            model,
            X[test],
            y[test],
            scoring="balanced_accuracy",
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE + fold,
            n_jobs=1,
        )
        permutation.append(result.importances_mean)
        grouped.append(grouped_permutation(
            model, X[test], y[test], joint_groups, balanced[-1], fold,
        ))
        if isinstance(model, RandomForestClassifier):
            internal.append(model.feature_importances_)
        else:
            avg, counts = model.compute_average_impurity_decrease_per_attribute()
            internal.append(avg * counts)
            split_counts.append(counts)

    if split_counts:
        counts = np.sum(split_counts, axis=0)
        totals = np.sum(internal, axis=0)
        internal_score = np.divide(
            totals, counts, out=np.zeros_like(totals), where=counts > 0,
        )
    else:
        internal_score = np.mean(internal, axis=0)

    return {
        "accuracy": np.array(accuracy),
        "balanced_accuracy": np.array(balanced),
        "usage": np.mean(usage, axis=0),
        "permutation": np.mean(permutation, axis=0),
        "internal": internal_score,
        "joint_signal": np.mean([g["Signal"] for g in grouped]),
        "joint_noise": np.mean([g["Noise"] for g in grouped]),
    }


def print_results(name, result, groups):
    print(f"\n{name}")
    for metric in ("accuracy", "balanced_accuracy"):
        values = result[metric]
        print(f"  {metric:<22} {values.mean():.3f} +/- {values.std(ddof=1):.3f}")
    usage = result["usage"]
    print("  Distinct attributes per tree (mean):")
    for group, indices in groups.items():
        print(f"    {group:<18} {usage[indices].sum():.3f}")
    if usage.sum() > 0:
        noise_share = usage[groups["Noise"]].sum() / usage.sum()
        print(f"  Noise share of tree-feature uses: {100 * noise_share:.2f}%")
    else:
        print("  Noise share: undefined (no splits)")
    print("  Mean individual permutation importance (percentage points):")
    for group, indices in groups.items():
        value = result["permutation"][indices].mean()
        print(f"    {group:<18} {100 * value:.3f}")
    print("  Joint permutation importance (percentage points):")
    print(f"    Signal: {100 * result['joint_signal']:.3f}")
    print(f"    Noise:  {100 * result['joint_noise']:.3f}")


def plot_results(results, groups, n_features):
    palette = ["#2b8c5a", "#e69f00", "#8595a6"]
    colors = np.empty(n_features, dtype=object)
    for color, indices in zip(palette, groups.values()):
        colors[indices] = color
    features = np.arange(1, n_features + 1)
    fig, axes = plt.subplots(3, 3, figsize=(15, 9), layout="constrained")
    titles = ["Normalized MDI", "Mean information gain", "Mean MSU score"]
    perm_values = np.concatenate([
        100 * result["permutation"] for result in results.values()
    ])
    low = min(0, perm_values.min())
    high = max(0, perm_values.max())
    margin = max(0.1, 0.05 * (high - low))

    for row, (name, result) in enumerate(results.items()):
        measures = [
            100 * result["usage"],
            100 * result["permutation"],
            result["internal"],
        ]
        for col, values in enumerate(measures):
            ax = axes[row, col]
            ax.bar(features, values, color=colors)
            ax.set_xlim(0.4, n_features + 0.6)
            ax.set_xticks(np.arange(5, n_features + 1, 5))
            ax.axhline(0, color="black", linewidth=0.6)
            if row == 2:
                ax.set_xlabel("Feature index")
        axes[row, 0].set_ylabel(name)
        axes[row, 0].set_ylim(0, 100)
        axes[row, 1].set_ylim(low - margin, high + margin)
        axes[row, 2].set_title(titles[row])
    axes[0, 0].set_title("Trees using feature (%)")
    axes[0, 1].set_title("Permutation importance (pp)")
    handles = [Patch(color=c, label=g) for c, g in zip(palette, groups)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    fig.suptitle("Feature usage and importance")
    if plt.get_backend().lower() != "agg":
        plt.show()


X, y, groups = make_data()
print(f"Samples: {len(y)}")
print(f"Features: {X.shape[1]}")
for name, indices in groups.items():
    print(f"{name} features: {len(indices)}")
print(f"Trees per forest: {N_TREES}")
print(f"Candidate features: {int(np.log2(X.shape[1])) + 1}")

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
splits = list(cv.split(X, y))
results = {}
for name, model in make_models(X.shape[1]).items():
    results[name] = evaluate(model, X, y, groups, splits)
    print_results(name, results[name], groups)

plot_results(results, groups, X.shape[1])
