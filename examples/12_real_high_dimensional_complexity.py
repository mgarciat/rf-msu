"""
Model complexity and feature usage on real high-dimensional datasets
====================================================================

Compare the mean number of nodes, leaves, distinct split features and
maximum depth per tree. A second figure compares the union of split features
across each complete forest. Feature usage is structural, not a feature
importance score or evidence of biological relevance.

The recorded experiment uses the RFMSU 0.2.0 development checkout and
scikit-learn 1.7.2, with 100 trees, three shared stratified cross-validation
folds (CV seed 42), estimator seed 1 and one worker. RFMSU uses weighted
bootstrap and local rediscretization. Conventional forests use entropy-based
splitting; the candidate-feature settings follow floor(log2(p)) + 1 initially.
The Python Weka-inspired model is not a run of the Java Weka software.

This gallery entry reproduces figures from archived aggregate measurements;
it does not fit models or require the original ARFF datasets. The source
summary.csv and experiment.json are archived under
``docs/benchmarks/real_high_dimensional/``. Error bars indicate one sample
standard deviation across the three folds, not confidence intervals.
"""

# SPDX-License-Identifier: GPL-3.0-or-later
# Frozen values from the archived summary.csv (LF-normalized).
# SHA256: 226ed48bb15f60aadbd5f3b084b0bdf9f379c4f0ac312fb45a79a94d69398c5a

import matplotlib.pyplot as plt
import numpy as np


DATASETS = ("Leukemia", "Ovarian", "Breast cancer (Chin)", "Crohn (Burczynski)")
TICK_LABELS = ("Leukemia", "Ovarian", "Breast cancer\n(Chin)", "Crohn\n(Burczynski)")
MODELS = ("RF (scikit-learn)", "RF (Weka-inspired)", "RFMSU")
COLORS = ("#4C78A8", "#F58518", "#54A24B")
POSITIONS = np.arange(len(DATASETS))


NODES_MEAN = np.array([
    [9.533333333333333, 9.18, 8.966666666666667],
    [22.7, 22.293333333333333, 22.706666666666667],
    [15.32, 15.293333333333335, 14.766666666666666],
    [24.333333333333332, 23.486666666666668, 23.88],
])

NODES_STD = np.array([
    [0.09865765724632489, 0.15620499351813283, 0.3139001964531614],
    [0.9830564581955625, 0.9485427419643948, 0.8514301693816894],
    [0.6581793068761731, 0.9252747339754468, 0.6518691075157148],
    [1.2356914393704175, 0.8010826008180005, 0.9320944158184838],
])

LEAVES_MEAN = np.array([
    [5.266666666666667, 5.09, 4.983333333333333],
    [11.85, 11.646666666666667, 11.853333333333333],
    [8.16, 8.146666666666667, 7.883333333333333],
    [12.666666666666666, 12.243333333333334, 12.44],
])

LEAVES_STD = np.array([
    [0.04932882862316244, 0.07810249675906641, 0.1569500982265807],
    [0.49152822909778127, 0.4742713709821974, 0.4257150846908447],
    [0.32908965343808655, 0.4626373669877233, 0.3259345537578574],
    [0.6178457196852087, 0.40054130040900027, 0.4660472079092419],
])

ATTRIBUTES_MEAN = np.array([
    [4.266666666666667, 4.09, 3.983333333333333],
    [10.836666666666666, 10.636666666666667, 10.846666666666666],
    [7.153333333333333, 7.1433333333333335, 6.88],
    [11.663333333333334, 11.243333333333334, 11.44],
])

ATTRIBUTES_STD = np.array([
    [0.04932882862316244, 0.07810249675906641, 0.15695009822658082],
    [0.4972256362390551, 0.48418316093533637, 0.4314317249963585],
    [0.3308070938376824, 0.4637168676394395, 0.3315116890850159],
    [0.6208327740489656, 0.40054130040900027, 0.4660472079092419],
])

DEPTH_MEAN = np.array([
    [3.4333333333333336, 3.356666666666667, 3.39],
    [5.7, 5.79, 6.033333333333334],
    [4.6933333333333325, 4.826666666666666, 4.933333333333334],
    [5.543333333333333, 5.510000000000001, 5.883333333333333],
])

DEPTH_STD = np.array([
    [0.08144527815247098, 0.06658328118479404, 0.10440306508910546],
    [0.24515301344262536, 0.26664583251946755, 0.24785748593361728],
    [0.19655363983740756, 0.20428737928059398, 0.20984120980716195],
    [0.07505553499465152, 0.2007485989988475, 0.11846237095944553],
])

FOREST_ATTRIBUTES_MEAN = np.array([
    [399.0, 382.0, 346.6666666666667],
    [1025.3333333333333, 996.6666666666666, 961.6666666666666],
    [699.6666666666666, 694.6666666666666, 656.6666666666666],
    [1123.0, 1082.6666666666667, 1084.6666666666667],
])

FOREST_ATTRIBUTES_STD = np.array([
    [9.539392014169456, 7.211102550927978, 13.868429375143146],
    [44.071910933533765, 36.610563138708116, 35.795716689756794],
    [32.036437588054845, 39.42503434790302, 26.764404221527766],
    [54.58021619598075, 40.5010287935175, 45.003703551300454],
])


def plot_panel(ax, mean, std, title, ylabel):
    for index, (model, color) in enumerate(zip(MODELS, COLORS)):
        ax.bar(
            POSITIONS + (index - 1) * 0.25, mean[:, index], 0.23,
            yerr=std[:, index], capsize=3, label=model, color=color,
            error_kw={"elinewidth": 1},
        )
    ax.set_xticks(POSITIONS, TICK_LABELS)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)


def finish(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))


# %%
# Complexity per tree. Within each fold, the metrics are averaged over all
# 100 trees before the across-fold means and standard deviations are computed.
fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
plot_panel(axes[0, 0], NODES_MEAN, NODES_STD, "Nodes", "Nodes per tree")
plot_panel(axes[0, 1], LEAVES_MEAN, LEAVES_STD, "Leaves", "Leaves per tree")
plot_panel(
    axes[1, 0], ATTRIBUTES_MEAN, ATTRIBUTES_STD,
    "Distinct split features", "Features per tree",
)
plot_panel(axes[1, 1], DEPTH_MEAN, DEPTH_STD, "Maximum depth", "Edges")
finish(fig, axes[0, 0])

# %%
# Forest-wide feature usage. Each feature is counted at most once in the union
# of the split-feature sets of all trees. This is not a selected input subset.
fig_usage, ax_usage = plt.subplots(figsize=(8.5, 4.8))
plot_panel(
    ax_usage, FOREST_ATTRIBUTES_MEAN, FOREST_ATTRIBUTES_STD,
    "Distinct split features across the forest", "Features per forest",
)
finish(fig_usage, ax_usage)

for i, dataset in enumerate(DATASETS):
    print(f"\n{dataset}")
    for j, model in enumerate(MODELS):
        print(
            f"{model:22s} Nodes: {NODES_MEAN[i, j]:.2f} | "
            f"Leaves: {LEAVES_MEAN[i, j]:.2f} | "
            f"Features/tree: {ATTRIBUTES_MEAN[i, j]:.2f} | "
            f"Depth: {DEPTH_MEAN[i, j]:.2f} | "
            f"Features/forest: {FOREST_ATTRIBUTES_MEAN[i, j]:.2f}"
        )

# %%
# RFMSU uses fewer distinct forest-wide features than scikit-learn RF in all
# four datasets, but it does not always have fewer nodes or shallower trees.
# Against Weka-inspired RF the reduction in forest-wide feature usage occurs
# on three datasets. The Crohn forest-wide counts are almost identical.
# The complexity differences in this experiment are generally modest.


# Sphinx-Gallery captures the open figures on its non-interactive backend.
# When running the script locally with an interactive backend, display them.
if plt.get_backend().lower() != "agg":
    plt.show()
