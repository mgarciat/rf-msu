"""
Predictive and structural equivalence of RFMSU and RFMSU-LD
===========================================================

RFMSU-LD is a separate native and scikit-learn classifier that discretizes
only the columns requested by MSU at a given node. The benchmark compares
the original RFMSU and RFMSU-LD on ten numerical/categorical cases.

The archived experiment used RFMSU 0.3.0.dev0, 100 trees, three
shared stratified folds (CV seed 42), estimator seed 1, weighted bootstrap,
and node-local rediscretization. Both estimators used one worker. The
raw per-fold results, summary and experiment metadata are archived under
``docs/benchmarks/lazy_discretization/``. This example reproduces the recorded
measurements without training models during the documentation build.

The paired benchmark checked identical bootstrap indices and counts,
predicted labels, class probabilities, and recursive tree state.
A successful pair is recorded once in the CSV; the common accuracy
and structure below should not be interpreted as two independent estimates.
"""

# SPDX-License-Identifier: GPL-3.0-or-later
# Raw per-fold values from the archived CSV (LF-normalized).
# SHA256: af2ba011de5c58e9b6f88085bde1dd2c1a8ed99a9c7698c18962bcf1e4dcbb3a

import matplotlib.pyplot as plt
import numpy as np

LABELS = (
    "Iris", "Wine", "Breast cancer", "XOR (numeric)", "XOR (categorical)",
    "Conditional (numeric)", "Conditional (categorical)",
    "Synthetic (20)", "Synthetic (100)", "Synthetic (300)",
)

ACCURACY = np.array([
    [1.0, 0.94, 0.92],
    [0.9833333333333333, 1.0, 0.9661016949152542],
    [0.9578947368421052, 0.9421052631578948, 0.9682539682539683],
    [0.4925373134328358, 0.4925373134328358, 0.5],
    [1.0, 0.9701492537313433, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
    [0.88, 0.82, 0.92],
    [0.86, 0.84, 0.92],
    [0.82, 0.84, 0.86],
])

BALANCED_ACCURACY = np.array([
    [1.0, 0.9387254901960785, 0.9215686274509803],
    [0.9861111111111112, 1.0, 0.9685672514619883],
    [0.9550242632264173, 0.9225352112676056, 0.9659663865546219],
    [0.5, 0.5, 0.5],
    [1.0, 0.9705882352941176, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
    [0.88, 0.8200000000000001, 0.9230769230769231],
    [0.8600000000000001, 0.8400000000000001, 0.9230769230769231],
    [0.8200000000000001, 0.84, 0.8637820512820513],
])

NODES = np.array([
    [8.26, 7.12, 6.32],
    [13.5, 14.32, 13.34],
    [20.76, 18.5, 23.22],
    [1.0, 1.0, 1.0],
    [48.08, 48.82, 42.88],
    [11.0, 11.0, 11.0],
    [48.52, 58.9, 55.88],
    [11.6, 9.4, 11.54],
    [14.64, 12.44, 15.3],
    [17.4, 16.32, 18.64],
])

LEAVES = np.array([
    [4.63, 4.06, 3.66],
    [7.25, 7.66, 7.17],
    [10.88, 9.75, 12.11],
    [1.0, 1.0, 1.0],
    [24.54, 24.91, 21.94],
    [6.0, 6.0, 6.0],
    [24.76, 29.95, 28.44],
    [6.3, 5.2, 6.27],
    [7.82, 6.72, 8.15],
    [9.2, 8.66, 9.82],
])

ATTRIBUTES = np.array([
    [2.26, 1.99, 1.64],
    [4.98, 5.2, 4.83],
    [8.25, 7.37, 9.13],
    [0.0, 0.0, 0.0],
    [5.8, 5.84, 5.43],
    [3.0, 3.0, 3.0],
    [6.53, 6.58, 6.56],
    [4.61, 3.47, 4.52],
    [6.35, 5.19, 6.72],
    [7.92, 7.38, 8.58],
])

DEPTH = np.array([
    [3.43, 3.0, 2.55],
    [4.1, 4.33, 4.0],
    [5.56, 5.5, 5.67],
    [0.0, 0.0, 0.0],
    [5.68, 5.77, 5.41],
    [3.0, 3.0, 3.0],
    [6.36, 6.49, 6.44],
    [4.21, 3.58, 4.2],
    [5.07, 4.57, 5.19],
    [5.79, 5.65, 6.08],
])

MAX_PROBABILITY_DIFFERENCE = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
])

TREES_IDENTICAL = np.array([
    [True, True, True],
    [True, True, True],
    [True, True, True],
    [True, True, True],
    [True, True, True],
    [True, True, True],
    [True, True, True],
    [True, True, True],
    [True, True, True],
    [True, True, True],
], dtype=bool)


# %%
# Common predictive performance, with sample standard deviations across
# three test folds. The entire descriptive error bar is retained.
positions = np.arange(len(LABELS))
fig, ax = plt.subplots(figsize=(9.0, 6.0), layout="constrained")
for data, offset, color, marker, label in (
    (ACCURACY, -0.13, "#4C78A8", "o", "Accuracy"),
    (BALANCED_ACCURACY, 0.13, "#F58518", "s", "Balanced accuracy"),
):
    ax.errorbar(
        data.mean(axis=1), positions + offset, xerr=data.std(axis=1, ddof=1),
        fmt=marker, capsize=3, color=color, label=label,
    )
ax.set_yticks(positions, LABELS)
ax.invert_yaxis()
ax.set_xlim(0, 1.08)
ax.set_xticks(np.linspace(0, 1, 6))
ax.set_xlabel("Common score for both classifiers")
ax.grid(axis="x", alpha=0.25)
ax.set_title("Exactly matching predictions in the recorded benchmark")
ax.legend(loc="lower left", frameon=False)

# %%
# Structural statistics are common to both methods. Error bars describe
# variation among the per-fold means across the three fitted forests.
fig, axes = plt.subplots(
    2, 2, figsize=(11.0, 7.6), sharey=True, layout="constrained",
)
for ax, data, title in zip(
    axes.flat,
    (NODES, LEAVES, ATTRIBUTES, DEPTH),
    ("Nodes", "Leaves", "Distinct features", "Depth"),
):
    ax.errorbar(
        data.mean(axis=1), positions, xerr=data.std(axis=1, ddof=1),
        fmt="o", color="#4C78A8", capsize=3,
    )
    ax.set_yticks(positions, LABELS)
    ax.set_title(title)
    ax.set_xlim(left=-0.02 * (data.mean(axis=1) + data.std(axis=1, ddof=1)).max())
    ax.set_xlabel("Mean per tree")
    ax.grid(axis="x", alpha=0.25)
axes[0, 0].invert_yaxis()
fig.suptitle("Identical tree complexity for RFMSU and RFMSU-LD")

# %%
# These assertions check the archived outcomes, not a new model fit.
assert np.all(MAX_PROBABILITY_DIFFERENCE == 0.0)
assert np.all(TREES_IDENTICAL)
print(f"Exactly matching pairs: {TREES_IDENTICAL.sum()}/{TREES_IDENTICAL.size}")
print(f"Maximum probability difference: {MAX_PROBABILITY_DIFFERENCE.max()}")
for i, name in enumerate(LABELS):
    print(
        f"{name}: accuracy {ACCURACY[i].mean():.3f} "
        f"+/- {ACCURACY[i].std(ddof=1):.3f} | balanced accuracy "
        f"{BALANCED_ACCURACY[i].mean():.3f} "
        f"+/- {BALANCED_ACCURACY[i].std(ddof=1):.3f} | "
        f"nodes {NODES[i].mean():.2f}, leaves {LEAVES[i].mean():.2f}, "
        f"features/tree {ATTRIBUTES[i].mean():.2f}, depth {DEPTH[i].mean():.2f}"
    )

# %%
# Binary numerical XOR has balanced accuracy 0.5 in this experiment,
# whereas categorical XOR is close to 1. The optimization preserves that
# feature-representation effect rather than resolving the underlying
# split-selection limitation. All 30 pairs have identical checked recursive
# tree state and probabilities. This evidence is limited to the tested
# configurations; it is not a proof of equivalence for every possible input.

if plt.get_backend().lower() != "agg":
    plt.show()
