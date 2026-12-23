"""
Predictive and structural equivalence on real high-dimensional data
===================================================================

Compare original RFMSU and RFMSU-LD on four real datasets with 7,129 to
22,283 numerical predictors. The paired benchmark verified common
predictions, probability vectors, bootstrap indices/counts, and recursive
tree state. Accuracy and tree complexity are common to both methods.
Error bars show sample standard deviations across three folds, not
confidence intervals. Exact agreement is limited to the tested cases.

The recorded RFMSU 0.3.0.dev0 experiments used 100 trees, three
paired stratified folds, estimator seed 1, weighted bootstrap,
node-local rediscretization and one worker. This example reproduces
archived measurements without training any classifiers.
"""

# SPDX-License-Identifier: GPL-3.0-or-later
# Source: docs/benchmarks/lazy_discretization_real/fold_results.csv
# SHA256: 832c4c6dc62de375ec513f8b1808e62ee16680a2d24b803f04367d3b4e99a3b4

import matplotlib.pyplot as plt
import numpy as np

LABELS = (
    "Leukemia", "Ovarian", "Breast cancer Chin", "Crohn Burczynski",
)

ACCURACY = np.array([
    [0.9583333333333334, 0.9583333333333334, 1.0],
    [0.9411764705882353, 0.9761904761904762, 0.9523809523809523],
    [0.8, 0.8974358974358975, 0.8974358974358975],
    [0.7674418604651163, 0.7619047619047619, 0.8809523809523809],
])

BALANCED_ACCURACY = np.array([
    [0.9375, 0.9375, 1.0],
    [0.9193548387096775, 0.9666666666666667, 0.9407407407407408],
    [0.7333333333333334, 0.8885714285714286, 0.8571428571428572],
    [0.6632275132275133, 0.7013366750208855, 0.8166666666666668],
])

NODES = np.array([
    [8.86, 9.32, 8.72],
    [22.1, 23.68, 22.34],
    [14.04, 15.3, 14.96],
    [24.16, 22.84, 24.64],
])

LEAVES = np.array([
    [4.93, 5.16, 4.86],
    [11.55, 12.34, 11.67],
    [7.52, 8.15, 7.98],
    [12.58, 11.92, 12.82],
])

ATTRIBUTES = np.array([
    [3.93, 4.16, 3.86],
    [10.54, 11.34, 10.66],
    [6.51, 7.15, 6.98],
    [11.58, 10.92, 11.82],
])

DEPTH = np.array([
    [3.32, 3.51, 3.34],
    [5.75, 6.21, 6.14],
    [4.86, 5.17, 4.77],
    [5.82, 5.81, 6.02],
])

FOREST_ATTRIBUTES = np.array([
    [343, 362, 335],
    [941, 1003, 941],
    [628, 681, 661],
    [1100, 1034, 1120],
])

MAX_PROBABILITY_DIFFERENCE = np.array([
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
])


# %%
# Paired performance is shown once because both variants agree exactly.
positions = np.arange(len(LABELS))
fig, ax = plt.subplots(figsize=(8.8, 3.8), layout="constrained")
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
ax.set_title("Matching predictions on real high-dimensional datasets")
ax.legend(loc="lower left", frameon=False)

# %%
# Complexity: averages per tree within each fitted forest, then across folds.
fig, axes = plt.subplots(
    2, 2, figsize=(10.5, 6.0), sharey=True, layout="constrained",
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
    ax.set_xlim(left=0)
    ax.set_xlabel("Mean per tree")
    ax.grid(axis="x", alpha=0.25)
axes[0, 0].invert_yaxis()
fig.suptitle("Common tree complexity for RFMSU and RFMSU-LD")

# %%
# Check the recorded outcomes, not a new fit.
assert np.all(MAX_PROBABILITY_DIFFERENCE == 0)
assert np.all(TREES_IDENTICAL)
print(f"Exactly matching pairs: {TREES_IDENTICAL.sum()}/{TREES_IDENTICAL.size}")
print(f"Maximum probability difference: {MAX_PROBABILITY_DIFFERENCE.max()}")
for i, label in enumerate(LABELS):
    print(
        f"{label}: accuracy {ACCURACY[i].mean():.3f} "
        f"+/- {ACCURACY[i].std(ddof=1):.3f} | balanced accuracy "
        f"{BALANCED_ACCURACY[i].mean():.3f} "
        f"+/- {BALANCED_ACCURACY[i].std(ddof=1):.3f} | "
        f"nodes {NODES[i].mean():.2f}, leaves {LEAVES[i].mean():.2f}, "
        f"features/tree {ATTRIBUTES[i].mean():.2f}, depth {DEPTH[i].mean():.2f}, "
        f"distinct features/forest {FOREST_ATTRIBUTES[i].mean():.2f}"
    )

if plt.get_backend().lower() != "agg":
    plt.show()
