"""
Effect of dimensionality on lazy MSU discretization
===================================================

Study the synthetic series with 150 observations, shared signal and labels,
and 20, 100 and 300 predictors. Ten signal predictors (six informative and
four redundant) are held constant and independent noise columns are
appended as in example 08.

The archived experiment used RFMSU 0.3.0.dev0, 100 trees, three
shared stratified folds (CV seed 42), estimator seed 1, weighted bootstrap,
and node-local rediscretization. Both estimators used one worker. The
raw per-fold results, summary and experiment metadata are archived under
``docs/benchmarks/lazy_discretization/``. This example reproduces the recorded
measurements without training models during the documentation build.

A column count records each feature encoded at a node, summed over all
nodes and trees. These are not distinct features in the input or memory
measurements. The four large external ARFF datasets are not included
in this experiment.
"""

# SPDX-License-Identifier: GPL-3.0-or-later
# Raw per-fold values from the archived CSV (LF-normalized).
# SHA256: af2ba011de5c58e9b6f88085bde1dd2c1a8ed99a9c7698c18962bcf1e4dcbb3a

import matplotlib.pyplot as plt
import numpy as np

DIMENSIONS = np.array([20, 100, 300])

EAGER_COLUMNS = np.array([
    [13480, 11360, 14160],
    [77700, 69700, 83500],
    [265500, 252600, 286200],
])

LAZY_COLUMNS = np.array([
    [7046, 6113, 7685],
    [22713, 24026, 27401],
    [50872, 49430, 56161],
])

EAGER_SECONDS = np.array([
    [8.601121342973784, 8.027585659991018, 9.28593541297596],
    [32.182079797028564, 33.34738110500621, 36.663343247026205],
    [87.28279696597019, 89.2061124650063, 93.87304183800006],
])

LAZY_SECONDS = np.array([
    [7.7606805469840765, 7.524357752001379, 8.4754318339983],
    [25.699957882985473, 30.041589367960114, 30.09178213897394],
    [61.32087584899273, 64.446249214001, 66.08040050801355],
])


# %%
# Aggregate counts across the three folds. Ratios are computed from
# sums, not unweighted averages of fold percentages.
eager = EAGER_COLUMNS.sum(axis=1)
lazy = LAZY_COLUMNS.sum(axis=1)
column_reduction = 100 * (1 - lazy / eager)
time_reduction = 100 * (1 - LAZY_SECONDS.sum(axis=1) / EAGER_SECONDS.sum(axis=1))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), layout="constrained")
axes[0].plot(
    DIMENSIONS, eager, "o-", color="#4C78A8", label="RFMSU",
)
axes[0].plot(
    DIMENSIONS, lazy, "s-", color="#F58518", label="RFMSU-LD",
)
axes[0].set_yscale("log")
axes[0].set_yticks(
    [20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000],
    ["20k", "50k", "100k", "200k", "500k", "1M"],
)
axes[0].set_ylabel("Encoded feature-node combinations (total, log scale)")
axes[0].legend(frameon=False)
axes[1].plot(
    DIMENSIONS, column_reduction, "o-", color="#54A24B",
    label="Column-count reduction",
)
axes[1].plot(
    DIMENSIONS, time_reduction, "s-", color="#F58518",
    label="Fit-time reduction",
)
for reduction in (column_reduction, time_reduction):
    for x, y in zip(DIMENSIONS, reduction):
        axes[1].annotate(
            f"{y:.1f}%", (x, y), xytext=(0, 6), ha="center",
            textcoords="offset points", fontsize=9,
        )
axes[1].set_ylim(0, 100)
axes[1].set_ylabel("Reduction (%)")
axes[1].legend(loc="lower right", frameon=False)
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(DIMENSIONS, [str(d) for d in DIMENSIONS])
    ax.minorticks_off()
    ax.set_xlabel("Number of input features")
    ax.grid(axis="y", alpha=0.25)
fig.suptitle("Increasing dimensionality with matched signal and noise prefixes")

# %%
for i, dimension in enumerate(DIMENSIONS):
    print(
        f"{dimension} features: {eager[i]:,} -> {lazy[i]:,} encoded columns | "
        f"{column_reduction[i]:.2f}% fewer columns | "
        f"{time_reduction[i]:.2f}% less fit time"
    )

# %%
# For this series the column-count reduction rises with dimensionality,
# from about 47% to 81%, while the training-time reduction rises from
# about 8% to 29%. These observations motivate the pending experiment
# on real high-dimensional data; they do not establish universal scaling.

if plt.get_backend().lower() != "agg":
    plt.show()
