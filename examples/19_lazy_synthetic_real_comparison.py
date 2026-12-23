"""
Lazy discretization across synthetic and real datasets
======================================================

Compare three matched synthetic problems (20, 100 and 300 predictors)
and four independent real datasets (7,129 to 22,283 predictors).
Only the synthetic series holds the sample size, signal predictors and
noise prefixes fixed. The real datasets vary in their sample sizes,
distributions and split paths; their results do not isolate the effect
of dimensionality. The two sets of measurements share the recorded
software environment, source fingerprints and benchmark configuration.

The recorded RFMSU 0.3.0.dev0 experiments used 100 trees, three
paired stratified folds, estimator seed 1, weighted bootstrap,
node-local rediscretization and one worker. This example reproduces
archived measurements without training any classifiers.
"""

# SPDX-License-Identifier: GPL-3.0-or-later
# Source: docs/benchmarks/lazy_discretization_real/fold_results.csv
# SHA256: 832c4c6dc62de375ec513f8b1808e62ee16680a2d24b803f04367d3b4e99a3b4
# Synthetic SHA256: af2ba011de5c58e9b6f88085bde1dd2c1a8ed99a9c7698c18962bcf1e4dcbb3a

import matplotlib.pyplot as plt
import numpy as np

LABELS = (
    "Synthetic (20)", "Synthetic (100)", "Synthetic (300)",
    "Leukemia (7,129)", "Ovarian (15,154)",
    "Breast cancer Chin (22,215)", "Crohn Burczynski (22,283)",
)

EAGER_SECONDS = np.array([
    [8.601121342973784, 8.027585659991018, 9.28593541297596],
    [32.182079797028564, 33.34738110500621, 36.663343247026205],
    [87.28279696597019, 89.2061124650063, 93.87304183800006],
    [672.0669744539773, 640.0201145519968, 660.4426593930111],
    [4360.724939232983, 3735.0527076509898, 4515.586675258004],
    [4254.850458877976, 4045.0146174519905, 5159.922413227032],
    [5750.6144958040095, 5296.422104091034, 5469.110977717035],
])

LAZY_SECONDS = np.array([
    [7.7606805469840765, 7.524357752001379, 8.4754318339983],
    [25.699957882985473, 30.041589367960114, 30.09178213897394],
    [61.32087584899273, 64.446249214001, 66.08040050801355],
    [253.81380939803785, 290.4138993959641, 344.4945589629933],
    [1864.1686552430037, 1285.444463175023, 2147.8850753949955],
    [2535.7856015430298, 2194.000068363035, 2873.688147649984],
    [2581.3653016170138, 2319.6985275020124, 2329.7404340099893],
])

EAGER_COLUMNS = np.array([
    [13480, 11360, 14160],
    [77700, 69700, 83500],
    [265500, 252600, 286200],
    [2937148, 3108244, 2944277],
    [16275396, 17487716, 16487552],
    [15083985, 16461315, 16305810],
    [26672751, 25068375, 27096128],
])

LAZY_COLUMNS = np.array([
    [7046, 6113, 7685],
    [22713, 24026, 27401],
    [50872, 49430, 56161],
    [147440, 162019, 208440],
    [453047, 415357, 443992],
    [672290, 653668, 864873],
    [976476, 830505, 846053],
])


# %%
# The y axis lists the observed cases rather than joining unrelated
# real datasets with a line. Each reduction uses the three-fold totals.
positions = np.arange(len(LABELS))
column_reduction = 100 * (
    1 - LAZY_COLUMNS.sum(axis=1) / EAGER_COLUMNS.sum(axis=1)
)
time_reduction = 100 * (
    1 - LAZY_SECONDS.sum(axis=1) / EAGER_SECONDS.sum(axis=1)
)
colors = ["#4C78A8"] * 3 + ["#F58518"] * 4
fig, axes = plt.subplots(
    1, 2, figsize=(11.2, 5.2), sharey=True, layout="constrained",
)
for ax, values, title in zip(
    axes, (column_reduction, time_reduction),
    ("Reduction in encoded columns", "Reduction in fit time"),
):
    ax.barh(positions, values, color=colors, height=0.55)
    for i, value in enumerate(values):
        ax.annotate(
            f"{value:.1f}%", (value, i), xytext=(4, 0),
            textcoords="offset points", va="center", fontsize=9,
        )
    ax.axhline(2.5, color="#999999", linewidth=1, linestyle="--")
    ax.set_xlim(0, 113)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel("Reduction (%)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
axes[0].set_yticks(positions, LABELS)
axes[0].invert_yaxis()
fig.suptitle("Synthetic (blue) and real (orange) benchmark cases")

# %%
for i, name in enumerate(LABELS):
    ratio = EAGER_SECONDS[i].sum() / LAZY_SECONDS[i].sum()
    print(
        f"{name}: {column_reduction[i]:.2f}% fewer columns, "
        f"{time_reduction[i]:.2f}% less fit time, {ratio:.2f}x"
    )

# %%
# These results motivate lazy node-local discretization in large feature
# spaces. They are descriptive and do not imply a universal speedup or
# general exact equivalence across all input configurations.

if plt.get_backend().lower() != "agg":
    plt.show()
