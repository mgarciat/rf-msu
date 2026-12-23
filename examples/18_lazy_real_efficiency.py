"""
Computational efficiency of RFMSU-LD on real datasets
=====================================================

Compare recorded wall-clock fit times and feature-node encoding counts for
RFMSU and RFMSU-LD on four real high-dimensional datasets. The timed fits
were sequential with alternating model order and counting instrumentation.
The fit-time ratios use sums over the three folds. Counts include repeated
encodings at different nodes and trees, not distinct input features.
Absolute times depend on the execution environment.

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

EAGER_SECONDS = np.array([
    [672.0669744539773, 640.0201145519968, 660.4426593930111],
    [4360.724939232983, 3735.0527076509898, 4515.586675258004],
    [4254.850458877976, 4045.0146174519905, 5159.922413227032],
    [5750.6144958040095, 5296.422104091034, 5469.110977717035],
])

LAZY_SECONDS = np.array([
    [253.81380939803785, 290.4138993959641, 344.4945589629933],
    [1864.1686552430037, 1285.444463175023, 2147.8850753949955],
    [2535.7856015430298, 2194.000068363035, 2873.688147649984],
    [2581.3653016170138, 2319.6985275020124, 2329.7404340099893],
])

EAGER_COLUMNS = np.array([
    [2937148, 3108244, 2944277],
    [16275396, 17487716, 16487552],
    [15083985, 16461315, 16305810],
    [26672751, 25068375, 27096128],
])

LAZY_COLUMNS = np.array([
    [147440, 162019, 208440],
    [453047, 415357, 443992],
    [672290, 653668, 864873],
    [976476, 830505, 846053],
])


# %%
# Time in minutes, means and sample SDs over the three folds.
positions = np.arange(len(LABELS))
speedup = EAGER_SECONDS.sum(axis=1) / LAZY_SECONDS.sum(axis=1)
fig, axes = plt.subplots(
    1, 2, figsize=(10.5, 4.1), sharey=True, layout="constrained",
)
for data, offset, color, marker, label in (
    (EAGER_SECONDS, -0.13, "#4C78A8", "o", "RFMSU"),
    (LAZY_SECONDS, 0.13, "#F58518", "s", "RFMSU-LD"),
):
    axes[0].errorbar(
        data.mean(axis=1) / 60, positions + offset,
        xerr=data.std(axis=1, ddof=1) / 60,
        fmt=marker, capsize=3, color=color, label=label,
    )
axes[0].set_yticks(positions, LABELS)
axes[0].invert_yaxis()
axes[0].set_xlabel("Mean fit time per fold (min)")
axes[0].set_xlim(left=0)
axes[0].legend(loc="upper right", frameon=False)

axes[1].axvline(1, color="#666666", linestyle="--", linewidth=1)
for i, ratio in enumerate(speedup):
    axes[1].plot([1, ratio], [i, i], color="#F58518", linewidth=2)
    axes[1].scatter(ratio, i, color="#F58518", zorder=3)
    axes[1].annotate(
        f"{ratio:.2f}x", (ratio, i), xytext=(6, 0),
        textcoords="offset points", va="center",
    )
axes[1].set_xlim(0.9, speedup.max() + 0.3)
axes[1].set_xlabel("RFMSU / RFMSU-LD fit-time ratio")
for ax in axes:
    ax.grid(axis="x", alpha=0.25)
fig.suptitle("Paired training-time comparison")

# %%
# Count encodings across all folds and trees. Both axes describe counts,
# not peak memory or the number of unique variables.
eager = EAGER_COLUMNS.sum(axis=1)
lazy = LAZY_COLUMNS.sum(axis=1)
fig, ax = plt.subplots(figsize=(9.2, 4.3), layout="constrained")
for count, offset, color, marker, label in (
    (eager, -0.12, "#4C78A8", "o", "RFMSU"),
    (lazy, 0.12, "#F58518", "s", "RFMSU-LD"),
):
    ax.scatter(count, positions + offset, color=color, marker=marker, label=label)
for i, (a, b) in enumerate(zip(eager, lazy)):
    ax.plot([b, a], [i + 0.12, i - 0.12], color="#AAAAAA", zorder=0)
    ax.annotate(
        f"{100 * (1 - b / a):.2f}% fewer", (np.sqrt(a * b), i),
        xytext=(0, 9), textcoords="offset points", ha="center",
    )
ax.set_yticks(positions, LABELS)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Encoded feature-node combinations (total, log scale)")
ax.set_title("Reduction of node-local discretization work")
ax.legend(loc="upper right", frameon=False)
ax.grid(axis="x", alpha=0.25)

# %%
for i, label in enumerate(LABELS):
    time_reduction = 100 * (1 - LAZY_SECONDS[i].sum() / EAGER_SECONDS[i].sum())
    print(
        f"{label}: {speedup[i]:.2f}x, {time_reduction:.2f}% less fit time; "
        f"{eager[i]:,} -> {lazy[i]:,} columns "
        f"({100 * (1 - lazy[i] / eager[i]):.2f}% fewer)"
    )
total_eager = EAGER_SECONDS.sum()
total_lazy = LAZY_SECONDS.sum()
print(f"Total fit hours: {total_eager / 3600:.2f} -> {total_lazy / 3600:.2f}")
print(f"Overall fit-time ratio: {total_eager / total_lazy:.2f}x")
print(f"Overall fit-time reduction: {100 * (1 - total_lazy / total_eager):.2f}%")
print(f"Overall column reduction: {100 * (1 - lazy.sum() / eager.sum()):.2f}%")

if plt.get_backend().lower() != "agg":
    plt.show()
