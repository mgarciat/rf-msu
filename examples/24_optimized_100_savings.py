"""
Aggregate training-time savings on real datasets
================================================

Compare the sum of 12 real-data fold fit times per model and
the percentage reduction relative to RFMSULD. Aggregate speedup is a
ratio of sums, not the mean of individual speedups. The synthetic
experiments are excluded because they use a different protocol.
No new training is required to reproduce the figures.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
# Data from docs/benchmarks/optimized_variants_100/summary.csv.
# SHA-256: aeedfa24867bc082b9c3310be7cce11b17240f8149eee96d9788cfa26a48580e

import matplotlib.pyplot as plt
import numpy as np

datasets = [
    "Synthetic 100",
    "Synthetic 500",
    "Leukemia",
    "Ovarian",
    "Breast Cancer Chin",
    "Crohn Burczynski",
]
models = ["RFMSULD", "RFMSUOPT", "RFMSUOPTCY", "RFMSUOPTCYFast"]
colors = ["#4C78A8", "#72B7B2", "#F58518", "#54A24B"]
fit_seconds = np.array(
    [
        [65.56971189007163, 56.485686688974965, 48.65864409995265, 27.539446804090403],
        [357.70233731000917, 228.67352773598395, 216.28583069506567, 79.0439624330611],
        [1609.874982466048, 276.78136954206275, 239.90218544303207, 173.6182492710068],
        [8285.433491846023, 2011.426134455949, 1725.0670112800435, 1109.3329472460318],
        [10153.198157077015, 2174.001663872972, 1880.3312531140982, 1341.1802228390006],
        [9178.393111403042, 2135.273354901001, 1981.200420348032, 1511.1950341739575],
    ]
)

real_times = fit_seconds[2:]
totals = real_times.sum(axis=0) / 3600
reductions = 100 * (1 - real_times / real_times[:, :1])

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
bars = axes[0].barh(models, totals, color=colors)
axes[0].invert_yaxis()
axes[0].bar_label(bars, labels=[f"{v:.2f} h" for v in totals], padding=3)
axes[0].set_xlim(0, totals.max() * 1.24)
axes[0].set_xlabel("Total fit time (hours), 4 real datasets")
axes[0].set_title("Accumulated training time")

y = np.arange(len(datasets[2:]))
for j in range(1, 4):
    bars = axes[1].barh(
        y + (j - 2) * 0.22,
        reductions[:, j],
        height=0.2,
        label=models[j],
        color=colors[j],
    )
    axes[1].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
axes[1].set_yticks(y, datasets[2:])
axes[1].invert_yaxis()
axes[1].set_xlim(0, 110)
axes[1].set_xlabel("Reduction in fit time (%)")
axes[1].set_title("Time saved relative to LD")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
for ax in axes:
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
fig.suptitle(
    f"CY-Fast: {totals[0] / totals[3]:.2f}x aggregate speedup, "
    f"{totals[0] - totals[3]:.2f} hours saved"
)
plt.show()
