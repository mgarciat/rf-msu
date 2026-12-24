"""
Training efficiency of optimized RFMSU (100 trees)
==================================================

Compare paired training times and relative speedups for six datasets.
The two synthetic cases use sample bootstrap and depth four, while
the four real datasets use weighted bootstrap and unlimited depth.
The figures use archived three-fold sums; they do not train models.
Absolute timings are environment-dependent.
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

speedup = fit_seconds[:, :1] / fit_seconds
for subset, divisor, unit, title in (
    (slice(0, 2), 1, "seconds", "Synthetic datasets"),
    (slice(2, 6), 60, "minutes", "Real high-dimensional datasets"),
):
    names = datasets[subset]
    values = fit_seconds[subset] / divisor
    ratios = speedup[subset]
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 2 + 1.15 * len(names)), layout="constrained"
    )
    position = np.arange(len(names))
    for j, (model, color) in enumerate(zip(models, colors)):
        y = position + (j - 1.5) * 0.19
        axes[0].barh(y, values[:, j], height=0.17, color=color, label=model)
        bars = axes[1].barh(y, ratios[:, j], height=0.17, color=color)
        axes[1].bar_label(bars, fmt="%.2fx", padding=3, fontsize=8)
    for ax in axes:
        ax.set_yticks(position, names)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_xlabel(f"Total fit time ({unit})")
    axes[1].set_xlabel("Speedup vs. RFMSULD")
    axes[1].axvline(1, ls="--", color="0.5", lw=1)
    axes[1].set_xlim(0, ratios.max() * 1.24)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
    fig.suptitle(f"{title} — 100 trees, 3 paired folds")
plt.show()
