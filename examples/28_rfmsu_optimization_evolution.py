"""
Evolution of RFMSU optimization
===============================

Compare all six RFMSU variants across three separately archived
experiments on the same four real datasets. Each panel normalizes to
the baseline fitted in that experiment, using the ratio of summed
fit times. The development versions, folds and numerical environments
are not all identical. Do not combine the ratios or interpret them
as one head-to-head six-model benchmark.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
# Sources: docs/benchmarks/{lazy_discretization_real,optimized_variants_100,
# fast2_maintainer}/summary.csv. Each panel uses only its own archive.

import matplotlib.pyplot as plt
import numpy as np

stages = [
    (
        "0.3.0.dev0 — lazy discretization",
        ["RFMSU", "LD"],
        [44559.82913771004, 21020.49854225508],
    ),
    (
        "0.4.0.dev0 — optimized variants",
        ["LD", "OPT", "CY", "Fast"],
        [29226.899742792128, 6597.482522771985, 5826.500870185206, 4135.326453529997],
    ),
    (
        "0.5.0.dev0 — Fast2",
        ["Fast", "Fast2"],
        [3393.637994555873, 1732.552642349154],
    ),
]
colors = {
    "RFMSU": "#6B7280",
    "LD": "#4C78A8",
    "OPT": "#72B7B2",
    "CY": "#F58518",
    "Fast": "#54A24B",
    "Fast2": "#2E7D32",
}
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
for ax, (title, names, times) in zip(axes, stages):
    times = np.asarray(times)
    ratios = times[0] / times
    pos = np.arange(len(names))
    bars = ax.barh(pos, ratios, color=[colors[n] for n in names])
    ax.bar_label(bars, fmt="%.2fx", padding=3)
    ax.set_yticks(pos, names)
    ax.invert_yaxis()
    ax.axvline(1, color="0.5", linestyle="--")
    ax.set_xlim(0, ratios.max() * 1.32)
    ax.set_xlabel(f"Speedup vs. {names[0]}")
    ax.set_title(title, fontsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
fig.suptitle("Three independent paired studies — not a cumulative speedup")
plt.show()
