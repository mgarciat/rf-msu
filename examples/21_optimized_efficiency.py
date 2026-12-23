"""
Computational efficiency of the optimized RFMSU variants
========================================================

Paired archive of a development-source benchmark (0.4.0.dev0):
10 trees, 3 stratified folds, k=13, max depth 4, local discretization,
sample bootstrap and one worker. All 27 comparisons with RFMSU-LD
matched exactly; the maximum probability difference was zero.

Times are summed across the three folds. These are measurements on
one environment, not universal promises of acceleration. No external
data, compilation or retraining is needed to reproduce the plots.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
# Source: docs/benchmarks/optimized_variants/summary.csv
# SHA256: 061a6435ec376eb30d345b057bf3ea95f551dbcc63906fef2707fc3ee710b8a8

import matplotlib.pyplot as plt
import numpy as np

DATASETS = ("Leukemia (72 x 7129)", "Synthetic (100 x 500)", "Synthetic (500 x 1000)")
MODELS = ("RFMSU-LD", "RFMSU-OPT", "RFMSU-OPT-CY", "RFMSU-OPT-CY-Fast")
COLORS = ("#4C78A8", "#72B7B2", "#F58518", "#54A24B")

SECONDS = np.array([
    [126.53167803299993, 27.87787335899975, 26.637860588999956, 15.895864961000143],
    [14.938184919999912, 10.89609190599981, 10.137332103999825, 6.04754650599989],
    [65.63370061700016, 50.29755954500001, 39.434258666000005, 13.466831500000126],
])
ACCURACY = np.array([0.8472222222222222, 0.8116458704694, 0.9739557030517279])

speedup = SECONDS[:, :1] / SECONDS
positions = np.arange(len(DATASETS))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
width = 0.19
for i, (model, color) in enumerate(zip(MODELS, COLORS)):
    offset = (i - 1.5) * width
    axes[0].barh(positions + offset, SECONDS[:, i], width, color=color, label=model)
    bars = axes[1].barh(positions + offset, speedup[:, i], width, color=color)
    axes[1].bar_label(bars, fmt="%.2fx", padding=3, fontsize=8)
axes[0].set_yticks(positions, DATASETS)
axes[1].set_yticks(positions, [""] * len(DATASETS))
for ax in axes:
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
axes[0].set_xlabel("Total training time over three folds (s)")
axes[0].legend(loc="lower right", fontsize=8, frameon=False)
axes[1].axvline(1, color="#666666", linestyle="--", linewidth=1)
axes[1].set_xlim(0, speedup.max() * 1.23)
axes[1].set_xlabel("Training speedup relative to RFMSU-LD")
fig.suptitle("RFMSU 0.4.0.dev0: exact agreement in all 27 paired comparisons")
plt.show()

for name, acc in zip(DATASETS, ACCURACY):
    print(f"{name}: all models mean accuracy={acc:.4f}, max probability difference=0")
