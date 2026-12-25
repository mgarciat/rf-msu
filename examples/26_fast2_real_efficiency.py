"""
Training efficiency of Fast2 on real high-dimensional data
==========================================================

Compare Fast and Fast2 on four real datasets with 100 trees, three
paired stratified folds, weighted bootstrap and unlimited depth.
The plots reproduce the maintainer's archived fit times, without
training or loading the external datasets.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
# Source: docs/benchmarks/fast2_maintainer/summary.csv
# SHA-256: c2f9871c207b484ec6694aed731ba7c9298ee041f82cb954f5d839d1cdfa28ae

import matplotlib.pyplot as plt
import numpy as np

datasets = ["Leukemia", "Ovarian", "Breast Cancer Chin", "Crohn Burczynski"]
fast = np.array(
    [191.70462392899208, 878.3768796031363, 1082.338009602856, 1241.2184814208886]
)
fast2 = np.array(
    [105.87474993709475, 528.2241084330017, 530.1870359710883, 568.266748007969]
)
ratios = fast / fast2
pos = np.arange(len(datasets))
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
axes[0].barh(pos - 0.18, fast / 60, height=0.32, color="#4C78A8", label="Fast")
axes[0].barh(pos + 0.18, fast2 / 60, height=0.32, color="#54A24B", label="Fast2")
axes[0].set_xlabel("Total fit time (minutes)")
axes[0].legend()
bars = axes[1].barh(pos, ratios, color="#54A24B")
axes[1].bar_label(bars, fmt="%.2fx", padding=4)
axes[1].axvline(1, color="0.5", linestyle="--")
axes[1].set_xlim(0, ratios.max() * 1.24)
axes[1].set_xlabel("Speedup relative to Fast")
for ax in axes:
    ax.set_yticks(pos, datasets)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
fig.suptitle(
    f"100 trees: {100 * (1 - fast2.sum() / fast.sum()):.2f}% less fit time overall"
)
plt.show()
