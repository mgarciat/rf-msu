"""
Exact recorded equivalence of Fast and Fast2
============================================

All 39 pairs in the maintainer's benchmark use the Fast2 numeric
route and match the recorded structure, class probabilities,
predictions, bootstrap, importance, OOB outcomes and metrics.
The four real datasets have one common accuracy and balanced
accuracy per fold for both variants. These are archived observations,
not a new fit or a proof of equality for every possible input.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
# Source: docs/benchmarks/fast2_maintainer/fold_results.csv
# SHA-256: c8d09c2cade300598ac710853bd4d9409a1e3b0aa8a16a88582142f40616c195

import matplotlib.pyplot as plt
import numpy as np

protocols = [
    "3 trees (sample)",
    "100 trees (sample)",
    "100 trees (weighted, synthetic)",
    "100 trees (weighted, real)",
]
pairs = np.array([15, 6, 6, 12])
datasets = ["Leukemia", "Ovarian", "Breast Cancer Chin", "Crohn Burczynski"]
accuracy = np.array(
    [0.9444444444444444, 0.9685340802987862, 0.8811965811965812, 0.7796234772978959]
)
balanced = np.array(
    [0.9212962962962963, 0.958920748705695, 0.8461904761904762, 0.6909171075837743]
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
pos = np.arange(len(protocols))
bars = axes[0].barh(pos, pairs, color="#54A24B")
axes[0].bar_label(bars, labels=[f"{n}/{n}" for n in pairs], padding=3)
axes[0].set_yticks(pos, protocols)
axes[0].set_xlim(0, 18)
axes[0].set_xlabel("Exact pairs / total pairs")
axes[0].set_title("All recorded checks agree")
pos = np.arange(len(datasets))
axes[1].barh(pos - 0.18, accuracy, height=0.32, color="#4C78A8", label="Accuracy")
axes[1].barh(
    pos + 0.18, balanced, height=0.32, color="#F58518", label="Balanced accuracy"
)
axes[1].set_yticks(pos, datasets)
axes[1].set_xlim(0, 1.04)
axes[1].set_xlabel("Shared mean test score")
axes[1].set_title("100-tree real-data experiment")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
for ax in axes:
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
fig.suptitle("39/39 exact pairs; maximum probability difference = 0")
plt.show()
