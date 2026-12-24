"""
Exact agreement of optimized RFMSU (100 trees)
==============================================

All 54 optimized-versus-LD comparisons matched exactly in the
recorded predictive, structural, bootstrap, importance and OOB checks.
Every recorded maximum absolute probability difference is zero.
The shared performance is shown once, rather than duplicating four
identical sets of bars. This archive is evidence for the tested
configurations, not a guarantee of universal floating-point equality.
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

accuracy = np.array(
    [
        1.0,
        1.0,
        0.9444444444444444,
        0.9685340802987862,
        0.8811965811965812,
        0.7796234772978959,
    ]
)
balanced = np.array(
    [
        1.0,
        1.0,
        0.9212962962962963,
        0.958920748705695,
        0.8461904761904762,
        0.6909171075837743,
    ]
)
exact_pairs = np.array(
    [[3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]]
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
y = np.arange(len(datasets))
axes[0].barh(y - 0.16, accuracy, height=0.29, label="Accuracy", color="#4C78A8")
axes[0].barh(
    y + 0.16, balanced, height=0.29, label="Balanced accuracy", color="#F58518"
)
axes[0].set_yticks(y, datasets)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 1.05)
axes[0].set_xlabel("Mean test score across 3 folds")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
axes[0].set_title("Shared predictive performance")
axes[0].grid(axis="x", alpha=0.2)
axes[0].set_axisbelow(True)

axes[1].imshow(exact_pairs, vmin=0, vmax=3, cmap="Greens", aspect="auto")
axes[1].set_xticks(range(3), ["OPT", "OPTCY", "OPTCYFast"])
axes[1].set_yticks(y, datasets)
axes[1].set_title("Exact matches vs. RFMSULD (54/54)")
for i, j in np.ndindex(exact_pairs.shape):
    axes[1].text(
        j,
        i,
        f"{exact_pairs[i, j]}/3",
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
    )
axes[1].set_xlabel("Maximum recorded probability difference: 0.0")
fig.suptitle("RFMSU optimized variants — archived results")
plt.show()
