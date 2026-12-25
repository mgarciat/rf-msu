"""
Accelerating RFMSU with Fast2
=============================

Illustrate the four Fast2 optimizations using archived three-tree
paired measurements. The original Cython Fast remains the reference.
The five pilot datasets use identical partitions for both classifiers.
These are descriptive timings, not guarantees of speedup or a
substitute for the definitive real high-dimensional experiments.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
import matplotlib.pyplot as plt
import numpy as np

datasets = ["Iris", "Wine", "Breast Cancer", "Synthetic 100", "Synthetic 500"]
fast = np.array([0.100118402, 0.51553855, 0.778894702, 1.326037874, 1.98089892])
fast2 = np.array([0.098582478, 0.423461705, 0.620491459, 0.95233828, 1.214651726])

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
positions = np.arange(len(datasets))
axes[0].barh(positions - 0.18, fast, height=0.32, label="Fast", color="#4C78A8")
axes[0].barh(positions + 0.18, fast2, height=0.32, label="Fast2", color="#54A24B")
axes[0].set_xlabel("Total training time (seconds)")
axes[0].legend()
bars = axes[1].barh(positions, fast / fast2, color="#54A24B")
axes[1].bar_label(bars, fmt="%.2fx", padding=3)
axes[1].set_xlim(0, 2)
axes[1].axvline(1, color="0.5", linestyle="--")
axes[1].set_xlabel("Speedup relative to Fast")
for ax in axes:
    ax.set_yticks(positions, datasets)
    ax.invert_yaxis()
fig.suptitle("Fast2 pilot: 15/15 exact paired comparisons")
plt.show()
