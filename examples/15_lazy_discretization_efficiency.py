"""
Training efficiency of RFMSU and RFMSU-LD
=========================================

Compare fit times of the original RFMSU and its lazy-discretization variant
on the same ten scenarios. The fits were sequential, with alternating model
order across folds, and included column-count instrumentation.

The archived experiment used RFMSU 0.3.0.dev0, 100 trees, three
shared stratified folds (CV seed 42), estimator seed 1, weighted bootstrap,
and node-local rediscretization. Both estimators used one worker. The
raw per-fold results, summary and experiment metadata are archived under
``docs/benchmarks/lazy_discretization/``. This example reproduces the recorded
measurements without training models during the documentation build.

The recorded environment was Linux x86_64, Python 3.10.19, NumPy 1.26.4,
scikit-learn 1.7.2, Numba 0.64.0 available, and one thread for OpenMP,
OpenBLAS and MKL. Absolute wall-clock timings are hardware- and
software-dependent; they do not establish an unconditional speedup.
"""

# SPDX-License-Identifier: GPL-3.0-or-later
# Raw per-fold values from the archived CSV (LF-normalized).
# SHA256: af2ba011de5c58e9b6f88085bde1dd2c1a8ed99a9c7698c18962bcf1e4dcbb3a

import matplotlib.pyplot as plt
import numpy as np

LABELS = (
    "Iris", "Wine", "Breast cancer", "XOR (numeric)", "XOR (categorical)",
    "Conditional (numeric)", "Conditional (categorical)",
    "Synthetic (20)", "Synthetic (100)", "Synthetic (300)",
)

EAGER_SECONDS = np.array([
    [1.1607127799652517, 0.9242920700344257, 1.0066770919947885],
    [4.728462914994452, 6.363215377961751, 5.575186580012087],
    [33.43937572196592, 22.27089241502108, 34.517811527999584],
    [0.436325648042839, 0.42849483096506447, 0.4281147419824265],
    [2.6117078489623964, 2.6285460669896565, 2.3835381569806486],
    [1.8048271800507791, 1.7803878510021605, 1.8172530509764329],
    [3.6792439639684744, 4.160361622984055, 4.24805907998234],
    [8.601121342973784, 8.027585659991018, 9.28593541297596],
    [32.182079797028564, 33.34738110500621, 36.663343247026205],
    [87.28279696597019, 89.2061124650063, 93.87304183800006],
])

LAZY_SECONDS = np.array([
    [1.172370927000884, 0.8888188870041631, 0.9896151470020413],
    [4.407949924003333, 5.176195790991187, 4.154001733986661],
    [28.34690661204513, 17.282260163978208, 28.60347210400505],
    [0.45755936502246186, 0.4619326490210369, 0.45893371605779976],
    [2.493324346956797, 2.4886832460178994, 2.243603533017449],
    [1.7206723819836043, 1.702523784013465, 1.7031834330409765],
    [3.294122845050879, 3.7599188170279376, 3.605559862975497],
    [7.7606805469840765, 7.524357752001379, 8.4754318339983],
    [25.699957882985473, 30.041589367960114, 30.09178213897394],
    [61.32087584899273, 64.446249214001, 66.08040050801355],
])


# %%
# Fit times: means and sample SDs. Speedup is the ratio of summed times
# (equivalently, of mean times), not the mean of per-fold ratios.
positions = np.arange(len(LABELS))
speedup = EAGER_SECONDS.sum(axis=1) / LAZY_SECONDS.sum(axis=1)
fig, axes = plt.subplots(
    1, 2, figsize=(11.4, 6.1), sharey=True,
    gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained",
)
for data, offset, color, marker, label in (
    (EAGER_SECONDS, -0.15, "#4C78A8", "o", "RFMSU"),
    (LAZY_SECONDS, 0.15, "#F58518", "s", "RFMSU-LD"),
):
    axes[0].errorbar(
        data.mean(axis=1), positions + offset,
        xerr=data.std(axis=1, ddof=1),
        fmt=marker, color=color, capsize=3, label=label,
    )
axes[0].set_yticks(positions, LABELS)
axes[0].invert_yaxis()
axes[0].set_xscale("log")
axes[0].set_xlabel("Mean fit time (s, logarithmic scale)")
axes[0].legend(loc="lower left", frameon=False)
axes[0].grid(axis="x", alpha=0.25)

axes[1].axvline(1, color="#666666", linestyle="--", linewidth=1)
for i, ratio in enumerate(speedup):
    color = "#F58518" if ratio >= 1 else "#777777"
    axes[1].plot([1, ratio], [i, i], color=color, linewidth=2)
    axes[1].scatter(ratio, i, color=color, zorder=3)
    axes[1].annotate(
        f"{ratio:.2f}x", (ratio, i),
        xytext=(6, 0) if ratio >= 1 else (0, 7),
        textcoords="offset points", fontsize=9,
        va="center" if ratio >= 1 else "bottom",
        ha="left" if ratio >= 1 else "center",
    )
axes[1].set_xlim(min(speedup.min(), 1) - 0.07, speedup.max() + 0.12)
axes[1].set_xlabel("RFMSU / RFMSU-LD fit-time ratio")
axes[1].grid(axis="x", alpha=0.25)
fig.suptitle("Paired training-time comparison")

# %%
for i, name in enumerate(LABELS):
    print(
        f"{name}: RFMSU {EAGER_SECONDS[i].mean():.3f} "
        f"+/- {EAGER_SECONDS[i].std(ddof=1):.3f} s | "
        f"RFMSU-LD {LAZY_SECONDS[i].mean():.3f} "
        f"+/- {LAZY_SECONDS[i].std(ddof=1):.3f} s | "
        f"speedup {speedup[i]:.3f}x"
    )
total_eager = EAGER_SECONDS.sum()
total_lazy = LAZY_SECONDS.sum()
print(f"Total fit seconds: {total_eager:.2f} -> {total_lazy:.2f}")
print(f"Aggregate reduction: {100 * (1 - total_lazy / total_eager):.2f}%")

# %%
# Nine scenarios have a ratio above 1. Numeric XOR is slightly slower
# for LD despite equal discretization counts. The observed performance
# includes the cost of the cache and other unchanged tree operations.
# Error bars describe fold-to-fold variability, not confidence intervals.

if plt.get_backend().lower() != "agg":
    plt.show()
