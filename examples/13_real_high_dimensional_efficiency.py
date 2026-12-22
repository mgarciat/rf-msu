"""
Computational efficiency on real high-dimensional datasets
==========================================================

Compare the measured fit and prediction times of the three implementations.
The results are wall-clock times from one Linux x86_64 environment (Python
3.10.19, NumPy 1.26.4, scikit-learn 1.7.2, optional Numba 0.64.0 available).
All three estimators use one worker and the recorded OpenMP, OpenBLAS and
MKL thread limits are 1. Absolute timings depend on hardware, library versions
and implementation details; they are not machine-independent estimates of
algorithmic complexity.

The recorded experiment uses the RFMSU 0.2.0 development checkout and
scikit-learn 1.7.2, with 100 trees, three shared stratified cross-validation
folds (CV seed 42), estimator seed 1 and one worker. RFMSU uses weighted
bootstrap and local rediscretization. Conventional forests use entropy-based
splitting; the candidate-feature settings follow floor(log2(p)) + 1 initially.
The Python Weka-inspired model is not a run of the Java Weka software.

This gallery entry reproduces figures from archived aggregate measurements;
it does not fit models or require the original ARFF datasets. The source
summary.csv and experiment.json are archived under
``docs/benchmarks/real_high_dimensional/``. Error bars indicate one sample
standard deviation across the three folds, not confidence intervals.
"""

# SPDX-License-Identifier: GPL-3.0-or-later
# Frozen values from the archived summary.csv (LF-normalized).
# SHA256: 226ed48bb15f60aadbd5f3b084b0bdf9f379c4f0ac312fb45a79a94d69398c5a

import matplotlib.pyplot as plt
import numpy as np


DATASETS = ("Leukemia", "Ovarian", "Breast cancer (Chin)", "Crohn (Burczynski)")
TICK_LABELS = ("Leukemia", "Ovarian", "Breast cancer\n(Chin)", "Crohn\n(Burczynski)")
MODELS = ("RF (scikit-learn)", "RF (Weka-inspired)", "RFMSU")
COLORS = ("#4C78A8", "#F58518", "#54A24B")
POSITIONS = np.arange(len(DATASETS))


FIT_SECONDS_MEAN = np.array([
    [0.07846408300489809, 9.996856432990171, 658.886888896348],
    [0.13568716866817945, 106.31226190167945, 4310.740127139997],
    [0.10084351433518653, 64.68010093599635, 4530.997048805312],
    [0.1259458193477864, 99.65025156800402, 6219.662416156672],
])

FIT_SECONDS_STD = np.array([
    [0.01260198036130122, 1.6070652217067662, 10.24881968361516],
    [0.0013900023658947453, 5.6976235723314295, 421.2814393458071],
    [0.001205552011313313, 2.522096658028859, 393.74425454670535],
    [0.021215327005320767, 26.127447983525947, 361.8000710604933],
])

PREDICT_SECONDS_MEAN = np.array([
    [0.002778250336026152, 0.02826821767181779, 0.022262404633996386],
    [0.004191345671036591, 0.10546161766008784, 0.10121472866740078],
    [0.0036643713247030973, 0.04807635800292095, 0.04889580399806922],
    [0.0041368826835726695, 0.0671032586445411, 0.06425865498992304],
])

PREDICT_SECONDS_STD = np.array([
    [0.00047326239949610347, 0.013160610755230413, 0.001710657197885389],
    [3.312765069902386e-05, 0.009677484363176853, 0.0007129220073047797],
    [6.627827605120649e-05, 0.0014647870508845773, 0.0008179692213716702],
    [0.0005410422195045396, 0.011490944150303897, 0.009078409138515015],
])


def plot_timing(ax, mean, std, title):
    markers = ("o", "s", "D")
    for index, (model, color, marker) in enumerate(zip(MODELS, COLORS, markers)):
        ax.errorbar(
            POSITIONS + (index - 1) * 0.18, mean[:, index],
            yerr=std[:, index], fmt=marker, capsize=3, color=color,
            label=model, linestyle="none", markersize=6,
        )
    ax.set_xticks(POSITIONS, TICK_LABELS)
    ax.set_title(title)
    ax.set_ylabel("Time (s, logarithmic scale)")
    ax.set_yscale("log")
    ax.grid(axis="y", which="major", alpha=0.25)
    ax.set_axisbelow(True)


# %%
# Use logarithmic axes so both fast and slow implementations remain visible.
# Error bars are plotted in seconds, before the log axis transformation.
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
plot_timing(axes[0], FIT_SECONDS_MEAN, FIT_SECONDS_STD, "Training time")
plot_timing(
    axes[1], PREDICT_SECONDS_MEAN, PREDICT_SECONDS_STD, "Prediction time",
)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.91))

# %%
# Report the ratio of mean fit times relative to the conventional RFMSU
# implementation. A ratio is not averaged over per-fold timing ratios.
for i, dataset in enumerate(DATASETS):
    print(f"\n{dataset}")
    for j, model in enumerate(MODELS):
        print(
            f"{model:22s} Fit: {FIT_SECONDS_MEAN[i, j]:.3f} "
            f"+/- {FIT_SECONDS_STD[i, j]:.3f} s | "
            f"Predict: {PREDICT_SECONDS_MEAN[i, j]:.4f} "
            f"+/- {PREDICT_SECONDS_STD[i, j]:.4f} s"
        )
    ratio = FIT_SECONDS_MEAN[i, 2] / FIT_SECONDS_MEAN[i, 1]
    print(f"RFMSU / Weka-inspired RF mean fit-time ratio: {ratio:.1f}x")

# %%
# Per-node supervised discretization imposes a substantial training cost in
# these high-dimensional experiments. RFMSU takes about 41 to 70 times the
# mean fit time of Weka-inspired RF; scikit-learn RF is much faster still.
# RFMSU prediction times are of the same order as the Weka-inspired RF.
# These measurements are specific to the archived 0.2.0 development checkout,
# not to later optimized versions or the original Java implementation.


# Sphinx-Gallery captures the open figures on its non-interactive backend.
# When running the script locally with an interactive backend, display them.
if plt.get_backend().lower() != "agg":
    plt.show()
