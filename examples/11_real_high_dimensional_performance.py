"""
Predictive performance on real high-dimensional datasets
========================================================

Compare accuracy and balanced accuracy on Leukemia, Ovarian, Breast Cancer
(Chin) and Crohn (Burczynski). The four datasets have between 7,129 and
22,283 numerical predictors and between 72 and 253 instances.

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


ACCURACY_MEAN = np.array([
    [0.9305555555555557, 0.9166666666666666, 0.9722222222222223],
    [0.9566760037348273, 0.9250233426704014, 0.9565826330532211],
    [0.8564102564102565, 0.8732905982905983, 0.864957264957265],
    [0.7796234772978959, 0.76375046142488, 0.8034330011074197],
])

ACCURACY_STD = np.array([
    [0.08673608331108885, 0.041666666666666685, 0.024056261216234387],
    [0.03380005777608734, 0.03582268750335341, 0.017881155931097622],
    [0.06217618283580586, 0.04182088488360755, 0.056254641613348144],
    [0.026042028829025145, 0.0715000743809559, 0.06719081450449388],
])

BALANCED_ACCURACY_MEAN = np.array([
    [0.8958333333333334, 0.8796296296296297, 0.9583333333333334],
    [0.9401433691756272, 0.9032855436081242, 0.9422540820390283],
    [0.8092063492063493, 0.8374603174603173, 0.8263492063492063],
    [0.6961245706859742, 0.6746519075466444, 0.7270769516383552],
])

BALANCED_ACCURACY_STD = np.array([
    [0.13010412496663332, 0.06301230365192685, 0.03608439182435161],
    [0.04593969883874443, 0.04436938845553052, 0.023692191067348812],
    [0.08995001551420259, 0.06329095132821311, 0.08207254870045746],
    [0.017932406090629856, 0.0703146125075884, 0.07989252050279122],
])


def plot_panel(ax, mean, std, title, ylabel):
    for index, (model, color) in enumerate(zip(MODELS, COLORS)):
        ax.bar(
            POSITIONS + (index - 1) * 0.25, mean[:, index], 0.23,
            yerr=std[:, index], capsize=3, label=model, color=color,
            error_kw={"elinewidth": 1},
        )
    ax.set_xticks(POSITIONS, TICK_LABELS)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)


def finish(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))


# %%
# Compare the mean scores with their across-fold variability.
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
plot_panel(axes[0], ACCURACY_MEAN, ACCURACY_STD, "Accuracy", "Score")
plot_panel(
    axes[1], BALANCED_ACCURACY_MEAN, BALANCED_ACCURACY_STD,
    "Balanced accuracy", "Score",
)
for ax in axes:
    # Mean + SD can extend beyond 1; retain the complete descriptive error bar.
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.linspace(0, 1, 6))
finish(fig, axes[0])

# %%
# Numerical results and interpretation
for i, dataset in enumerate(DATASETS):
    print(f"\n{dataset}")
    for j, model in enumerate(MODELS):
        print(
            f"{model:22s} Accuracy: {ACCURACY_MEAN[i, j]:.3f} "
            f"+/- {ACCURACY_STD[i, j]:.3f} | Balanced accuracy: "
            f"{BALANCED_ACCURACY_MEAN[i, j]:.3f} "
            f"+/- {BALANCED_ACCURACY_STD[i, j]:.3f}"
        )

# %%
# RFMSU has the highest mean balanced accuracy on all four datasets when
# compared only with scikit-learn RF. Compared with the Weka-inspired RF,
# RFMSU has higher mean accuracy and balanced accuracy on three datasets,
# while the conventional RF is slightly better on Breast Cancer (Chin).
# Ovarian accuracy is nearly identical for RFMSU and scikit-learn RF.
# These descriptive comparisons do not establish statistical superiority.


# Sphinx-Gallery captures the open figures on its non-interactive backend.
# When running the script locally with an interactive backend, display them.
if plt.get_backend().lower() != "agg":
    plt.show()
