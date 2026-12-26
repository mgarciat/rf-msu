"""
Using the optimized RFMSU classifiers
=====================================

Compare the original RFMSU-Base and its five optimized variants
under identical train/test partitions.
The optional compiled variants run only when the Cython kernels are
installed; the example never substitutes an uncompiled model for one.
"""
# SPDX-License-Identifier: GPL-3.0-or-later

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from rfmsu import CYTHON_AVAILABLE
from rfmsu.sklearn import (
    RandomForestMSUBase,
    RandomForestMSULD,
    RandomForestMSUOPT,
    RandomForestMSUOPTCY,
    RandomForestMSUOPTCYFast,
    RandomForestMSUOPTCYFast2,
)

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
models = {
    "RFMSU-Base": RandomForestMSUBase,
    "RFMSU-LD": RandomForestMSULD,
    "RFMSU-OPT": RandomForestMSUOPT,
}
if CYTHON_AVAILABLE:
    models.update(
        {
            "RFMSU-OPT-CY": RandomForestMSUOPTCY,
            "RFMSU-OPT-CY-Fast": RandomForestMSUOPTCYFast,
            "RFMSU-OPT-CY-Fast2": RandomForestMSUOPTCYFast2,
        }
    )
else:
    print("CY variants not installed; to enable them, build rfmsu.build_opt_kernels.")

params = dict(
    numIterations=10,
    random_state=42,
    n_jobs=1,
    bootstrap_mode="weighted",
    rediscretize_msu_per_node=True,
    maxDepth=4,
)
reference = None
times = []
for name, cls in models.items():
    model = cls(**params)
    start = perf_counter()
    model.fit(Xtr, ytr)
    elapsed = perf_counter() - start
    probabilities = model.predict_proba(Xte)
    predictions = model.predict(Xte)
    if reference is None:
        reference = probabilities.copy(), predictions.copy()
    else:
        np.testing.assert_array_equal(reference[0], probabilities)
        np.testing.assert_array_equal(reference[1], predictions)
    times.append(elapsed)
    print(
        f"{name:20s}: accuracy={accuracy_score(yte, predictions):.4f}, "
        f"fit={elapsed:.4f}s, exact equivalence"
    )

fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
ax.barh(list(models), times, color="#3775a3")
ax.invert_yaxis()
ax.set_xlabel("Training time (seconds)")
ax.set_title("Iris: identical predictions; illustrative single-split timings")
if plt.get_backend().lower() != "agg":
    plt.show()
