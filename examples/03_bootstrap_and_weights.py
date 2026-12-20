"""
Bootstrap sampling and sample weights
=====================================

Evaluate the two RFMSU bootstrap representations with observation weights.
"""
import numpy as np
from rfmsu import RFMSUClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


def main():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    weights = np.random.default_rng(42).uniform(0.5, 2.0, len(y_train))
    for mode in ("sample", "weighted"):
        for local in (True, False):
            model = RFMSUClassifier(
                numIterations=15,
                random_state=42,
                bootstrap_mode=mode,
                rediscretize_msu_per_node=local,
                calcOutOfBag=True,
            ).fit(X_train, y_train, sample_weight=weights)
            print(
                f"bootstrap={mode}; local={local}; "
                f"test accuracy={model.score(X_test, y_test):.3f}; "
                f"OOB score={model.oob_score_:.3f}"
            )


if __name__ == "__main__":
    main()
