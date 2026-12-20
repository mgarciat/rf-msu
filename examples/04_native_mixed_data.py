"""
Classification with mixed numerical and categorical data
========================================================

Use the native API for a mixed numerical and textual categorical dataset.
"""
import numpy as np
from rfmsu import RandomForestMSU


def main():
    X = np.array([
        ["red", 0.0], ["red", 0.5], ["red", 1.0],
        ["blue", 2.0], ["blue", 2.5], ["blue", 3.0],
    ] * 4, dtype=object)
    y = np.array(["A", "A", "A", "B", "B", "B"] * 4)
    model = RandomForestMSU(numIterations=10, seed=42)
    model.fit(X, y, feature_types=["categorical", "numeric"])
    new_rows = np.array([["red", 0.25], ["blue", 2.75]], dtype=object)
    print("Labels:", model.predict(new_rows))
    print("Probabilities:", model.predict_proba(new_rows))


if __name__ == "__main__":
    main()
