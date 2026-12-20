"""
Pipeline and hyperparameter optimization
========================================

Tune RFMSU using a scikit-learn pipeline and a stratified training CV.
"""
from rfmsu import RFMSUClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RFMSUClassifier(random_state=42, n_jobs=1)),
    ])
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "classifier__numIterations": [10, 20],
            "classifier__maxDepth": [0, 3],
        },
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)
    print("Mean training CV accuracy:", search.best_score_)
    print("Held-out test accuracy:", search.score(X_test, y_test))


if __name__ == "__main__":
    main()
