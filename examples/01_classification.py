"""
Basic classification with RFMSU
===============================

Fit RFMSU on Iris, with a held-out test set.
"""
from rfmsu import RFMSUClassifier
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def main():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    model = RFMSUClassifier(numIterations=20, random_state=42)
    model.fit(X_train, y_train)
    print("Test accuracy:", accuracy_score(y_test, model.predict(X_test)))
    print("Class order:", model.classes_)
    print("Probabilities for the first three test rows:")
    print(model.predict_proba(X_test[:3]))


if __name__ == "__main__":
    main()
