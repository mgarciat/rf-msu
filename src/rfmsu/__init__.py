# SPDX-License-Identifier: GPL-3.0-or-later
# Distributed under GPL version 3 or any later version.
# See LICENSE and NOTICE.md for further information.

"""RFMSU — Random Forest with Multivariate Symmetrical Uncertainty."""
from .random_forest_msu import RandomForestMSU
from .random_forest import RandomForest
from .random_tree_msu import TreeClassifierMSU, TreeMSU
from .random_tree import TreeClassifier, Tree

__version__ = "0.1.4.dev0"
__all__ = [
    "RandomForestMSU",
    "RandomForest",
    "TreeClassifierMSU",
    "TreeMSU",
    "TreeClassifier",
    "Tree",
]


def __getattr__(name):
    """Provide an opt-in sklearn alias without importing sklearn for native users."""
    if name == "RFMSUClassifier":
        try:
            from .sklearn import RandomForestMSU as classifier
        except ModuleNotFoundError as exc:
            if exc.name == "sklearn":
                raise ImportError(
                    'RFMSUClassifier requires scikit-learn: '
                    'pip install "rfmsu[sklearn]"'
                ) from exc
            raise
        return classifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
