# SPDX-License-Identifier: GPL-3.0-or-later
# Distributed under GPL version 3 or any later version.
# See LICENSE and NOTICE.md for further information.

"""RFMSU — Random Forest with Multivariate Symmetrical Uncertainty."""
from .random_forest_msu import RandomForestMSU
from .random_forest_msu_ld import RandomForestMSULD
from .random_forest import RandomForest
from .random_tree_msu import TreeClassifierMSU, TreeMSU
from .random_tree_msu_ld import TreeClassifierMSULD, TreeMSULD
from .random_tree import TreeClassifier, Tree

__version__ = "0.3.0.dev0"
__all__ = [
    "RandomForestMSU",
    "RandomForestMSULD",
    "RandomForest",
    "TreeClassifierMSU",
    "TreeMSU",
    "TreeClassifierMSULD",
    "TreeMSULD",
    "TreeClassifier",
    "Tree",
]


def __getattr__(name):
    """Provide an opt-in sklearn alias without importing sklearn for native users."""
    if name in {"RFMSUClassifier", "RFMSULDClassifier"}:
        try:
            from .sklearn import RandomForestMSU, RandomForestMSULD
            classifier = (RandomForestMSU if name == "RFMSUClassifier"
                          else RandomForestMSULD)
        except ModuleNotFoundError as exc:
            if exc.name == "sklearn":
                raise ImportError(
                    f"{name} requires scikit-learn: "
                    'pip install "rfmsu[sklearn]"'
                ) from exc
            raise
        return classifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
