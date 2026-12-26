# SPDX-License-Identifier: GPL-3.0-or-later
# Distributed under GPL version 3 or any later version.
# See LICENSE and NOTICE.md for further information.

"""RFMSU — Random Forest with Multivariate Symmetrical Uncertainty."""
from .random_forest_msu import RandomForestMSU as RandomForestMSUBase
from .random_forest_msu_ld import RandomForestMSULD
from .random_forest_msu_opt import RandomForestMSUOPT
from .random_forest_msu_opt_cy import RandomForestMSUOPTCY, RandomForestMSUOPTCYFast
from .random_forest_msu_opt_cy_fast2 import RandomForestMSUOPTCYFast2
from .random_tree_msu_opt_cy_fast2 import TreeClassifierMSUOPTCYFast2, TreeMSUOPTCYFast2
from .random_forest import RandomForest
from .random_tree_msu import TreeClassifierMSU, TreeMSU
from .random_tree_msu_ld import TreeClassifierMSULD, TreeMSULD
from .random_tree_msu_opt import TreeClassifierMSUOPT, TreeMSUOPT
from .random_tree_msu_opt_cy import (
    TreeClassifierMSUOPTCY, TreeClassifierMSUOPTCYFast,
    TreeMSUOPTCY, TreeMSUOPTCYFast, CYTHON_AVAILABLE,
)
from .random_tree import TreeClassifier, Tree

# Select the fastest available default implementation.
RandomForestMSU = (
    RandomForestMSUOPTCYFast2
    if CYTHON_AVAILABLE
    else RandomForestMSUOPT
)

__version__ = "0.6.0"
__all__ = [
    "RandomForestMSU",
    "RandomForestMSUBase",
    "RandomForestMSULD",
    "RandomForestMSUOPT",
    "RandomForestMSUOPTCY",
    "RandomForestMSUOPTCYFast",
    "RandomForestMSUOPTCYFast2",
    "TreeClassifierMSUOPT",
    "TreeClassifierMSUOPTCY",
    "TreeClassifierMSUOPTCYFast",
    "TreeClassifierMSUOPTCYFast2",
    "TreeMSUOPT",
    "TreeMSUOPTCY",
    "TreeMSUOPTCYFast",
    "TreeMSUOPTCYFast2",
    "CYTHON_AVAILABLE",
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
    aliases = {
        "RFMSUClassifier": "RandomForestMSUDefault",
        "RFMSUBaseClassifier": "RandomForestMSUBase",
        "RFMSULDClassifier": "RandomForestMSULD",
        "RFMSUOPTClassifier": "RandomForestMSUOPT",
        "RFMSUOPTCYClassifier": "RandomForestMSUOPTCY",
        "RFMSUOPTCYFastClassifier": "RandomForestMSUOPTCYFast",
        "RFMSUOPTCYFast2Classifier": "RandomForestMSUOPTCYFast2",
    }
    if name in aliases:
        try:
            from . import sklearn
            classifier = getattr(sklearn, aliases[name])
        except ModuleNotFoundError as exc:
            if exc.name == "sklearn":
                raise ImportError(
                    f"{name} requires scikit-learn: "
                    'pip install "rfmsu[sklearn]"'
                ) from exc
            raise
        return classifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
