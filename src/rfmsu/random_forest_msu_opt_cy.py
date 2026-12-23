# SPDX-License-Identifier: GPL-3.0-or-later
"""RFMSUOPT with optional native Cython numeric split acceleration."""

from .random_forest_msu_opt import RandomForestMSUOPT
from .random_tree_msu_opt_cy import (
    CYTHON_AVAILABLE,
    TreeClassifierMSUOPTCY,
    TreeClassifierMSUOPTCYFast,
    require_cython,
)


class RandomForestMSUOPTCY(RandomForestMSUOPT):
    """Strict Cython mode; inherits the native RFMSUOPT constructor and fit API."""

    _tree_classifier_class = TreeClassifierMSUOPTCY
    cython_available = CYTHON_AVAILABLE

    def fit(self, *args, **kwargs):
        require_cython()
        return super().fit(*args, **kwargs)

    def to_string(self, print_classifiers=False, num_decimal_places=2):
        return (
            super()
            .to_string(
                print_classifiers=print_classifiers,
                num_decimal_places=num_decimal_places,
            )
            .replace("RandomForestMSUOPT", type(self).__name__, 1)
            .replace(
                "Base classifier: TreeClassifierMSUOPT",
                f"Base classifier: {self._tree_classifier_class.__name__}",
                1,
            )
        )


class RandomForestMSUOPTCYFast(RandomForestMSUOPTCY):
    """Opt-in faster C entropy; falls back to original gain for near ties."""

    _tree_classifier_class = TreeClassifierMSUOPTCYFast
