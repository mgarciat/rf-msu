# SPDX-License-Identifier: GPL-3.0-or-later
# Distributed under GPL version 3 or any later version.
# See LICENSE and NOTICE.md for further information.

"""Random Forest with MSU and Lazy Discretization (RFMSU-LD)."""

from .random_forest_msu import RandomForestMSU
from .random_tree_msu_ld import TreeClassifierMSULD


class RandomForestMSULD(RandomForestMSU):
    """RFMSU with lazy discretization of candidate and path features.

    Uses the original forest induction and parameters. Local discretization
    is performed only for columns requested by MSU at each node. Global
    discretization, including precomputed inputs, is unchanged.
    """

    _tree_classifier_class = TreeClassifierMSULD

    def to_string(self, print_classifiers=False, num_decimal_places=2):
        """Identify the RFMSU-LD variant in the native forest summary."""
        return super().to_string(
            print_classifiers=print_classifiers,
            num_decimal_places=num_decimal_places,
        ).replace("RandomForestMSU", "RandomForestMSULD", 1).replace(
            "Base classifier: TreeClassifierMSU",
            "Base classifier: TreeClassifierMSULD", 1,
        )
