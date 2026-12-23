# SPDX-License-Identifier: GPL-3.0-or-later
# Distributed under GPL version 3 or any later version.
# See LICENSE and NOTICE.md for further information.

"""RFMSU-OPT: optimized RandomForestMSULD, retaining the native API."""

from .random_forest_msu_ld import RandomForestMSULD
from .random_tree_msu_opt import TreeClassifierMSUOPT


class RandomForestMSUOPT(RandomForestMSULD):
    """Random forest with LD, node-local marginal entropy caching and
    column-only numeric split sorting.

    Inherits all RFMSU-LD parameters, bootstrap, global discretization,
    fitting and prediction. OPT nodes are used throughout all trees.
    """

    _tree_classifier_class = TreeClassifierMSUOPT

    def to_string(self, print_classifiers=False, num_decimal_places=2):
        """Identify RFMSU-OPT in the native forest summary."""
        return (
            super()
            .to_string(
                print_classifiers=print_classifiers,
                num_decimal_places=num_decimal_places,
            )
            .replace("RandomForestMSULD", "RandomForestMSUOPT", 1)
            .replace(
                "Base classifier: TreeClassifierMSULD",
                "Base classifier: TreeClassifierMSUOPT",
                1,
            )
        )
