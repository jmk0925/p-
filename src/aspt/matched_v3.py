
"""Quality-guided matched control for Adaptive SPT v3."""

import numpy as np

from .adaptive_v3 import QualityAdaptiveSPT
from .matched import MatchedSPT


class FixedQualitySPT(QualityAdaptiveSPT):

    def __init__(self, p=0.2, **kwargs):

        super().__init__(**kwargs)

        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid fixed p")

        self.p = float(p)

    def _get_split_probability(self, feature_results):

        # Identical candidate selection mechanism,
        # but a fixed exploration probability.
        return self.p


class MatchedQualitySPT(MatchedSPT):

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p_max=0.3,
        epsilon=1e-6,
        random_state=None,
        top_ratio=0.3,
        quality_mode="threshold",
        quality_alpha=0.7,
        quality_beta=1.0,
    ):

        super().__init__(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            p_max=p_max,
            epsilon=epsilon,
            random_state=random_state,
        )

        self.top_ratio = top_ratio
        self.quality_mode = quality_mode
        self.quality_alpha = quality_alpha
        self.quality_beta = quality_beta

    def fit(self, X, y):

        common = dict(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_split=self.min_samples_split,
            p_max=self.p_max,
            epsilon=self.epsilon,
            random_state=self.random_state,
            top_ratio=self.top_ratio,
            quality_mode=self.quality_mode,
            quality_alpha=self.quality_alpha,
            quality_beta=self.quality_beta,
        )

        # 1. Adaptive V3 calibration on training data.
        adaptive = QualityAdaptiveSPT(
            **common
        ).fit(X, y)

        p_nodes = [
            log["p_node"]
            for log in adaptive.node_logs()
            if log.get("p_node") is not None
        ]

        # 2. Match the mean exploration probability.
        self.matched_p_ = (
            float(np.mean(p_nodes))
            if p_nodes else 0.0
        )

        self.calibration_n_split_nodes_ = len(p_nodes)

        self.calibration_split_eval_count_ = int(
            adaptive.complexity()["split_eval_count"]
        )

        # 3. Fit quality-guided fixed-probability SPT.
        self.tree_ = FixedQualitySPT(
            p=self.matched_p_,
            **common,
        ).fit(X, y)

        self.classes_ = self.tree_.classes_

        return self

    def complexity(self):

        result = super().complexity()

        result["calibration_n_split_nodes"] = (
            self.calibration_n_split_nodes_
        )

        result["calibration_split_eval_count"] = (
            self.calibration_split_eval_count_
        )

        result["total_split_eval_count"] = (
            result["split_eval_count"]
            + self.calibration_split_eval_count_
        )

        return result
