"""Quality-guided Adaptive SPT v3.

The original CV-Clip exploration signal and
probability mapping are preserved.

Only the random split selection mechanism
is extended.
"""

import numpy as np
import pandas as pd

from .spt import (
    gini_impurity,
    calculate_relative_gap,
)

from .adaptive_v2 import AdaptiveSPTv2


class QualityAdaptiveSPT(AdaptiveSPTv2):

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p_max=0.3,
        epsilon=1e-6,
        random_state=None,
        top_ratio=0.3,
        quality_mode="uniform",
        quality_alpha=0.5,
        quality_beta=1.0,
    ):

        super().__init__(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            p_max=p_max,
            epsilon=epsilon,
            random_state=random_state,
            method="cv_clip",
            top_ratio=top_ratio,
        )

        if quality_mode not in [
            "uniform", "threshold", "weighted"
        ]:
            raise ValueError("Invalid quality mode")

        if not np.isfinite(quality_alpha):
            raise ValueError("Invalid alpha")

        if not 0 <= quality_alpha <= 1:
            raise ValueError("Invalid alpha")

        if not np.isfinite(quality_beta):
            raise ValueError("Invalid beta")

        if quality_beta < 0:
            raise ValueError("Invalid beta")

        self.quality_mode = quality_mode
        self.quality_alpha = quality_alpha
        self.quality_beta = quality_beta

    def _sample_original(self, candidates):

        feature = int(
            self.rng_.choice(
                list(candidates.keys())
            )
        )

        candidate = candidates[feature]

        idx = self.rng_.integers(
            len(candidate["thresholds"])
        )

        return (
            feature,
            float(candidate["thresholds"][idx]),
            float(candidate["gains"][idx]),
        )

    def _sample_quality_candidate(
        self, candidates, best_gain
    ):

        mode = self.quality_mode

        # Exact original behavior.
        if mode == "uniform":
            return self._sample_original(candidates)

        if mode == "threshold" and self.quality_alpha == 0:
            return self._sample_original(candidates)

        if mode == "weighted" and self.quality_beta == 0:
            return self._sample_original(candidates)

        # No meaningful gain difference.
        if best_gain <= 0:
            return self._sample_original(candidates)

        # ------------------------------------
        # A. Gain-threshold exploration
        # ------------------------------------

        if mode == "threshold":

            eligible = {}

            cutoff = (
                self.quality_alpha * best_gain
            )

            for feature, candidate in candidates.items():

                gains = np.asarray(
                    candidate["gains"],
                    dtype=float,
                )

                indices = np.flatnonzero(
                    gains >= cutoff
                )

                if len(indices):
                    eligible[feature] = indices

            # The globally best split must be eligible.
            assert len(eligible) > 0

            feature = int(
                self.rng_.choice(
                    list(eligible.keys())
                )
            )

            idx = int(
                self.rng_.choice(
                    eligible[feature]
                )
            )

            candidate = candidates[feature]

            return (
                feature,
                float(candidate["thresholds"][idx]),
                float(candidate["gains"][idx]),
            )

        # ------------------------------------
        # B. Gain-weighted exploration
        # ------------------------------------

        if mode == "weighted":

            feature_ids = []
            feature_weights = []
            threshold_weights = {}

            for feature, candidate in candidates.items():

                gains = np.asarray(
                    candidate["gains"],
                    dtype=float,
                )

                relative_gains = np.clip(
                    gains / best_gain,
                    0.0,
                    1.0,
                )

                weights = np.power(
                    relative_gains,
                    self.quality_beta,
                )

                total = float(weights.sum())

                if total <= 0:
                    continue

                feature_ids.append(feature)

                # Preserve the original feature-first
                # sampling prior.
                feature_weights.append(
                    float(weights.mean())
                )

                threshold_weights[feature] = (
                    weights / total
                )

            assert len(feature_ids) > 0

            fw = np.asarray(
                feature_weights,
                dtype=float,
            )

            fw = fw / fw.sum()

            feature = int(
                self.rng_.choice(
                    feature_ids,
                    p=fw,
                )
            )

            candidate = candidates[feature]

            idx = int(
                self.rng_.choice(
                    len(candidate["thresholds"]),
                    p=threshold_weights[feature],
                )
            )

            return (
                feature,
                float(candidate["thresholds"][idx]),
                float(candidate["gains"][idx]),
            )

        raise RuntimeError("Unknown quality mode")

    def _grow_tree(self, X, y, depth):

        node_id = self.n_nodes_
        self.n_nodes_ += 1

        self.depth_ = max(self.depth_, depth)

        # 분할 종료 조건
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(y) < 2 * self.min_samples_leaf
            or len(np.unique(y)) == 1
        ):
            return self._make_leaf(y)

        count_before = self.split_eval_count_

        candidates = self._get_candidates(X, y)

        if len(candidates) == 0:
            return self._make_leaf(y)

        # 변수별 최고 Gini 개선량 추출
        results = []

        for feature, candidate in candidates.items():

            best_idx = np.argmax(candidate["gains"])

            results.append({
                "feature": feature,
                "threshold": candidate["thresholds"][best_idx],
                "gini_gain": candidate["gains"][best_idx]
            })

        feature_results = pd.DataFrame(results)

        feature_results = feature_results.sort_values(
            ["gini_gain", "feature"],
            ascending=[False, True]
        ).reset_index(drop=True)

        # STEP 15: 상대 점수 차이
        relative_gap = calculate_relative_gap(
            feature_results,
            epsilon=self.epsilon
        )

        # STEP 16: 모델별 탐색 확률 결정 (수정)
        p_node = self._get_split_probability(
            feature_results
        )

        # 5. Greedy 또는 Random 분할 결정
        if self.rng_.random() < p_node:

            feature, threshold, selected_gain = self._sample_quality_candidate(
                candidates,
                float(feature_results.iloc[0]["gini_gain"])
            )

            split_type = "random"

            self.random_split_count_ += 1

        else:

            best = feature_results.iloc[0]

            feature = int(best["feature"])
            threshold = float(best["threshold"])
            selected_gain = float(best["gini_gain"])

            split_type = "greedy"

        # 6. 노드별 정보 기록
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)

        entropy = -np.sum(probs * np.log2(probs))

        self._node_logs.append({
            "node_id": node_id,
            "depth": depth,
            "n_samples": len(y),
            "entropy": float(entropy),
            "gini": float(gini_impurity(y)),
            "best_gain": float(
                feature_results.iloc[0]["gini_gain"]
            ),
            "second_gain": float(
                feature_results.iloc[1]["gini_gain"]
            ) if len(feature_results) >= 2 else None,
            "relative_gap": relative_gap,
            "p_node": p_node,
            "split_type": split_type,
            "selected_feature": feature,
            "selected_threshold": threshold,
            "selected_gain": selected_gain,
            "lookahead_improvement": None,
            "split_eval_count":
                self.split_eval_count_ - count_before
        })

        # 7. 자식 노드 분할
        left = X[:, feature] < threshold
        right = ~left

        return {
            "is_leaf": False,
            "feature": feature,
            "threshold": threshold,
            "left": self._grow_tree(
                X[left], y[left], depth + 1
            ),
            "right": self._grow_tree(
                X[right], y[right], depth + 1
            )
        }
