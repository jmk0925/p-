"""
Adaptive SPS Graduation Project

Models:
    CART
    SPT
    AdaptiveSPT
    SelectiveSPT

Criterion: Gini
Random Policy: Node-level probabilistic split

출처: 02_SPT_Baseline.ipynb STEP 14~19 (팀원 Colab 구현). STEP 21-2-A 와 같은 방식으로 추출했고
알고리즘은 수정하지 않았다. 노트북을 고치면 이 파일도 같이 갱신한다.
"""

import numpy as np
import pandas as pd

def gini_impurity(y):

    if len(y) == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)

    return 1 - np.sum(probabilities ** 2)

def calculate_relative_gap(feature_results, epsilon=1e-6):

    # 유효 분할 변수가 2개 미만인 경우
    if len(feature_results) < 2:
        return 1.0

    # 상위 두 변수의 최적 Gini 개선량
    G1 = feature_results.iloc[0]["gini_gain"]
    G2 = feature_results.iloc[1]["gini_gain"]

    # 상대 점수 차이 계산
    m = (G1 - G2) / (G1 + epsilon)

    return float(np.clip(m, 0.0, 1.0))

def calculate_adaptive_probability(
    feature_results,
    p_max=0.3,
    epsilon=1e-6
):

    # 유효 분할 변수가 2개 미만인 경우
    if len(feature_results) < 2:
        return 0.0

    # 상대 점수 차이 계산
    m = calculate_relative_gap(
        feature_results,
        epsilon=epsilon
    )

    # 노드별 탐색 확률 계산
    p_node = p_max * (1 - m)

    return float(np.clip(p_node, 0.0, p_max))

class AdaptiveSPT:

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p_max=0.3,
        epsilon=1e-6,
        random_state=None
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.p_max = p_max
        self.epsilon = epsilon
        self.random_state = random_state


    # 1. 모델 학습
    def fit(self, X, y):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)

        self.rng_ = np.random.default_rng(self.random_state)

        self.classes_ = np.unique(y)
        self.n_classes_ = int(y.max()) + 1

        self.split_eval_count_ = 0
        self.random_split_count_ = 0

        self.n_nodes_ = 0
        self.n_leaves_ = 0
        self.depth_ = 0

        self._node_logs = []

        self.tree_ = self._grow_tree(X, y, depth=0)

        return self


    # 2. 유효한 분할 후보 탐색
    def _get_candidates(self, X, y):

        n_samples, n_features = X.shape
        parent_gini = gini_impurity(y)

        candidates = {}

        for feature in range(n_features):

            order = np.argsort(X[:, feature])

            values = X[order, feature]
            labels = y[order]

            positions = np.arange(1, n_samples)

            valid = (
                (values[:-1] < values[1:])
                & (positions >= self.min_samples_leaf)
                & (n_samples - positions >= self.min_samples_leaf)
            )

            positions = positions[valid]

            if len(positions) == 0:
                continue

            thresholds = (
                values[positions - 1] + values[positions]
            ) / 2

            # 클래스별 누적 표본 수
            one_hot = np.eye(self.n_classes_)[labels]
            cumulative = np.cumsum(one_hot, axis=0)

            left_counts = cumulative[positions - 1]
            right_counts = cumulative[-1] - left_counts

            n_left = positions
            n_right = n_samples - positions

            # 좌우 자식 노드의 Gini 불순도
            left_gini = 1 - np.sum(
                (left_counts / n_left[:, None]) ** 2,
                axis=1
            )

            right_gini = 1 - np.sum(
                (right_counts / n_right[:, None]) ** 2,
                axis=1
            )

            weighted_gini = (
                n_left * left_gini
                + n_right * right_gini
            ) / n_samples

            gains = np.maximum(
                parent_gini - weighted_gini, 0.0
            )

            candidates[feature] = {
                "thresholds": thresholds,
                "gains": gains
            }

            self.split_eval_count_ += len(gains)

        return candidates


    # 3. Leaf 노드 생성
    def _make_leaf(self, y):

        counts = np.bincount(
            y, minlength=self.n_classes_
        )

        probabilities = counts / len(y)

        self.n_leaves_ += 1

        return {
            "is_leaf": True,
            "probabilities": probabilities
        }


    # 추가: 모델별 탐색 확률 결정
    def _get_split_probability(self, feature_results):

        return calculate_adaptive_probability(
            feature_results,
            p_max=self.p_max,
            epsilon=self.epsilon
        )


    # 4. 노드별 재귀적 트리 생성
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

            feature = int(
                self.rng_.choice(list(candidates.keys()))
            )

            candidate = candidates[feature]

            idx = self.rng_.integers(
                len(candidate["thresholds"])
            )

            threshold = float(candidate["thresholds"][idx])
            selected_gain = float(candidate["gains"][idx])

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


    # 8. 개별 표본의 클래스 확률 예측
    def _predict_one(self, x, node):

        if node["is_leaf"]:
            return node["probabilities"]

        if x[node["feature"]] < node["threshold"]:
            return self._predict_one(x, node["left"])

        return self._predict_one(x, node["right"])


    # 9. 전체 표본의 클래스 확률 예측
    def predict_proba(self, X):

        X = np.asarray(X, dtype=np.float64)

        return np.array([
            self._predict_one(x, self.tree_)
            for x in X
        ])


    # 10. 최종 클래스 예측
    def predict(self, X):

        return self.predict_proba(X).argmax(axis=1)


    # 11. 트리 복잡도 기록
    def complexity(self):

        return {
            "depth": self.depth_,
            "n_leaves": self.n_leaves_,
            "n_nodes": self.n_nodes_,
            "split_eval_count": self.split_eval_count_,
            "random_split_count": self.random_split_count_
        }


    # 12. 노드별 기록 반환
    def node_logs(self):

        return self._node_logs

class CART(AdaptiveSPT):

    def _get_split_probability(self, feature_results):
        return 0.0

class SPT(AdaptiveSPT):

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p=0.2,
        random_state=None
    ):

        super().__init__(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            random_state=random_state
        )

        self.p = p

    def _get_split_probability(self, feature_results):

        return self.p

class SelectiveSPT(SPT):

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p=0.2,
        alpha=0.8,
        random_state=None
    ):

        super().__init__(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            p=p,
            random_state=random_state
        )

        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        self.alpha = alpha


    def _grow_tree(self, X, y, depth):

        node_id = self.n_nodes_
        self.n_nodes_ += 1

        self.depth_ = max(self.depth_, depth)

        # 1. 분할 종료 조건
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(y) < 2 * self.min_samples_leaf
            or len(np.unique(y)) == 1
        ):
            return self._make_leaf(y)

        count_before = self.split_eval_count_

        # 2. 전체 유효 분할 후보 탐색
        candidates = self._get_candidates(X, y)

        if len(candidates) == 0:
            return self._make_leaf(y)

        # 3. 변수별 최적 Gini 개선량 추출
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

        best = feature_results.iloc[0]

        G_max = float(best["gini_gain"])

        relative_gap = calculate_relative_gap(
            feature_results,
            epsilon=self.epsilon
        )

        p_node = self._get_split_probability(
            feature_results
        )

        # 4. Selective SPS 후보 선정 기준
        gain_cutoff = self.alpha * G_max

        eligible_candidates = {}

        for feature, candidate in candidates.items():

            valid_idx = np.flatnonzero(
                candidate["gains"] >= gain_cutoff
            )

            if len(valid_idx) > 0:
                eligible_candidates[feature] = valid_idx

        total_candidates = sum(
            len(c["gains"])
            for c in candidates.values()
        )

        eligible_count = sum(
            len(indices)
            for indices in eligible_candidates.values()
        )

        # 5. Greedy 또는 Selective Random 분할
        if (
            self.rng_.random() < p_node
            and len(eligible_candidates) > 0
        ):

            feature = int(
                self.rng_.choice(
                    list(eligible_candidates.keys())
                )
            )

            idx = int(
                self.rng_.choice(
                    eligible_candidates[feature]
                )
            )

            threshold = float(
                candidates[feature]["thresholds"][idx]
            )

            selected_gain = float(
                candidates[feature]["gains"][idx]
            )

            split_type = "random"

            self.random_split_count_ += 1

        else:

            feature = int(best["feature"])
            threshold = float(best["threshold"])
            selected_gain = G_max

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

            "best_gain": G_max,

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
                self.split_eval_count_ - count_before,

            "alpha": self.alpha,
            "gain_cutoff": gain_cutoff,
            "total_candidates": total_candidates,
            "eligible_candidates": eligible_count,

            "eligible_ratio":
                eligible_count / total_candidates,

            "gain_retention":
                selected_gain / G_max if G_max > 0 else None
        })

        # 7. 자식 노드 생성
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
