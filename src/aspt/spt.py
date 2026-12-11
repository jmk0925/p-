"""
Adaptive SPS Graduation Project

Models:
    CART
    SPT
    AdaptiveSPT
    SelectiveSPT
    ASPT        (Adaptive 확률 + Selective 후보 제한)
    ASPT_LLDT   (ASPT + 고운의 제한적 Look-ahead; p_max=0 이면 LLDT 단독)

Criterion: Gini
Random Policy: Node-level probabilistic split

출처:
    CART~SelectiveSPT: 02_SPT_Baseline.ipynb STEP 14~19 (팀원 Colab 구현)
    ASPT, ASPT_LLDT : ASPT_LLDT_Final_Export.zip 의 src/aspt/spt.py (03·04 노트북, 2026-12-06)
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

            # 인접한 두 값이 아주 가까우면 중간값이 반올림으로 왼쪽 값과 같아진다.
            # 그러면 X < threshold 분할이 계산한 분할과 달라지므로 오른쪽 값을 쓴다
            # (2026-12-11 수정, Hydraulic에서만 발생. 팀원 Selective v2 보고서에서 발견)
            thresholds = np.where(
                thresholds <= values[positions - 1],
                values[positions],
                thresholds
            )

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

class ASPT(SelectiveSPT):

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p_max=0.3,
        alpha=0.8,
        epsilon=1e-6,
        random_state=None
    ):

        # 파라미터 범위 확인
        if not 0 <= p_max <= 1:
            raise ValueError("p_max must be between 0 and 1.")

        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1.")

        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        # 기존 SelectiveSPT 초기화
        super().__init__(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            p=0.0,
            alpha=alpha,
            random_state=random_state
        )

        # Adaptive SPS 파라미터 설정
        self.p_max = p_max
        self.epsilon = epsilon

    # 고정 확률 대신 Adaptive 확률 적용
    def _get_split_probability(self, feature_results):

        return AdaptiveSPT._get_split_probability(
            self,
            feature_results
        )


# ======================================
# ASPT + Limited Look-ahead Decision Tree
# ======================================

class ASPT_LLDT(ASPT):

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p_max=0.3,
        alpha=0.8,
        epsilon=1e-6,
        random_state=None,
        parent_k=3,
        lldt_alpha=1.0,
        gain_tol=1e-12,
        use_lookahead=True,
        stop_zero_gain=False
    ):

        super().__init__(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            p_max=p_max,
            alpha=alpha,
            epsilon=epsilon,
            random_state=random_state
        )

        if parent_k < 1:
            raise ValueError("parent_k must be positive")

        if lldt_alpha <= 0:
            raise ValueError("lldt_alpha must be positive")

        if gain_tol < 0:
            raise ValueError("gain_tol must be non-negative")

        self.parent_k = int(parent_k)
        self.lldt_alpha = float(lldt_alpha)
        self.gain_tol = float(gain_tol)

        self.use_lookahead = use_lookahead
        self.stop_zero_gain = stop_zero_gain


    # ========================================================
    # 1. 학습 및 계산 비용 초기화
    # ========================================================

    def fit(self, X, y):

        self.base_split_evals_ = 0
        self.extra_split_evals_ = 0

        self.n_lookahead_nodes_ = 0
        self.lookahead_changed_count_ = 0
        self.greedy_split_count_ = 0

        return super().fit(X, y)


    # ========================================================
    # 2. LLDT 가상 자식 노드 변수 수 결정
    # ========================================================

    def _get_child_feature_count(self, d):

        return min(
            d,
            max(
                3,
                int(np.ceil(
                    self.lldt_alpha * np.sqrt(d)
                ))
            )
        )


    # ========================================================
    # 3. 가상 자식 노드의 최대 Gain
    # ========================================================

    def _lldt_child_gain(
        self,
        X,
        y,
        depth,
        features
    ):

        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(y) < 2 * self.min_samples_leaf
            or len(np.unique(y)) == 1
        ):
            return 0.0

        candidates = self._get_candidates(
            X[:, features],
            y
        )

        if not candidates:
            return 0.0

        return max(
            float(np.max(c["gains"]))
            for c in candidates.values()
        )


    # ========================================================
    # 4. 제한적 Look-ahead 탐색
    # ========================================================

    def _limited_lookahead(
        self,
        X,
        y,
        depth,
        feature_results
    ):

        q = self._get_child_feature_count(
            X.shape[1]
        )

        child_features = (
            feature_results
            .head(q)["feature"]
            .to_numpy(dtype=int)
        )

        parent_candidates = (
            feature_results.head(self.parent_k)
        )

        scores = []

        for _, candidate in parent_candidates.iterrows():

            feature = int(candidate["feature"])
            threshold = float(candidate["threshold"])
            gain = float(candidate["gini_gain"])

            left = X[:, feature] < threshold
            right = ~left

            masks = [left, right]

            weights = np.array([
                left.sum() / len(y),
                right.sum() / len(y)
            ])

            child_gains = np.array([

                self._lldt_child_gain(
                    X[mask],
                    y[mask],
                    depth + 1,
                    child_features
                )

                for mask in masks
            ])

            score = gain + np.dot(
                weights,
                child_gains
            )

            scores.append(float(score))

        scores = np.asarray(scores)

        # 고운의 LLDT와 동일한 동점 처리
        best_idx = int(np.flatnonzero(
            scores >= scores.max() - self.gain_tol
        )[0])

        chosen = parent_candidates.iloc[best_idx]

        return {
            "feature": int(chosen["feature"]),
            "threshold": float(chosen["threshold"]),
            "gain": float(chosen["gini_gain"]),

            "greedy_two_step_gain":
                float(scores[0]),

            "selected_two_step_gain":
                float(scores[best_idx]),

            "lookahead_improvement":
                max(
                    float(scores[best_idx] - scores[0]),
                    0.0
                ),

            "selected_candidate_rank":
                best_idx + 1,

            "child_feature_count":
                len(child_features),

            "evaluated_candidates":
                len(scores),

            "split_changed":
                best_idx != 0
        }


    # ========================================================
    # 5. ASPT + LLDT 트리 성장
    # ========================================================

    def _grow_tree(self, X, y, depth):

        node_id = self.n_nodes_
        self.n_nodes_ += 1

        self.depth_ = max(self.depth_, depth)

        # 기존 ASPT 분할 종료 조건

        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(y) < 2 * self.min_samples_leaf
            or len(np.unique(y)) == 1
        ):
            return self._make_leaf(y)


        # ----------------------------------------------------
        # A. 실제 노드의 전체 후보 탐색
        # ----------------------------------------------------

        count_before = self.split_eval_count_

        candidates = self._get_candidates(X, y)

        base_evals = (
            self.split_eval_count_ - count_before
        )

        self.base_split_evals_ += base_evals

        if not candidates:
            return self._make_leaf(y)

        results = []

        for feature, candidate in candidates.items():

            best_idx = np.argmax(candidate["gains"])

            results.append({

                "feature": feature,

                "threshold":
                    candidate["thresholds"][best_idx],

                "gini_gain":
                    candidate["gains"][best_idx]
            })

        feature_results = pd.DataFrame(results)

        feature_results = feature_results.sort_values(
            ["gini_gain", "feature"],
            ascending=[False, True]
        ).reset_index(drop=True)

        best = feature_results.iloc[0]

        G_max = float(best["gini_gain"])


        # ----------------------------------------------------
        # B. 기존 Adaptive 확률 계산
        # ----------------------------------------------------

        relative_gap = calculate_relative_gap(
            feature_results,
            epsilon=self.epsilon
        )

        p_node = self._get_split_probability(
            feature_results
        )


        # ----------------------------------------------------
        # C. 기존 Selective 후보 제한
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # D. 분할 경로 초기화
        # ----------------------------------------------------

        used_lookahead = False
        lookahead_changed = False

        lookahead_improvement = None

        greedy_two_step_gain = None
        selected_two_step_gain = None

        selected_candidate_rank = None

        child_feature_count = 0
        evaluated_candidates = 0

        extra_evals = 0


        # ----------------------------------------------------
        # E. Selective Random 경로
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # F. 비무작위 분할 경로
        # ----------------------------------------------------

        else:

            feature = int(best["feature"])
            threshold = float(best["threshold"])
            selected_gain = G_max

            split_type = "greedy"

            # 고운의 LLDT 탐색 가능 조건

            can_lookahead = (
                self.use_lookahead
                and depth + 2 <= self.max_depth
                and len(y) >= 3 * self.min_samples_leaf
                and len(feature_results) >= 2
            )

            if can_lookahead:

                before_la = self.split_eval_count_

                la = self._limited_lookahead(
                    X,
                    y,
                    depth,
                    feature_results
                )

                extra_evals = (
                    self.split_eval_count_ - before_la
                )

                self.extra_split_evals_ += extra_evals

                used_lookahead = True

                self.n_lookahead_nodes_ += 1

                feature = la["feature"]
                threshold = la["threshold"]
                selected_gain = la["gain"]

                lookahead_changed = la["split_changed"]

                lookahead_improvement = (
                    la["lookahead_improvement"]
                )

                greedy_two_step_gain = (
                    la["greedy_two_step_gain"]
                )

                selected_two_step_gain = (
                    la["selected_two_step_gain"]
                )

                selected_candidate_rank = (
                    la["selected_candidate_rank"]
                )

                child_feature_count = (
                    la["child_feature_count"]
                )

                evaluated_candidates = (
                    la["evaluated_candidates"]
                )

                split_type = "lookahead"


        # ----------------------------------------------------
        # G. Zero Gain 종료 조건 통제
        # ----------------------------------------------------

        if (
            self.stop_zero_gain
            and selected_gain <= self.gain_tol
        ):
            return self._make_leaf(y)


        # 실제 수행한 분할 경로 기록

        if split_type == "random":
            self.random_split_count_ += 1

        elif split_type == "greedy":
            self.greedy_split_count_ += 1

        if lookahead_changed:
            self.lookahead_changed_count_ += 1


        # ----------------------------------------------------
        # H. 노드별 상세 로그
        # ----------------------------------------------------

        _, counts = np.unique(y, return_counts=True)

        probs = counts / len(y)

        entropy = -np.sum(
            probs * np.log2(probs)
        )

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

            "alpha": self.alpha,
            "gain_cutoff": gain_cutoff,

            "total_candidates": total_candidates,
            "eligible_candidates": eligible_count,

            "eligible_ratio":
                eligible_count / total_candidates,

            "gain_retention":
                selected_gain / G_max
                if G_max > 0 else None,

            "used_lookahead": used_lookahead,

            "lookahead_changed":
                lookahead_changed,

            "lookahead_improvement":
                lookahead_improvement,

            "greedy_two_step_gain":
                greedy_two_step_gain,

            "selected_two_step_gain":
                selected_two_step_gain,

            "selected_candidate_rank":
                selected_candidate_rank,

            "parent_k": self.parent_k,

            "child_feature_count":
                child_feature_count,

            "evaluated_candidates":
                evaluated_candidates,

            "base_split_evals": base_evals,

            "extra_split_evals": extra_evals,

            "split_eval_count":
                base_evals + extra_evals
        })


        # ----------------------------------------------------
        # I. 실제 자식 노드 생성
        # ----------------------------------------------------

        left = X[:, feature] < threshold
        right = ~left

        assert left.sum() >= self.min_samples_leaf
        assert right.sum() >= self.min_samples_leaf

        return {

            "is_leaf": False,

            "feature": feature,
            "threshold": threshold,

            "left": self._grow_tree(
                X[left],
                y[left],
                depth + 1
            ),

            "right": self._grow_tree(
                X[right],
                y[right],
                depth + 1
            )
        }


    # ========================================================
    # 6. 계산 비용 및 트리 복잡도
    # ========================================================

    def complexity(self):

        result = super().complexity()

        result.update({

            "base_split_evals":
                self.base_split_evals_,

            "extra_split_evals":
                self.extra_split_evals_,

            "lookahead_nodes":
                self.n_lookahead_nodes_,

            "lookahead_changed_count":
                self.lookahead_changed_count_,

            "greedy_split_count":
                self.greedy_split_count_
        })

        return result
