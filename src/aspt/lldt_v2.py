"""
LLDT v2 (고운, LLDT_v2_Research.ipynb main 커밋 3398630) — 자동 생성 파일, 직접 고치지 말 것.

scripts/build_lldt_v2.py 가 노트북과 같은 셀·같은 문자열 치환으로 조립했다. 알고리즘은 바꾸지 않았다.
최종 설정(노트북 STEP 32): parent_k=3, child_feature_rule="sqrt", diversity_weight=0.5,
pool_factor=5, child_method="hybrid", 원본 class_separation_scores 사용.
공통 실험 환경에서는 맨 아래 LLDTv2Model 을 쓴다.
"""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aspt.spt import CART, gini_impurity

# 노트북 공통 설정 (LLDT_Research 셀 4, LLDT_v2 셀 1과 같은 값)
MAX_DEPTH = 5
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 2
EPSILON = 1e-6
ALLOW_ZERO_GAIN = True



# ---- LLDT_Research 셀 13~15: 분할 평가 엔진


GAIN_TOL = 1e-12


@dataclass(frozen=True)
class SplitCandidate:

    feature: int
    threshold: float
    gain: float


def make_evaluator(y):

    evaluator = CART(
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        epsilon=EPSILON,
        random_state=42
    )

    # 팀 CART 내부 후보 평가 함수에 필요한 속성
    evaluator.n_classes_ = int(np.max(y)) + 1
    evaluator.split_eval_count_ = 0

    return evaluator


def get_ranked_candidates(
    evaluator,
    X,
    y,
    depth,
    mode="feature"
):

    if mode not in ("feature", "all"):
        raise ValueError("Invalid candidate mode")

    # 팀 공통 종료 조건
    if (
        depth >= MAX_DEPTH
        or len(y) < MIN_SAMPLES_SPLIT
        or len(y) < 2 * MIN_SAMPLES_LEAF
        or len(np.unique(y)) == 1
    ):
        return []

    raw_candidates = evaluator._get_candidates(X, y)

    ranked = []

    for feature, result in raw_candidates.items():

        thresholds = result["thresholds"]
        gains = result["gains"]

        if mode == "feature":

            # 변수별 최적 임계값 하나만 선택
            indices = [int(np.argmax(gains))]

        else:

            # 전체 유효 임계값 포함
            indices = range(len(gains))

        for idx in indices:

            ranked.append(
                SplitCandidate(
                    feature=int(feature),
                    threshold=float(thresholds[idx]),
                    gain=float(gains[idx])
                )
            )

    # Gain 내림차순, 변수 및 임계값 오름차순
    ranked.sort(
        key=lambda c: (
            -c.gain,
            c.feature,
            c.threshold
        )
    )

    return ranked


def best_child_gain(
    evaluator,
    X,
    y,
    depth
):

    candidates = get_ranked_candidates(
        evaluator,
        X,
        y,
        depth,
        mode="feature"
    )

    if not candidates:
        return 0.0

    return candidates[0].gain


def evaluate_two_step(
    evaluator,
    X,
    y,
    candidate,
    depth
):

    n = len(y)

    count_before = evaluator.split_eval_count_

    # STEP 1: 현재 후보를 기준으로 가상 분할
    left_mask = (
        X[:, candidate.feature]
        < candidate.threshold
    )

    right_mask = ~left_mask

    X_left = X[left_mask]
    y_left = y[left_mask]

    X_right = X[right_mask]
    y_right = y[right_mask]

    n_left = len(y_left)
    n_right = len(y_right)

    assert n_left >= MIN_SAMPLES_LEAF
    assert n_right >= MIN_SAMPLES_LEAF

    # 실제 분할과 후보 Gain이 일치하는지 검증
    actual_gain = (
        gini_impurity(y)
        - (n_left / n) * gini_impurity(y_left)
        - (n_right / n) * gini_impurity(y_right)
    )

    assert np.isclose(
        candidate.gain,
        actual_gain,
        atol=1e-10
    )

    # STEP 2: 두 자식 노드의 최적 분할 탐색
    left_gain = best_child_gain(
        evaluator,
        X_left,
        y_left,
        depth + 1
    )

    right_gain = best_child_gain(
        evaluator,
        X_right,
        y_right,
        depth + 1
    )

    # 2-step 전체 개선량
    two_step_gain = (
        candidate.gain
        + (n_left / n) * left_gain
        + (n_right / n) * right_gain
    )

    extra_evals = (
        evaluator.split_eval_count_
        - count_before
    )

    assert two_step_gain >= -GAIN_TOL

    assert (
        two_step_gain
        <= gini_impurity(y) + 1e-10
    )

    return {
        "feature": candidate.feature,
        "threshold": candidate.threshold,

        "one_step_gain": candidate.gain,

        "n_left": n_left,
        "n_right": n_right,

        "left_best_gain": left_gain,
        "right_best_gain": right_gain,

        "two_step_gain": two_step_gain,

        "extra_split_evals": extra_evals
    }


def lookahead_search(
    X,
    y,
    depth=0,
    top_k=3,
    candidate_mode="feature"
):

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive")

    if depth + 2 > MAX_DEPTH:
        return None, pd.DataFrame()

    evaluator = make_evaluator(y)

    # 현재 노드 분할 후보 탐색
    ranked = get_ranked_candidates(
        evaluator,
        X,
        y,
        depth,
        mode=candidate_mode
    )

    if not ranked:
        return None, pd.DataFrame()

    # 현재 노드의 기본 평가 횟수
    base_evals = evaluator.split_eval_count_

    # Full / Top-K 탐색 선택
    if top_k is None:
        selected = ranked
    else:
        selected = ranked[:top_k]

    rows = []

    for rank, candidate in enumerate(
        selected, start=1
    ):

        result = evaluate_two_step(
            evaluator,
            X,
            y,
            candidate,
            depth
        )

        result["candidate_rank"] = rank

        rows.append(result)

    candidate_df = pd.DataFrame(rows)

    # 1-step Greedy 시작 후보의 2-step Gain
    greedy = candidate_df.iloc[0]

    # 2-step Gain 최대 후보
    # 실질적으로 동점이면 기존 순위가 높은 후보 유지
    max_two_step = (
        candidate_df["two_step_gain"].max()
    )

    best = candidate_df.loc[
        candidate_df["two_step_gain"]
        >= max_two_step - GAIN_TOL
    ].iloc[0]

    improvement = max(
        float(
            best["two_step_gain"]
            - greedy["two_step_gain"]
        ),
        0.0
    )

    extra_evals = int(
        candidate_df["extra_split_evals"].sum()
    )

    total_evals = evaluator.split_eval_count_

    assert total_evals == (
        base_evals + extra_evals
    )

    assert improvement >= 0

    summary = {

        "n_samples": len(y),
        "depth": depth,

        "candidate_mode": candidate_mode,

        "n_ranked_candidates": len(ranked),
        "n_searched_candidates": len(selected),

        "greedy_feature":
            int(greedy["feature"]),

        "greedy_threshold":
            float(greedy["threshold"]),

        "greedy_one_step_gain":
            float(greedy["one_step_gain"]),

        "greedy_two_step_gain":
            float(greedy["two_step_gain"]),

        "lookahead_feature":
            int(best["feature"]),

        "lookahead_threshold":
            float(best["threshold"]),

        "lookahead_two_step_gain":
            float(best["two_step_gain"]),

        "lookahead_improvement":
            improvement,

        "selected_candidate_rank":
            int(best["candidate_rank"]),

        "split_changed":
            int(best["candidate_rank"]) != 1,

        "base_split_evals":
            int(base_evals),

        "extra_split_evals":
            extra_evals,

        "total_split_evals":
            int(total_evals)
    }

    return summary, candidate_df


# ---- LLDT_Research 셀 41 → 노트북 STEP 11 치환: BaselineDecisionTree


class BaselineDecisionTree:

    def __init__(
        self,
        policy="top3",
        child_feature_rule="sqrt",
        parent_k=3
    ):

        allowed = {
            "greedy",
            "full",
            "feature_full",
            "top3",
            "optimized",
            "limited"
        }

        if policy not in allowed:
            raise ValueError("Invalid policy")

        if parent_k < 1:
            raise ValueError("parent_k must be positive")

        self.policy = policy
        self.child_feature_rule = child_feature_rule
        self.parent_k = int(parent_k)

    # --------------------------------------------------------
    # 1. 제한적 탐색 변수 수
    # --------------------------------------------------------

    def _get_child_feature_count(self, p):

        if self.child_feature_rule == "sqrt":

            return min(
                p,
                max(3, int(np.ceil(np.sqrt(p))))
            )

        if isinstance(
            self.child_feature_rule, int
        ):

            return min(
                p,
                max(1, self.child_feature_rule)
            )

        raise ValueError("Invalid feature rule")

    # --------------------------------------------------------
    # 2. 가상 자식 노드 탐색 변수 선정
    # STEP 26에서 추가된 메서드
    # --------------------------------------------------------

    def _select_child_features(self, ranked, q):

        return np.array(
            [
                c.feature
                for c in ranked[:q]
            ],
            dtype=int
        )

    # --------------------------------------------------------
    # 3. 모델 학습
    # --------------------------------------------------------

    def fit(self, X, y):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        self.classes_, y_encoded = np.unique(
            y,
            return_inverse=True
        )

        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        self.evaluator_ = make_evaluator(
            y_encoded
        )

        self.base_split_evals_ = 0
        self.extra_split_evals_ = 0

        self.n_nodes_ = 0
        self.n_leaves_ = 0
        self.n_lookahead_nodes_ = 0

        self.max_observed_depth_ = 0

        self.logs_ = []

        self.tree_ = self._grow(
            X,
            y_encoded,
            depth=0
        )

        return self

    # --------------------------------------------------------
    # 4. Leaf 생성
    # --------------------------------------------------------

    def _leaf(self, y):

        counts = np.bincount(
            y,
            minlength=self.n_classes_
        )

        self.n_leaves_ += 1

        return {
            "is_leaf": True,
            "proba": counts / counts.sum()
        }

    # --------------------------------------------------------
    # 5. 자식 노드 최적 Gain
    # --------------------------------------------------------

    def _child_gain(
        self,
        X,
        y,
        depth,
        features=None
    ):

        if features is not None:
            X = X[:, features]

        return best_child_gain(
            self.evaluator_,
            X,
            y,
            depth
        )

    # --------------------------------------------------------
    # 6. 트리 성장
    # --------------------------------------------------------

    def _grow(self, X, y, depth):

        node_id = self.n_nodes_ + 1
        self.n_nodes_ += 1

        self.max_observed_depth_ = max(
            self.max_observed_depth_,
            depth
        )

        # ----------------------------------------------------
        # Leaf 종료 조건
        # ----------------------------------------------------

        if (
            depth >= MAX_DEPTH
            or len(y) < MIN_SAMPLES_SPLIT
            or len(y) < 2 * MIN_SAMPLES_LEAF
            or len(np.unique(y)) == 1
        ):

            return self._leaf(y)

        # ----------------------------------------------------
        # 실제 노드에서는 전체 변수 평가
        # ----------------------------------------------------

        before = self.evaluator_.split_eval_count_

        # Full LA만 모든 유효 임계값을 후보로 사용
        # 나머지는 변수별 최적 임계값 사용

        mode = (
            "all"
            if self.policy == "full"
            else "feature"
        )

        ranked = get_ranked_candidates(
            self.evaluator_,
            X,
            y,
            depth,
            mode=mode
        )

        base_evals = (
            self.evaluator_.split_eval_count_
            - before
        )

        self.base_split_evals_ += base_evals

        if not ranked:

            return self._leaf(y)

        greedy = ranked[0]
        chosen = greedy

        # ----------------------------------------------------
        # Look-ahead 수행 가능 여부
        # ----------------------------------------------------

        use_la = (
            self.policy != "greedy"
            and depth + 2 <= MAX_DEPTH
            and len(y) >= 3 * MIN_SAMPLES_LEAF
            and len(ranked) >= 2
        )

        extra_evals = 0
        child_feature_count = 0
        evaluated_candidates = 0

        # ----------------------------------------------------
        # 7. Look-ahead 분할 후보 평가
        # ----------------------------------------------------

        if use_la:

            self.n_lookahead_nodes_ += 1

            # Full / Feature-wise:
            # 모든 ranked 후보 탐색
            #
            # Top-K / Optimized / LLDT:
            # 상위 parent_k개 후보 탐색

            candidates = (
                ranked
                if self.policy in (
                    "full",
                    "feature_full"
                )
                else ranked[:self.parent_k]
            )

            # ------------------------------------------------
            # LLDT: 가상 자식 노드 탐색 변수 제한
            # ------------------------------------------------

            if self.policy == "limited":

                q = self._get_child_feature_count(
                    X.shape[1]
                )

                # STEP 26 수정 부분
                # 변수 선정 방식을 별도 메서드로 분리

                child_features = (
                    self._select_child_features(
                        ranked,
                        q
                    )
                )

                child_feature_count = len(
                    child_features
                )

            else:

                child_features = None

                child_feature_count = X.shape[1]

            before_la = (
                self.evaluator_.split_eval_count_
            )

            scores = []
            searched = []

            parent_gini = gini_impurity(y)

            cache = {}

            # ------------------------------------------------
            # 부모 후보별 2-step Gain 계산
            # ------------------------------------------------

            for candidate in candidates:

                mask = (
                    X[:, candidate.feature]
                    < candidate.threshold
                )

                masks = [
                    mask,
                    ~mask
                ]

                ys = [
                    y[m] for m in masks
                ]

                weights = np.array([
                    len(ys[0]) / len(y),
                    len(ys[1]) / len(y)
                ])

                # --------------------------------------------
                # Optimized Look-ahead
                # --------------------------------------------

                if self.policy == "optimized":

                    canonical = (
                        mask
                        if mask[0]
                        else ~mask
                    )

                    key = np.packbits(
                        canonical
                    ).tobytes()

                    # 동일 분할 후보 재사용

                    if key in cache:

                        gains = (
                            cache[key]
                            if mask[0]
                            else cache[key][::-1]
                        )

                    else:

                        impurities = np.array([
                            gini_impurity(ys[0]),
                            gini_impurity(ys[1])
                        ])

                        first = int(
                            np.argmax(
                                weights * impurities
                            )
                        )

                        second = 1 - first

                        gains = np.zeros(2)

                        gains[first] = self._child_gain(
                            X[masks[first]],
                            ys[first],
                            depth + 1
                        )

                        # Upper Bound Pruning

                        upper = (
                            candidate.gain
                            + weights[first]
                            * gains[first]
                            + weights[second]
                            * impurities[second]
                        )

                        if (
                            scores
                            and upper
                            < max(scores) - GAIN_TOL
                        ):

                            continue

                        gains[second] = self._child_gain(
                            X[masks[second]],
                            ys[second],
                            depth + 1
                        )

                        cache[key] = (
                            gains.copy()
                            if mask[0]
                            else gains[::-1].copy()
                        )

                # --------------------------------------------
                # Full / Feature-wise / Top-K / LLDT
                # --------------------------------------------

                else:

                    gains = np.array([
                        self._child_gain(
                            X[masks[j]],
                            ys[j],
                            depth + 1,
                            features=child_features
                        )
                        for j in range(2)
                    ])

                # --------------------------------------------
                # 최종 2-step Gain
                # --------------------------------------------

                score = (
                    candidate.gain
                    + np.dot(weights, gains)
                )

                scores.append(
                    float(score)
                )

                searched.append(candidate)

                # 최대 가능 Gain 도달 시 탐색 종료

                if (
                    self.policy == "optimized"
                    and parent_gini - score
                    <= GAIN_TOL / 10
                ):

                    break

            # ------------------------------------------------
            # 최적 부모 분할 후보 선택
            # ------------------------------------------------

            if scores:

                scores = np.asarray(scores)

                tied_indices = np.flatnonzero(
                    scores >= scores.max() - GAIN_TOL
                )

                best_idx = min(
                    tied_indices,
                    key=lambda i: (
                        searched[i].feature,
                        searched[i].threshold
                    )
                )

                chosen = searched[best_idx]

            evaluated_candidates = len(scores)

            extra_evals = (
                self.evaluator_.split_eval_count_
                - before_la
            )

            self.extra_split_evals_ += extra_evals

        # ----------------------------------------------------
        # 기존 모델과 동일한 Gain 종료 조건
        # ----------------------------------------------------

        if not ALLOW_ZERO_GAIN and chosen.gain <= GAIN_TOL:

            return self._leaf(y)

        # ----------------------------------------------------
        # 8. 실제 분할 및 재귀적 트리 성장
        # ----------------------------------------------------

        mask = (
            X[:, chosen.feature]
            < chosen.threshold
        )

        assert mask.sum() >= MIN_SAMPLES_LEAF

        assert (
            (~mask).sum()
            >= MIN_SAMPLES_LEAF
        )

        # ----------------------------------------------------
        # 노드별 상세 정보 저장
        # ----------------------------------------------------

        self.logs_.append({

            "node_id":
                node_id,

            "depth":
                depth,

            "n_samples":
                len(y),

            "gini":
                gini_impurity(y),

            "greedy_feature":
                greedy.feature,

            "greedy_gain":
                greedy.gain,

            "selected_feature":
                chosen.feature,

            "selected_threshold":
                chosen.threshold,

            "selected_gain":
                chosen.gain,

            "used_lookahead":
                use_la,

            "parent_k":
                self.parent_k,

            "child_feature_count":
                child_feature_count,

            "evaluated_candidates":
                evaluated_candidates,

            "base_split_evals":
                base_evals,

            "extra_split_evals":
                extra_evals
        })

        return {

            "is_leaf":
                False,

            "feature":
                chosen.feature,

            "threshold":
                chosen.threshold,

            "left": self._grow(
                X[mask],
                y[mask],
                depth + 1
            ),

            "right": self._grow(
                X[~mask],
                y[~mask],
                depth + 1
            )
        }

    # --------------------------------------------------------
    # 9. 개별 표본 예측
    # --------------------------------------------------------

    def _predict_one(self, x):

        node = self.tree_

        while not node["is_leaf"]:

            if (
                x[node["feature"]]
                < node["threshold"]
            ):

                node = node["left"]

            else:

                node = node["right"]

        return node["proba"]

    # --------------------------------------------------------
    # 10. 클래스 확률 예측
    # --------------------------------------------------------

    def predict_proba(self, X):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        return np.array([
            self._predict_one(x)
            for x in X
        ])

    # --------------------------------------------------------
    # 11. 클래스 예측
    # --------------------------------------------------------

    def predict(self, X):

        indices = np.argmax(
            self.predict_proba(X),
            axis=1
        )

        return self.classes_[indices]

    # --------------------------------------------------------
    # 12. 계산 비용 및 트리 복잡도
    # --------------------------------------------------------

    def complexity(self):

        return {

            "n_nodes":
                self.n_nodes_,

            "n_leaves":
                self.n_leaves_,

            "depth":
                self.max_observed_depth_,

            "lookahead_nodes":
                self.n_lookahead_nodes_,

            "base_split_evals":
                self.base_split_evals_,

            "extra_split_evals":
                self.extra_split_evals_,

            "total_split_evals": (
                self.base_split_evals_
                + self.extra_split_evals_
            )
        }

    # --------------------------------------------------------
    # 13. 노드 로그 반환
    # --------------------------------------------------------

    def node_logs(self):

        return self.logs_


# ============================================================



# ---- 노트북 STEP 24 치환: ConfigurableDecisionTree


class ConfigurableDecisionTree:

    def __init__(
        self,
        policy="top3",
        child_feature_rule="sqrt",
        parent_k=3
    ):

        allowed = {
            "greedy",
            "full",
            "feature_full",
            "top3",
            "optimized",
            "limited"
        }

        if policy not in allowed:
            raise ValueError("Invalid policy")

        if parent_k < 1:
            raise ValueError("parent_k must be positive")

        self.policy = policy
        self.child_feature_rule = child_feature_rule
        self.parent_k = int(parent_k)

    # --------------------------------------------------------
    # 1. 제한적 탐색 변수 수
    # --------------------------------------------------------

    def _get_child_feature_count(self, p):

        if self.child_feature_rule == "sqrt":

            return min(
                p,
                max(3, int(np.ceil(np.sqrt(p))))
            )

        if isinstance(
            self.child_feature_rule, int
        ):

            return min(
                p,
                max(1, self.child_feature_rule)
            )

        raise ValueError("Invalid feature rule")

    # --------------------------------------------------------
    # 2. 가상 자식 노드 탐색 변수 선정
    # STEP 26에서 추가된 메서드
    # --------------------------------------------------------

    def _select_child_features(self, ranked, q):

        return np.array(
            [
                c.feature
                for c in ranked[:q]
            ],
            dtype=int
        )

    # --------------------------------------------------------
    # 3. 모델 학습
    # --------------------------------------------------------


    def _select_parent_candidates(self, X, ranked):

        if self.policy in ("full", "feature_full"):
            return ranked

        return ranked[:self.parent_k]

    def fit(self, X, y):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        self.classes_, y_encoded = np.unique(
            y,
            return_inverse=True
        )

        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        self.evaluator_ = make_evaluator(
            y_encoded
        )

        self.base_split_evals_ = 0
        self.extra_split_evals_ = 0

        self.n_nodes_ = 0
        self.n_leaves_ = 0
        self.n_lookahead_nodes_ = 0

        self.max_observed_depth_ = 0

        self.logs_ = []

        self.tree_ = self._grow(
            X,
            y_encoded,
            depth=0
        )

        return self

    # --------------------------------------------------------
    # 4. Leaf 생성
    # --------------------------------------------------------

    def _leaf(self, y):

        counts = np.bincount(
            y,
            minlength=self.n_classes_
        )

        self.n_leaves_ += 1

        return {
            "is_leaf": True,
            "proba": counts / counts.sum()
        }

    # --------------------------------------------------------
    # 5. 자식 노드 최적 Gain
    # --------------------------------------------------------

    def _child_gain(
        self,
        X,
        y,
        depth,
        features=None
    ):

        if features is not None:
            X = X[:, features]

        return best_child_gain(
            self.evaluator_,
            X,
            y,
            depth
        )

    # --------------------------------------------------------
    # 6. 트리 성장
    # --------------------------------------------------------

    def _grow(self, X, y, depth):

        node_id = self.n_nodes_ + 1
        self.n_nodes_ += 1

        self.max_observed_depth_ = max(
            self.max_observed_depth_,
            depth
        )

        # ----------------------------------------------------
        # Leaf 종료 조건
        # ----------------------------------------------------

        if (
            depth >= MAX_DEPTH
            or len(y) < MIN_SAMPLES_SPLIT
            or len(y) < 2 * MIN_SAMPLES_LEAF
            or len(np.unique(y)) == 1
        ):

            return self._leaf(y)

        # ----------------------------------------------------
        # 실제 노드에서는 전체 변수 평가
        # ----------------------------------------------------

        before = self.evaluator_.split_eval_count_

        # Full LA만 모든 유효 임계값을 후보로 사용
        # 나머지는 변수별 최적 임계값 사용

        mode = (
            "all"
            if self.policy == "full"
            else "feature"
        )

        ranked = get_ranked_candidates(
            self.evaluator_,
            X,
            y,
            depth,
            mode=mode
        )

        base_evals = (
            self.evaluator_.split_eval_count_
            - before
        )

        self.base_split_evals_ += base_evals

        if not ranked:

            return self._leaf(y)

        greedy = ranked[0]
        chosen = greedy

        # ----------------------------------------------------
        # Look-ahead 수행 가능 여부
        # ----------------------------------------------------

        use_la = (
            self.policy != "greedy"
            and depth + 2 <= MAX_DEPTH
            and len(y) >= 3 * MIN_SAMPLES_LEAF
            and len(ranked) >= 2
        )

        extra_evals = 0
        child_feature_count = 0
        evaluated_candidates = 0

        # ----------------------------------------------------
        # 7. Look-ahead 분할 후보 평가
        # ----------------------------------------------------

        if use_la:

            self.n_lookahead_nodes_ += 1

            # Full / Feature-wise:
            # 모든 ranked 후보 탐색
            #
            # Top-K / Optimized / LLDT:
            # 상위 parent_k개 후보 탐색

            candidates = self._select_parent_candidates(
                X, ranked
            )

            # ------------------------------------------------
            # LLDT: 가상 자식 노드 탐색 변수 제한
            # ------------------------------------------------

            if self.policy == "limited":

                q = self._get_child_feature_count(
                    X.shape[1]
                )

                # STEP 26 수정 부분
                # 변수 선정 방식을 별도 메서드로 분리

                child_features = (
                    self._select_child_features(
                        ranked,
                        q
                    )
                )

                child_feature_count = len(
                    child_features
                )

            else:

                child_features = None

                child_feature_count = X.shape[1]

            before_la = (
                self.evaluator_.split_eval_count_
            )

            scores = []
            searched = []

            parent_gini = gini_impurity(y)

            cache = {}

            # ------------------------------------------------
            # 부모 후보별 2-step Gain 계산
            # ------------------------------------------------

            for candidate in candidates:

                mask = (
                    X[:, candidate.feature]
                    < candidate.threshold
                )

                masks = [
                    mask,
                    ~mask
                ]

                ys = [
                    y[m] for m in masks
                ]

                weights = np.array([
                    len(ys[0]) / len(y),
                    len(ys[1]) / len(y)
                ])

                # --------------------------------------------
                # Optimized Look-ahead
                # --------------------------------------------

                if self.policy == "optimized":

                    canonical = (
                        mask
                        if mask[0]
                        else ~mask
                    )

                    key = np.packbits(
                        canonical
                    ).tobytes()

                    # 동일 분할 후보 재사용

                    if key in cache:

                        gains = (
                            cache[key]
                            if mask[0]
                            else cache[key][::-1]
                        )

                    else:

                        impurities = np.array([
                            gini_impurity(ys[0]),
                            gini_impurity(ys[1])
                        ])

                        first = int(
                            np.argmax(
                                weights * impurities
                            )
                        )

                        second = 1 - first

                        gains = np.zeros(2)

                        gains[first] = self._child_gain(
                            X[masks[first]],
                            ys[first],
                            depth + 1
                        )

                        # Upper Bound Pruning

                        upper = (
                            candidate.gain
                            + weights[first]
                            * gains[first]
                            + weights[second]
                            * impurities[second]
                        )

                        if (
                            scores
                            and upper
                            < max(scores) - GAIN_TOL
                        ):

                            continue

                        gains[second] = self._child_gain(
                            X[masks[second]],
                            ys[second],
                            depth + 1
                        )

                        cache[key] = (
                            gains.copy()
                            if mask[0]
                            else gains[::-1].copy()
                        )

                # --------------------------------------------
                # Full / Feature-wise / Top-K / LLDT
                # --------------------------------------------

                else:

                    gains = np.array([
                        self._child_gain(
                            X[masks[j]],
                            ys[j],
                            depth + 1,
                            features=child_features
                        )
                        for j in range(2)
                    ])

                # --------------------------------------------
                # 최종 2-step Gain
                # --------------------------------------------

                score = (
                    candidate.gain
                    + np.dot(weights, gains)
                )

                scores.append(
                    float(score)
                )

                searched.append(candidate)

                # 최대 가능 Gain 도달 시 탐색 종료

                if (
                    self.policy == "optimized"
                    and parent_gini - score
                    <= GAIN_TOL / 10
                ):

                    break

            # ------------------------------------------------
            # 최적 부모 분할 후보 선택
            # ------------------------------------------------

            if scores:

                scores = np.asarray(scores)

                tied_indices = np.flatnonzero(
                    scores >= scores.max() - GAIN_TOL
                )

                best_idx = min(
                    tied_indices,
                    key=lambda i: (
                        searched[i].feature,
                        searched[i].threshold
                    )
                )

                chosen = searched[best_idx]

            evaluated_candidates = len(scores)

            extra_evals = (
                self.evaluator_.split_eval_count_
                - before_la
            )

            self.extra_split_evals_ += extra_evals

        # ----------------------------------------------------
        # 기존 모델과 동일한 Gain 종료 조건
        # ----------------------------------------------------

        if not ALLOW_ZERO_GAIN and chosen.gain <= GAIN_TOL:

            return self._leaf(y)

        # ----------------------------------------------------
        # 8. 실제 분할 및 재귀적 트리 성장
        # ----------------------------------------------------

        mask = (
            X[:, chosen.feature]
            < chosen.threshold
        )

        assert mask.sum() >= MIN_SAMPLES_LEAF

        assert (
            (~mask).sum()
            >= MIN_SAMPLES_LEAF
        )

        # ----------------------------------------------------
        # 노드별 상세 정보 저장
        # ----------------------------------------------------

        self.logs_.append({

            "node_id":
                node_id,

            "depth":
                depth,

            "n_samples":
                len(y),

            "gini":
                gini_impurity(y),

            "greedy_feature":
                greedy.feature,

            "greedy_gain":
                greedy.gain,

            "selected_feature":
                chosen.feature,

            "selected_threshold":
                chosen.threshold,

            "selected_gain":
                chosen.gain,

            "used_lookahead":
                use_la,

            "parent_k":
                self.parent_k,

            "child_feature_count":
                child_feature_count,

            "evaluated_candidates":
                evaluated_candidates,

            "base_split_evals":
                base_evals,

            "extra_split_evals":
                extra_evals
        })

        return {

            "is_leaf":
                False,

            "feature":
                chosen.feature,

            "threshold":
                chosen.threshold,

            "left": self._grow(
                X[mask],
                y[mask],
                depth + 1
            ),

            "right": self._grow(
                X[~mask],
                y[~mask],
                depth + 1
            )
        }

    # --------------------------------------------------------
    # 9. 개별 표본 예측
    # --------------------------------------------------------

    def _predict_one(self, x):

        node = self.tree_

        while not node["is_leaf"]:

            if (
                x[node["feature"]]
                < node["threshold"]
            ):

                node = node["left"]

            else:

                node = node["right"]

        return node["proba"]

    # --------------------------------------------------------
    # 10. 클래스 확률 예측
    # --------------------------------------------------------

    def predict_proba(self, X):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        return np.array([
            self._predict_one(x)
            for x in X
        ])

    # --------------------------------------------------------
    # 11. 클래스 예측
    # --------------------------------------------------------

    def predict(self, X):

        indices = np.argmax(
            self.predict_proba(X),
            axis=1
        )

        return self.classes_[indices]

    # --------------------------------------------------------
    # 12. 계산 비용 및 트리 복잡도
    # --------------------------------------------------------

    def complexity(self):

        return {

            "n_nodes":
                self.n_nodes_,

            "n_leaves":
                self.n_leaves_,

            "depth":
                self.max_observed_depth_,

            "lookahead_nodes":
                self.n_lookahead_nodes_,

            "base_split_evals":
                self.base_split_evals_,

            "extra_split_evals":
                self.extra_split_evals_,

            "total_split_evals": (
                self.base_split_evals_
                + self.extra_split_evals_
            )
        }

    # --------------------------------------------------------
    # 13. 노드 로그 반환
    # --------------------------------------------------------

    def node_logs(self):

        return self.logs_


# ============================================================



# ---- 노트북 STEP 28 치환: AdaptiveChildDecisionTree


class AdaptiveChildDecisionTree:

    def __init__(
        self,
        policy="top3",
        child_feature_rule="sqrt",
        parent_k=3
    ):

        allowed = {
            "greedy",
            "full",
            "feature_full",
            "top3",
            "optimized",
            "limited"
        }

        if policy not in allowed:
            raise ValueError("Invalid policy")

        if parent_k < 1:
            raise ValueError("parent_k must be positive")

        self.policy = policy
        self.child_feature_rule = child_feature_rule
        self.parent_k = int(parent_k)

    # --------------------------------------------------------
    # 1. 제한적 탐색 변수 수
    # --------------------------------------------------------

    def _get_child_feature_count(self, p):

        if self.child_feature_rule == "sqrt":

            return min(
                p,
                max(3, int(np.ceil(np.sqrt(p))))
            )

        if isinstance(
            self.child_feature_rule, int
        ):

            return min(
                p,
                max(1, self.child_feature_rule)
            )

        raise ValueError("Invalid feature rule")

    # --------------------------------------------------------
    # 2. 가상 자식 노드 탐색 변수 선정
    # STEP 26에서 추가된 메서드
    # --------------------------------------------------------

    def _select_child_features(self, ranked, q):

        return np.array(
            [
                c.feature
                for c in ranked[:q]
            ],
            dtype=int
        )

    # --------------------------------------------------------
    # 3. 모델 학습
    # --------------------------------------------------------


    def _select_parent_candidates(self, X, ranked):

        if self.policy in ("full", "feature_full"):
            return ranked

        return ranked[:self.parent_k]

    def fit(self, X, y):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        self.classes_, y_encoded = np.unique(
            y,
            return_inverse=True
        )

        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        self.evaluator_ = make_evaluator(
            y_encoded
        )

        self.base_split_evals_ = 0
        self.extra_split_evals_ = 0

        self.n_nodes_ = 0
        self.n_leaves_ = 0
        self.n_lookahead_nodes_ = 0

        self.max_observed_depth_ = 0

        self.logs_ = []

        self.tree_ = self._grow(
            X,
            y_encoded,
            depth=0
        )

        return self

    # --------------------------------------------------------
    # 4. Leaf 생성
    # --------------------------------------------------------

    def _leaf(self, y):

        counts = np.bincount(
            y,
            minlength=self.n_classes_
        )

        self.n_leaves_ += 1

        return {
            "is_leaf": True,
            "proba": counts / counts.sum()
        }

    # --------------------------------------------------------
    # 5. 자식 노드 최적 Gain
    # --------------------------------------------------------

    def _child_gain(
        self,
        X,
        y,
        depth,
        features=None
    ):

        if features is not None:
            X = X[:, features]

        return best_child_gain(
            self.evaluator_,
            X,
            y,
            depth
        )

    # --------------------------------------------------------
    # 6. 트리 성장
    # --------------------------------------------------------


    def _evaluate_virtual_child(
        self,
        X,
        y,
        depth,
        ranked,
        child_features
    ):

        return self._child_gain(
            X,
            y,
            depth,
            features=child_features
        )

    def _grow(self, X, y, depth):

        node_id = self.n_nodes_ + 1
        self.n_nodes_ += 1

        self.max_observed_depth_ = max(
            self.max_observed_depth_,
            depth
        )

        # ----------------------------------------------------
        # Leaf 종료 조건
        # ----------------------------------------------------

        if (
            depth >= MAX_DEPTH
            or len(y) < MIN_SAMPLES_SPLIT
            or len(y) < 2 * MIN_SAMPLES_LEAF
            or len(np.unique(y)) == 1
        ):

            return self._leaf(y)

        # ----------------------------------------------------
        # 실제 노드에서는 전체 변수 평가
        # ----------------------------------------------------

        before = self.evaluator_.split_eval_count_

        # Full LA만 모든 유효 임계값을 후보로 사용
        # 나머지는 변수별 최적 임계값 사용

        mode = (
            "all"
            if self.policy == "full"
            else "feature"
        )

        ranked = get_ranked_candidates(
            self.evaluator_,
            X,
            y,
            depth,
            mode=mode
        )

        base_evals = (
            self.evaluator_.split_eval_count_
            - before
        )

        self.base_split_evals_ += base_evals

        if not ranked:

            return self._leaf(y)

        greedy = ranked[0]
        chosen = greedy

        # ----------------------------------------------------
        # Look-ahead 수행 가능 여부
        # ----------------------------------------------------

        use_la = (
            self.policy != "greedy"
            and depth + 2 <= MAX_DEPTH
            and len(y) >= 3 * MIN_SAMPLES_LEAF
            and len(ranked) >= 2
        )

        extra_evals = 0
        child_feature_count = 0
        evaluated_candidates = 0

        # ----------------------------------------------------
        # 7. Look-ahead 분할 후보 평가
        # ----------------------------------------------------

        if use_la:

            self.n_lookahead_nodes_ += 1

            # Full / Feature-wise:
            # 모든 ranked 후보 탐색
            #
            # Top-K / Optimized / LLDT:
            # 상위 parent_k개 후보 탐색

            candidates = self._select_parent_candidates(
                X, ranked
            )

            # ------------------------------------------------
            # LLDT: 가상 자식 노드 탐색 변수 제한
            # ------------------------------------------------

            if self.policy == "limited":

                q = self._get_child_feature_count(
                    X.shape[1]
                )

                # STEP 26 수정 부분
                # 변수 선정 방식을 별도 메서드로 분리

                child_features = (
                    self._select_child_features(
                        ranked,
                        q
                    )
                )

                child_feature_count = len(
                    child_features
                )

            else:

                child_features = None

                child_feature_count = X.shape[1]

            before_la = (
                self.evaluator_.split_eval_count_
            )

            scores = []
            searched = []

            parent_gini = gini_impurity(y)

            cache = {}

            # ------------------------------------------------
            # 부모 후보별 2-step Gain 계산
            # ------------------------------------------------

            for candidate in candidates:

                mask = (
                    X[:, candidate.feature]
                    < candidate.threshold
                )

                masks = [
                    mask,
                    ~mask
                ]

                ys = [
                    y[m] for m in masks
                ]

                weights = np.array([
                    len(ys[0]) / len(y),
                    len(ys[1]) / len(y)
                ])

                # --------------------------------------------
                # Optimized Look-ahead
                # --------------------------------------------

                if self.policy == "optimized":

                    canonical = (
                        mask
                        if mask[0]
                        else ~mask
                    )

                    key = np.packbits(
                        canonical
                    ).tobytes()

                    # 동일 분할 후보 재사용

                    if key in cache:

                        gains = (
                            cache[key]
                            if mask[0]
                            else cache[key][::-1]
                        )

                    else:

                        impurities = np.array([
                            gini_impurity(ys[0]),
                            gini_impurity(ys[1])
                        ])

                        first = int(
                            np.argmax(
                                weights * impurities
                            )
                        )

                        second = 1 - first

                        gains = np.zeros(2)

                        gains[first] = self._child_gain(
                            X[masks[first]],
                            ys[first],
                            depth + 1
                        )

                        # Upper Bound Pruning

                        upper = (
                            candidate.gain
                            + weights[first]
                            * gains[first]
                            + weights[second]
                            * impurities[second]
                        )

                        if (
                            scores
                            and upper
                            < max(scores) - GAIN_TOL
                        ):

                            continue

                        gains[second] = self._child_gain(
                            X[masks[second]],
                            ys[second],
                            depth + 1
                        )

                        cache[key] = (
                            gains.copy()
                            if mask[0]
                            else gains[::-1].copy()
                        )

                # --------------------------------------------
                # Full / Feature-wise / Top-K / LLDT
                # --------------------------------------------

                else:

                    gains = np.array([
                        self._evaluate_virtual_child(
                            X[masks[j]],
                            ys[j],
                            depth + 1,
                            ranked,
                            child_features
                        )
                        for j in range(2)
                    ])

                # --------------------------------------------
                # 최종 2-step Gain
                # --------------------------------------------

                score = (
                    candidate.gain
                    + np.dot(weights, gains)
                )

                scores.append(
                    float(score)
                )

                searched.append(candidate)

                # 최대 가능 Gain 도달 시 탐색 종료

                if (
                    self.policy == "optimized"
                    and parent_gini - score
                    <= GAIN_TOL / 10
                ):

                    break

            # ------------------------------------------------
            # 최적 부모 분할 후보 선택
            # ------------------------------------------------

            if scores:

                scores = np.asarray(scores)

                tied_indices = np.flatnonzero(
                    scores >= scores.max() - GAIN_TOL
                )

                best_idx = min(
                    tied_indices,
                    key=lambda i: (
                        searched[i].feature,
                        searched[i].threshold
                    )
                )

                chosen = searched[best_idx]

            evaluated_candidates = len(scores)

            extra_evals = (
                self.evaluator_.split_eval_count_
                - before_la
            )

            self.extra_split_evals_ += extra_evals

        # ----------------------------------------------------
        # 기존 모델과 동일한 Gain 종료 조건
        # ----------------------------------------------------

        if not ALLOW_ZERO_GAIN and chosen.gain <= GAIN_TOL:

            return self._leaf(y)

        # ----------------------------------------------------
        # 8. 실제 분할 및 재귀적 트리 성장
        # ----------------------------------------------------

        mask = (
            X[:, chosen.feature]
            < chosen.threshold
        )

        assert mask.sum() >= MIN_SAMPLES_LEAF

        assert (
            (~mask).sum()
            >= MIN_SAMPLES_LEAF
        )

        # ----------------------------------------------------
        # 노드별 상세 정보 저장
        # ----------------------------------------------------

        self.logs_.append({

            "node_id":
                node_id,

            "depth":
                depth,

            "n_samples":
                len(y),

            "gini":
                gini_impurity(y),

            "greedy_feature":
                greedy.feature,

            "greedy_gain":
                greedy.gain,

            "selected_feature":
                chosen.feature,

            "selected_threshold":
                chosen.threshold,

            "selected_gain":
                chosen.gain,

            "used_lookahead":
                use_la,

            "parent_k":
                self.parent_k,

            "child_feature_count":
                child_feature_count,

            "evaluated_candidates":
                evaluated_candidates,

            "base_split_evals":
                base_evals,

            "extra_split_evals":
                extra_evals
        })

        return {

            "is_leaf":
                False,

            "feature":
                chosen.feature,

            "threshold":
                chosen.threshold,

            "left": self._grow(
                X[mask],
                y[mask],
                depth + 1
            ),

            "right": self._grow(
                X[~mask],
                y[~mask],
                depth + 1
            )
        }

    # --------------------------------------------------------
    # 9. 개별 표본 예측
    # --------------------------------------------------------

    def _predict_one(self, x):

        node = self.tree_

        while not node["is_leaf"]:

            if (
                x[node["feature"]]
                < node["threshold"]
            ):

                node = node["left"]

            else:

                node = node["right"]

        return node["proba"]

    # --------------------------------------------------------
    # 10. 클래스 확률 예측
    # --------------------------------------------------------

    def predict_proba(self, X):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        return np.array([
            self._predict_one(x)
            for x in X
        ])

    # --------------------------------------------------------
    # 11. 클래스 예측
    # --------------------------------------------------------

    def predict(self, X):

        indices = np.argmax(
            self.predict_proba(X),
            axis=1
        )

        return self.classes_[indices]

    # --------------------------------------------------------
    # 12. 계산 비용 및 트리 복잡도
    # --------------------------------------------------------

    def complexity(self):

        return {

            "n_nodes":
                self.n_nodes_,

            "n_leaves":
                self.n_leaves_,

            "depth":
                self.max_observed_depth_,

            "lookahead_nodes":
                self.n_lookahead_nodes_,

            "base_split_evals":
                self.base_split_evals_,

            "extra_split_evals":
                self.extra_split_evals_,

            "total_split_evals": (
                self.base_split_evals_
                + self.extra_split_evals_
            )
        }

    # --------------------------------------------------------
    # 13. 노드 로그 반환
    # --------------------------------------------------------

    def node_logs(self):

        return self.logs_


# ============================================================



# ---- LLDT_v2 셀 17, 19, 21: 부모 후보 다양성


def candidate_mask(X, candidate):

    return (
        X[:, candidate.feature]
        < candidate.threshold
    )


def partition_distance(mask_a, mask_b):

    disagreement = np.mean(
        mask_a != mask_b
    )

    return float(
        min(disagreement, 1.0 - disagreement)
    )


def mean_partition_diversity(X, candidates):

    if len(candidates) < 2:
        return 0.0

    masks = [
        candidate_mask(X, c)
        for c in candidates
    ]

    distances = []

    for i in range(len(masks)):

        for j in range(i + 1, len(masks)):

            distances.append(
                partition_distance(
                    masks[i],
                    masks[j]
                )
            )

    return float(np.mean(distances))


def select_diverse_candidates(
    X,
    ranked,
    k=3,
    diversity_weight=0.5
):

    if not 0 <= diversity_weight <= 1:
        raise ValueError("Invalid diversity weight")

    if k < 1:
        raise ValueError("k must be positive")

    if not ranked:
        return []

    k = min(k, len(ranked))

    # lambda=0이면 기존 LLDT와 동일
    if diversity_weight == 0:
        return ranked[:k]

    gains = np.asarray(
        [c.gain for c in ranked],
        dtype=np.float64
    )

    normalized_gains = (
        gains / (gains[0] + EPSILON)
    )

    masks = [
        candidate_mask(X, c)
        for c in ranked
    ]

    # 첫 번째 후보는 항상 Greedy
    selected_indices = [0]

    remaining_indices = list(
        range(1, len(ranked))
    )

    # Greedy 후보와의 초기 거리
    min_distances = np.asarray([
        2.0 * partition_distance(mask, masks[0])
        for mask in masks
    ])

    while (
        len(selected_indices) < k
        and remaining_indices
    ):

        scores = (
            (1 - diversity_weight)
            * normalized_gains

            + diversity_weight
            * min_distances
        )

        best_score = max(
            scores[i]
            for i in remaining_indices
        )

        tied_indices = [
            i for i in remaining_indices
            if scores[i] >= best_score - GAIN_TOL
        ]

        best_idx = min(
            tied_indices,
            key=lambda i: (
                -ranked[i].gain,
                ranked[i].feature,
                ranked[i].threshold
            )
        )

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

        # 새 후보를 추가한 후 최소 거리 갱신
        if len(selected_indices) < k:

            for i in remaining_indices:

                distance = (
                    2.0 * partition_distance(
                        masks[i],
                        masks[best_idx]
                    )
                )

                min_distances[i] = min(
                    min_distances[i],
                    distance
                )

    return [
        ranked[i]
        for i in selected_indices
    ]


def select_limited_diverse_candidates(
    X,
    ranked,
    k=3,
    diversity_weight=0.5,
    pool_factor=5
):

    if k < 1:
        raise ValueError("k must be positive")

    if pool_factor < 1:
        raise ValueError("pool_factor must be >= 1")

    if not ranked:
        return []

    if diversity_weight == 0:
        return ranked[:k]

    # 다양성 탐색 후보군 제한
    pool_size = min(
        len(ranked),
        k * pool_factor
    )

    candidate_pool = ranked[:pool_size]

    return select_diverse_candidates(
        X,
        candidate_pool,
        k=k,
        diversity_weight=diversity_weight
    )


# ---- LLDT_v2 셀 25, 26: 자식 변수 선정


def class_separation_scores(X, y):

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)

    classes = np.unique(y)

    if len(classes) < 2:
        return np.zeros(X.shape[1])

    overall_mean = X.mean(axis=0)

    total_variance = X.var(axis=0)

    between_variance = np.zeros(
        X.shape[1],
        dtype=np.float64
    )

    for cls in classes:

        mask = y == cls

        weight = mask.mean()

        class_mean = X[mask].mean(axis=0)

        between_variance += (
            weight
            * (class_mean - overall_mean) ** 2
        )

    scores = (
        between_variance
        / (total_variance + EPSILON)
    )

    return np.clip(scores, 0.0, 1.0)


def select_child_features_by_separation(
    X,
    y,
    parent_features,
    q
):

    parent_features = np.asarray(
        parent_features,
        dtype=int
    )

    if q < 1:
        return np.array([], dtype=int)

    if len(parent_features) == 0:
        return np.array([], dtype=int)

    # 부모 노드에서 유효했던 변수만 사용
    X_pool = X[:, parent_features]

    scores = class_separation_scores(
        X_pool, y
    )

    # 점수 내림차순, 변수 번호 오름차순
    order = np.lexsort((
        parent_features,
        -scores
    ))

    q = min(q, len(parent_features))

    return parent_features[order[:q]]


CHILD_METHODS = [
    "parent_gain",
    "child_separation",
    "hybrid"
]


def select_child_features_v2(
    X,
    y,
    ranked,
    q,
    method
):

    parent_features = np.array(
        [c.feature for c in ranked],
        dtype=int
    )

    q = min(q, len(parent_features))

    # 기존 LLDT 방식
    if method == "parent_gain":

        return parent_features[:q]

    # 자식 노드 클래스 분리도
    separation = class_separation_scores(
        X[:, parent_features],
        y
    )

    if method == "child_separation":

        scores = separation

    elif method == "hybrid":

        parent_gains = np.array(
            [c.gain for c in ranked],
            dtype=np.float64
        )

        normalized_gains = (
            parent_gains
            / (parent_gains.max() + EPSILON)
        )

        scores = (
            0.5 * normalized_gains
            + 0.5 * separation
        )

    else:

        raise ValueError("Invalid child method")

    order = np.lexsort((
        parent_features,
        -scores
    ))

    return parent_features[order[:q]]


def compare_child_search(X, y):

    X = np.asarray(X, dtype=np.float64)
    _, y = np.unique(y, return_inverse=True)

    evaluator = make_evaluator(y)

    records = []

    def visit(X_node, y_node, depth, node_id):

        ranked = get_ranked_candidates(
            evaluator,
            X_node,
            y_node,
            depth,
            mode="feature"
        )

        if not ranked:
            return

        greedy = ranked[0]

        eligible = (
            depth + 2 <= MAX_DEPTH
            and len(y_node) >= 3 * MIN_SAMPLES_LEAF
            and len(ranked) >= 2
        )

        if eligible:

            p = X_node.shape[1]

            q = min(
                len(ranked),
                max(3, int(np.ceil(np.sqrt(p))))
            )

            # 부모 후보는 기존 LLDT와 동일
            candidates = ranked[:3]

            node_records = []

            rng = np.random.default_rng(
                42 + node_id
            )

            for method_idx in rng.permutation(
                len(CHILD_METHODS)
            ):

                method = CHILD_METHODS[method_idx]

                before = evaluator.split_eval_count_

                start = time.perf_counter()

                scores = []

                screening_time = 0.0

                for candidate in candidates:

                    mask = candidate_mask(
                        X_node, candidate
                    )

                    score = candidate.gain

                    for child_mask in [mask, ~mask]:

                        X_child = X_node[child_mask]
                        y_child = y_node[child_mask]

                        weight = (
                            len(y_child) / len(y_node)
                        )

                        # 자식이 분할 불가능하면
                        # 변수 선별도 수행하지 않음
                        if (
                            len(y_child)
                            < max(
                                MIN_SAMPLES_SPLIT,
                                2 * MIN_SAMPLES_LEAF
                            )
                            or len(np.unique(y_child)) == 1
                        ):
                            continue

                        screen_start = time.perf_counter()

                        features = select_child_features_v2(
                            X_child,
                            y_child,
                            ranked,
                            q,
                            method
                        )

                        screening_time += (
                            time.perf_counter()
                            - screen_start
                        )

                        assert len(features) == q

                        assert len(
                            np.unique(features)
                        ) == q

                        gain = best_child_gain(
                            evaluator,
                            X_child[:, features],
                            y_child,
                            depth + 1
                        )

                        score += weight * gain

                    scores.append(float(score))

                elapsed = time.perf_counter() - start

                extra_evals = (
                    evaluator.split_eval_count_
                    - before
                )

                best_score = max(scores)

                assert best_score <= (
                    gini_impurity(y_node) + 1e-10
                )

                node_records.append({

                    "node_id": node_id,
                    "depth": depth,
                    "method": method,

                    "child_features": q,

                    "best_two_step_gain": best_score,

                    "extra_split_evals": extra_evals,

                    "screening_time": screening_time,

                    "search_time": elapsed
                })

            baseline = next(
                r for r in node_records
                if r["method"] == "parent_gain"
            )

            for record in node_records:

                delta = (
                    record["best_two_step_gain"]
                    - baseline["best_two_step_gain"]
                )

                record["gain_delta"] = delta

                record["better"] = int(
                    delta > GAIN_TOL
                )

                record["worse"] = int(
                    delta < -GAIN_TOL
                )

                records.append(record)

        # 동일한 Greedy 경로 유지
        mask = candidate_mask(
            X_node, greedy
        )

        visit(
            X_node[mask],
            y_node[mask],
            depth + 1,
            node_id * 2
        )

        visit(
            X_node[~mask],
            y_node[~mask],
            depth + 1,
            node_id * 2 + 1
        )

    visit(X, y, depth=0, node_id=1)

    return pd.DataFrame(records)


# ---- LLDT_v2 셀 27: LLDTv2


class LLDTv2(AdaptiveChildDecisionTree):

    def __init__(
        self,
        parent_k=3,
        child_feature_rule="sqrt",
        diversity_weight=0.5,
        pool_factor=5,
        child_method="hybrid"
    ):

        super().__init__(
            policy="limited",
            parent_k=parent_k,
            child_feature_rule=child_feature_rule
        )

        if child_method not in CHILD_METHODS:
            raise ValueError("Invalid child method")

        self.diversity_weight = diversity_weight
        self.pool_factor = pool_factor
        self.child_method = child_method

    # 부모 후보 선정
    def _select_parent_candidates(
        self, X, ranked
    ):

        if self.diversity_weight == 0:

            return ranked[:self.parent_k]

        if self.pool_factor == 0:

            return select_diverse_candidates(
                X,
                ranked,
                k=self.parent_k,
                diversity_weight=self.diversity_weight
            )

        return select_limited_diverse_candidates(
            X,
            ranked,
            k=self.parent_k,
            diversity_weight=self.diversity_weight,
            pool_factor=self.pool_factor
        )

    # 가상 자식 노드별 변수 선정
    def _evaluate_virtual_child(
        self,
        X,
        y,
        depth,
        ranked,
        child_features
    ):

        if (
            depth >= MAX_DEPTH
            or len(y) < MIN_SAMPLES_SPLIT
            or len(y) < 2 * MIN_SAMPLES_LEAF
            or len(np.unique(y)) == 1
        ):

            return 0.0

        q = len(child_features)

        if self.child_method == "parent_gain":

            features = child_features

        else:

            features = select_child_features_v2(
                X,
                y,
                ranked,
                q,
                self.child_method
            )

        return self._child_gain(
            X,
            y,
            depth,
            features=features
        )

# ---------------------------------------------------------------------------
# 공통 실험 환경용 래퍼 (scripts/build_lldt_v2.py 가 추가)
# 노트북 코드는 깊이·최소 잎 크기를 전역 상수로 읽으므로, 학습하는 동안만 인스턴스 값으로 바꾼다.
# 기본값(깊이 5, 최소 잎 2, 최소 분할 2)에서는 노트북 최종 모델과 같다.
# ---------------------------------------------------------------------------
import contextlib as _contextlib


@_contextlib.contextmanager
def _tree_constants(max_depth, min_samples_split, min_samples_leaf):
    g = globals()
    saved = (g["MAX_DEPTH"], g["MIN_SAMPLES_SPLIT"], g["MIN_SAMPLES_LEAF"])
    g["MAX_DEPTH"], g["MIN_SAMPLES_SPLIT"], g["MIN_SAMPLES_LEAF"] = max_depth, min_samples_split, min_samples_leaf
    try:
        yield
    finally:
        g["MAX_DEPTH"], g["MIN_SAMPLES_SPLIT"], g["MIN_SAMPLES_LEAF"] = saved


class LLDTv2Model:
    """LLDT v2 최종 모델. version="v1" 이면 같은 엔진의 LLDT v1(BaselineDecisionTree, limited)."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, version="v2",
                 parent_k=3, diversity_weight=0.5, pool_factor=5, child_method="hybrid",
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.version = version
        self.parent_k = parent_k
        self.diversity_weight = diversity_weight
        self.pool_factor = pool_factor
        self.child_method = child_method
        self.random_state = random_state   # 결정론적 모델이라 쓰지 않음 (공통 인터페이스용)

    def _ctx(self):
        return _tree_constants(self.max_depth, self.min_samples_split, self.min_samples_leaf)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        with self._ctx():
            if self.version == "v1":
                self.model_ = BaselineDecisionTree(policy="limited", parent_k=self.parent_k,
                                                   child_feature_rule="sqrt")
            else:
                self.model_ = LLDTv2(parent_k=self.parent_k, child_feature_rule="sqrt",
                                     diversity_weight=self.diversity_weight, pool_factor=self.pool_factor,
                                     child_method=self.child_method)
            self.model_.fit(X, y)
        self.classes_ = getattr(self.model_, "classes_", None)
        return self

    def predict(self, X):
        with self._ctx():
            return self.model_.predict(np.asarray(X, dtype=np.float64))

    def predict_proba(self, X):
        with self._ctx():
            return self.model_.predict_proba(np.asarray(X, dtype=np.float64))

    def node_logs(self):
        return self.model_.node_logs()

    def complexity(self):
        c = dict(self.model_.complexity())
        if "total_split_evals" in c and "split_eval_count" not in c:
            c["split_eval_count"] = c["total_split_evals"]
        return c
