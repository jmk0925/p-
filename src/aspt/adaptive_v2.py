"""Adaptive SPT v2 decision signals.

The original AdaptiveSPT implementation is preserved.
Only the node-level exploration signal is extended.
"""

import numpy as np
import pandas as pd

from .spt import (
    AdaptiveSPT,
    gini_impurity,
    calculate_relative_gap,
    calculate_adaptive_probability
)


SIGNAL_METHODS = ['original', 'distinct', 'cv_clip', 'cv_scale', 'gain_ratio', 'split_point', 'gain_strength', 'correlation_skip']


def partition_distance(mask_a, mask_b):

    disagreement = np.mean(mask_a != mask_b)

    # 좌우 방향이 반대인 동일 분할도 고려
    return float(min(disagreement, 1 - disagreement))


def calculate_distinct_gap(
    X,
    feature_results,
    delta=0.10,
    epsilon=1e-6
):

    results = feature_results.sort_values(
        ["gini_gain", "feature"],
        ascending=[False, True]
    ).reset_index(drop=True)

    if len(results) == 0:
        return 0.0, {"reason": "no_candidate"}

    if len(results) == 1:
        return 1.0, {"reason": "single_feature"}

    best = results.iloc[0]

    best_feature = int(best["feature"])
    best_threshold = float(best["threshold"])
    best_gain = float(best["gini_gain"])

    if best_gain <= 0:
        return 0.0, {"reason": "zero_gain"}

    best_mask = X[:, best_feature] < best_threshold

    skipped = 0

    for rank in range(1, len(results)):

        row = results.iloc[rank]

        feature = int(row["feature"])
        threshold = float(row["threshold"])
        gain = float(row["gini_gain"])

        mask = X[:, feature] < threshold

        distance = partition_distance(
            best_mask,
            mask
        )

        if distance < delta:
            skipped += 1
            continue

        m = (best_gain - gain) / (
            best_gain + epsilon
        )

        return float(np.clip(m, 0, 1)), {
            "best_feature": best_feature,
            "distinct_feature": feature,
            "distinct_rank": rank + 1,
            "best_gain": best_gain,
            "distinct_gain": gain,
            "partition_distance": distance,
            "skipped": skipped,
            "reason": "distinct_found"
        }

    return 0.0, {
        "best_feature": best_feature,
        "distinct_feature": None,
        "skipped": skipped,
        "reason": "no_distinct_feature"
    }


def calculate_cv_gap(
    feature_results,
    top_ratio=0.30,
    epsilon=1e-6,
    mode="clip"
):

    gains = np.sort(
        feature_results["gini_gain"].to_numpy(dtype=float)
    )[::-1]

    d = len(gains)

    if d == 0:
        return 0.0, {"reason": "no_candidate"}

    if d == 1:
        return 1.0, {"reason": "single_feature"}

    if gains[0] <= 0:
        return 0.0, {"reason": "zero_gain"}

    # 최소 2개 변수 사용
    k = min(
        d,
        max(2, int(np.ceil(d * top_ratio)))
    )

    top_gains = gains[:k]

    mean_gain = float(np.mean(top_gains))
    std_gain = float(np.std(top_gains, ddof=0))

    cv = std_gain / (mean_gain + epsilon)

    if mode == "clip":
        m = np.clip(cv, 0, 1)

    elif mode == "scale":
        m = cv / (1 + cv)

    else:
        raise ValueError("Unknown mode")

    return float(m), {
        "n_features": d,
        "k": k,
        "mean_gain": mean_gain,
        "std_gain": std_gain,
        "raw_cv": cv,
        "reason": "normal"
    }


def sort_feature_results(feature_results):

    return feature_results.sort_values(
        ["gini_gain", "feature"],
        ascending=[False, True]
    ).reset_index(drop=True)


def signal_edge_case(results):

    # 기존 Adaptive의 예외 처리와 일치
    if len(results) < 2:
        return 1.0, {"reason": "insufficient_features"}

    if float(results.iloc[0]["gini_gain"]) <= 0:
        return 0.0, {"reason": "zero_gain"}

    return None


def calculate_gain_ratio(
    feature_results,
    alpha=0.8
):

    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")

    results = sort_feature_results(feature_results)

    edge = signal_edge_case(results)

    if edge is not None:
        return edge

    gains = results["gini_gain"].to_numpy(dtype=float)

    best_gain = gains[0]

    eligible = gains >= alpha * best_gain

    n_eligible = int(np.sum(eligible))
    d = len(gains)

    # 유일한 우수 변수: m = 1
    # 모든 변수가 우수: m = 0
    m = (d - n_eligible) / (d - 1)

    return float(np.clip(m, 0, 1)), {
        "n_features": d,
        "n_eligible": n_eligible,
        "eligible_ratio": n_eligible / d,
        "alpha": alpha,
        "reason": "normal"
    }


def calculate_split_point_signal(
    feature_results,
    candidates,
    alpha=0.9
):

    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")

    results = sort_feature_results(feature_results)

    edge = signal_edge_case(results)

    if edge is not None:
        return edge

    best = results.iloc[0]

    feature = int(best["feature"])
    best_gain = float(best["gini_gain"])

    gains = np.asarray(
        candidates[feature]["gains"],
        dtype=float
    )

    if len(gains) == 0:
        raise ValueError("No valid split points")

    n_high = int(
        np.sum(gains >= alpha * best_gain)
    )

    high_ratio = n_high / len(gains)

    # 가설:
    # 높은 Gain을 유지하는 분할점이 많으면
    # 현재 Greedy 변수의 분할 구조를 더 신뢰
    m = high_ratio

    return float(np.clip(m, 0, 1)), {
        "best_feature": feature,
        "n_split_points": len(gains),
        "n_high_gain_points": n_high,
        "high_gain_ratio": high_ratio,
        "alpha": alpha,
        "reason": "normal"
    }


def calculate_gain_strength(
    feature_results,
    parent_gini,
    epsilon=1e-6
):

    results = sort_feature_results(feature_results)

    edge = signal_edge_case(results)

    if edge is not None:
        return edge

    best_gain = float(
        results.iloc[0]["gini_gain"]
    )

    if parent_gini <= 0:
        return 1.0, {
            "reason": "pure_node"
        }

    m = best_gain / (
        parent_gini + epsilon
    )

    return float(np.clip(m, 0, 1)), {
        "best_gain": best_gain,
        "parent_gini": parent_gini,
        "reason": "normal"
    }


def calculate_correlation_skip(
    X,
    feature_results,
    rho=0.9,
    epsilon=1e-6
):

    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1]")

    results = sort_feature_results(feature_results)

    edge = signal_edge_case(results)

    if edge is not None:
        return edge

    X = np.asarray(X, dtype=float)

    best = results.iloc[0]

    best_feature = int(best["feature"])
    best_gain = float(best["gini_gain"])

    a = X[:, best_feature]

    a_centered = a - np.mean(a)
    a_norm = np.linalg.norm(a_centered)

    if a_norm == 0:
        raise ValueError("Constant best feature")

    skipped = 0
    undefined = 0

    for rank in range(1, len(results)):

        row = results.iloc[rank]

        feature = int(row["feature"])
        gain = float(row["gini_gain"])

        b = X[:, feature]

        b_centered = b - np.mean(b)
        b_norm = np.linalg.norm(b_centered)

        if b_norm == 0:

            undefined += 1
            continue

        corr = float(
            np.dot(a_centered, b_centered)
            / (a_norm * b_norm)
        )

        abs_corr = float(
            np.clip(abs(corr), 0, 1)
        )

        if abs_corr >= rho:

            skipped += 1
            continue

        m = (best_gain - gain) / (
            best_gain + epsilon
        )

        return float(np.clip(m, 0, 1)), {
            "best_feature": best_feature,
            "distinct_feature": feature,
            "distinct_rank": rank + 1,
            "abs_correlation": abs_corr,
            "skipped": skipped,
            "undefined": undefined,
            "rho": rho,
            "reason": "distinct_found"
        }

    # M1과 동일한 임시 예외 처리
    return 0.0, {
        "best_feature": best_feature,
        "distinct_feature": None,
        "skipped": skipped,
        "undefined": undefined,
        "reason": "no_distinct_feature"
    }


def calculate_v2_signal(
    method,
    X,
    y,
    feature_results,
    candidates,
    epsilon=1e-6,
    delta=0.10,
    top_ratio=0.30,
    gain_alpha=0.8,
    split_alpha=0.9,
    rho=0.9,
    fallback="original"
):

    if method not in SIGNAL_METHODS:
        raise ValueError(f"Unknown method: {method}")

    if fallback not in ["original", "zero", "one"]:
        raise ValueError("Unknown fallback policy")

    fr = sort_feature_results(feature_results)

    # 기존 Adaptive 예외 처리 유지
    if len(fr) < 2:
        return 1.0, {
            "reason": "insufficient_features"
        }

    # 모든 Gain이 0인 경우
    if float(fr.iloc[0]["gini_gain"]) <= 0:
        return 0.0, {
            "reason": "zero_gain"
        }

    # M0
    if method == "original":

        m = calculate_relative_gap(
            fr,
            epsilon=epsilon
        )

        info = {"reason": "original"}

    # M1
    elif method == "distinct":

        m, info = calculate_distinct_gap(
            X,
            fr,
            delta=delta,
            epsilon=epsilon
        )

    # M2-A / M2-B
    elif method in ["cv_clip", "cv_scale"]:

        mode = (
            "clip"
            if method == "cv_clip"
            else "scale"
        )

        m, info = calculate_cv_gap(
            fr,
            top_ratio=top_ratio,
            epsilon=epsilon,
            mode=mode
        )

    # M3
    elif method == "gain_ratio":

        m, info = calculate_gain_ratio(
            fr,
            alpha=gain_alpha
        )

    # M4
    elif method == "split_point":

        m, info = calculate_split_point_signal(
            fr,
            candidates,
            alpha=split_alpha
        )

    # M5
    elif method == "gain_strength":

        m, info = calculate_gain_strength(
            fr,
            parent_gini=gini_impurity(y),
            epsilon=epsilon
        )

    # M6
    elif method == "correlation_skip":

        m, info = calculate_correlation_skip(
            X,
            fr,
            rho=rho,
            epsilon=epsilon
        )

    # 비교 가능한 변수가 없는 경우
    if info.get("reason") == "no_distinct_feature":

        if fallback == "original":

            m = calculate_relative_gap(
                fr,
                epsilon=epsilon
            )

        elif fallback == "zero":
            m = 0.0

        elif fallback == "one":
            m = 1.0

        info["fallback"] = fallback

    if not np.isfinite(m):
        raise ValueError(
            f"Non-finite m detected: {method}"
        )

    m = float(np.clip(m, 0.0, 1.0))

    return m, info


def calculate_v2_probability(m, p_max=0.3):

    if not np.isfinite(m):
        raise ValueError("m must be finite")

    if not 0 <= p_max <= 1:
        raise ValueError("Invalid p_max")

    m = float(np.clip(m, 0.0, 1.0))

    return float(
        np.clip(
            p_max * (1 - m),
            0.0,
            p_max
        )
    )


class AdaptiveSPTv2(AdaptiveSPT):

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p_max=0.3,
        epsilon=1e-6,
        random_state=None,
        method="original",
        delta=0.10,
        top_ratio=0.30,
        gain_alpha=0.8,
        split_alpha=0.9,
        rho=0.9,
        fallback="original"
    ):

        super().__init__(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            p_max=p_max,
            epsilon=epsilon,
            random_state=random_state
        )

        if method not in SIGNAL_METHODS:
            raise ValueError(
                f"Unknown method: {method}"
            )

        self.method = method
        self.delta = delta
        self.top_ratio = top_ratio
        self.gain_alpha = gain_alpha
        self.split_alpha = split_alpha
        self.rho = rho
        self.fallback = fallback

        self._validate_signal_params()


    # ==========================================
    # 1. 신규 파라미터 검증
    # ==========================================

    def _validate_signal_params(self):

        if not 0 <= self.p_max <= 1:
            raise ValueError("Invalid p_max")

        if self.epsilon <= 0:
            raise ValueError("Invalid epsilon")

        if not 0 < self.delta <= 0.5:
            raise ValueError("Invalid delta")

        if not 0 < self.top_ratio <= 1:
            raise ValueError("Invalid top_ratio")

        if not 0 < self.gain_alpha <= 1:
            raise ValueError("Invalid gain_alpha")

        if not 0 < self.split_alpha <= 1:
            raise ValueError("Invalid split_alpha")

        if not 0 < self.rho <= 1:
            raise ValueError("Invalid rho")

        if self.fallback not in [
            "original", "zero", "one"
        ]:
            raise ValueError("Invalid fallback")


    # ==========================================
    # 2. 기존 학습 방식 재사용
    # ==========================================

    def fit(self, X, y):

        self._signal_logs = []

        return super().fit(X, y)


    # ==========================================
    # 3. 기존 후보 계산 + 현재 노드 정보 확보
    # ==========================================

    def _get_candidates(self, X, y):

        candidates = super()._get_candidates(X, y)

        self._current_X = X
        self._current_y = y
        self._current_candidates = candidates

        return candidates


    # ==========================================
    # 4. 신규 탐색 확률 결정
    # ==========================================

    def _get_split_probability(
        self,
        feature_results
    ):

        m, info = calculate_v2_signal(
            method=self.method,
            X=self._current_X,
            y=self._current_y,
            feature_results=feature_results,
            candidates=self._current_candidates,
            epsilon=self.epsilon,
            delta=self.delta,
            top_ratio=self.top_ratio,
            gain_alpha=self.gain_alpha,
            split_alpha=self.split_alpha,
            rho=self.rho,
            fallback=self.fallback
        )

        # 기존 선형 확률식 유지
        p_node = calculate_v2_probability(
            m,
            p_max=self.p_max
        )

        # 신규 판단 신호 기록
        self._signal_logs.append({
            "node_id": self.n_nodes_ - 1,
            "signal_method": self.method,
            "m_v2": float(m),
            "p_node_v2": float(p_node),
            "signal_info": info
        })

        return p_node


    # ==========================================
    # 5. 학습 종료 후 임시 데이터 정리
    # ==========================================

    def _clear_node_context(self):

        for name in [
            "_current_X",
            "_current_y",
            "_current_candidates"
        ]:

            if hasattr(self, name):
                delattr(self, name)


    # ==========================================
    # 6. 기존 노드 로그 + 신규 로그
    # ==========================================

    def node_logs(self):

        logs = super().node_logs()

        signal_map = {
            log["node_id"]: log
            for log in self._signal_logs
        }

        merged = []

        for log in logs:

            row = dict(log)

            signal = signal_map.get(
                log["node_id"], {}
            )

            row.update(signal)

            merged.append(row)

        return merged


    # ==========================================
    # 7. 신규 신호 로그 반환
    # ==========================================

    def signal_logs(self):

        return self._signal_logs


def _adaptive_v2_fit(self, X, y):

    self._signal_logs = []

    try:

        return AdaptiveSPT.fit(
            self, X, y
        )

    finally:

        self._clear_node_context()


AdaptiveSPTv2.fit = _adaptive_v2_fit
