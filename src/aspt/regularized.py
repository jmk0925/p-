"""정규화 분할 점수 (XGBoost / LightGBM 방식)를 기존 모델에 붙인다.

클래스 k마다 루트의 클래스 비율 b_k로 예측했을 때의 잔차 합을 기울기로 쓴다(헤시안 = 1).
    G_{L,k} = n_{L,k} - n_L b_k,   H_L = n_L
    score   = sum_k [ T(G_{L,k})^2/(n_L+λ) + T(G_{R,k})^2/(n_R+λ) - T(G_k)^2/(n+λ) ] - γ
    gain    = score / n
    T(x)    = sign(x) * max(|x| - α, 0)          (L1, XGBoost alpha / LightGBM lambda_l1)
λ: L2 (XGBoost lambda / LightGBM lambda_l2), γ: 최소 분할 이득 (XGBoost gamma / LightGBM min_gain_to_split).

λ = α = γ = 0 이면 gain 은 지니 이득과 수학적으로 같다. 부동소수점 동점 처리까지 같게 하려고
이때는 기존 계산(_get_candidates)을 그대로 쓴다 → 기존 모델과 결과가 완전히 같다.
γ > 0 이면 gain ≤ 0 인 후보는 분할 후보에서 뺀다. 후보가 없으면 잎이 된다(사전 가지치기).
잎 예측값은 기존과 같이 클래스 비율이다(정규화는 분할 점수에만 적용).
"""
import numpy as np

from .spt import CART, SPT, SelectiveSPT
from .adaptive_v2 import AdaptiveSPTv2
from .adaptive_v3 import QualityAdaptiveSPT


class RegularizedGainMixin:

    def _set_reg(self, reg_lambda, reg_alpha, reg_gamma):
        for name, v in (("reg_lambda", reg_lambda), ("reg_alpha", reg_alpha), ("reg_gamma", reg_gamma)):
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.reg_gamma = float(reg_gamma)

    def _reg_off(self):
        return self.reg_lambda == 0 and self.reg_alpha == 0 and self.reg_gamma == 0

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=np.int64)
        counts = np.bincount(y_arr, minlength=int(y_arr.max()) + 1)
        self.base_rate_ = counts / counts.sum()
        self.reg_pruned_nodes_ = 0
        return super().fit(X, y)

    def _soft(self, g):
        if self.reg_alpha == 0:
            return g
        return np.sign(g) * np.maximum(np.abs(g) - self.reg_alpha, 0.0)

    def _get_candidates(self, X, y):
        if self._reg_off():
            return super()._get_candidates(X, y)
        candidates = self._reg_candidates(X, y)
        if isinstance(self, AdaptiveSPTv2):
            # v2 신호 계산이 쓰는 노드 데이터 (AdaptiveSPTv2._get_candidates 와 같은 역할)
            self._current_X, self._current_y, self._current_candidates = X, y, candidates
        return candidates

    def _reg_candidates(self, X, y):
        n_samples, n_features = X.shape
        lam, gam = self.reg_lambda, self.reg_gamma
        b = self.base_rate_
        total = np.bincount(y, minlength=self.n_classes_)
        G_parent = self._soft(total - n_samples * b)
        parent_term = np.sum(G_parent ** 2) / (n_samples + lam)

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
            thresholds = (values[positions - 1] + values[positions]) / 2
            thresholds = np.where(thresholds <= values[positions - 1], values[positions], thresholds)  # spt.py 와 같은 수정

            one_hot = np.eye(self.n_classes_)[labels]
            cumulative = np.cumsum(one_hot, axis=0)
            left_counts = cumulative[positions - 1]
            right_counts = cumulative[-1] - left_counts
            n_left = positions.astype(float)
            n_right = n_samples - n_left

            G_L = self._soft(left_counts - n_left[:, None] * b)
            G_R = self._soft(right_counts - n_right[:, None] * b)
            score = (
                np.sum(G_L ** 2, axis=1) / (n_left + lam)
                + np.sum(G_R ** 2, axis=1) / (n_right + lam)
                - parent_term
                - gam
            )
            gains = score / n_samples
            self.split_eval_count_ += len(gains)

            if gam > 0:
                keep = gains > 0
                if not keep.any():
                    continue
                thresholds, gains = thresholds[keep], gains[keep]
            else:
                gains = np.maximum(gains, 0.0)

            candidates[feature] = {"thresholds": thresholds, "gains": gains}

        if gam > 0 and not candidates:
            self.reg_pruned_nodes_ += 1
        return candidates

    def complexity(self):
        c = dict(super().complexity())
        c["reg_pruned_nodes"] = getattr(self, "reg_pruned_nodes_", 0)
        return c


class RegularizedCART(RegularizedGainMixin, CART):

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2,
                 reg_lambda=0.0, reg_alpha=0.0, reg_gamma=0.0, random_state=None):
        super().__init__(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         min_samples_split=min_samples_split, random_state=random_state)
        self._set_reg(reg_lambda, reg_alpha, reg_gamma)


class RegularizedSPT(RegularizedGainMixin, SPT):

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, p=0.2,
                 reg_lambda=0.0, reg_alpha=0.0, reg_gamma=0.0, random_state=None):
        super().__init__(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         min_samples_split=min_samples_split, p=p, random_state=random_state)
        self._set_reg(reg_lambda, reg_alpha, reg_gamma)


class RegularizedASPTv2(RegularizedGainMixin, QualityAdaptiveSPT):
    """ASPT v2 (CV-Clip + 품질 제한)에 정규화 점수를 붙인다. m 신호와 α 컷오프도 정규화된 이득으로 계산된다."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, p_max=0.3,
                 epsilon=1e-6, top_ratio=0.3, quality_mode="threshold", quality_alpha=0.7,
                 reg_lambda=0.0, reg_alpha=0.0, reg_gamma=0.0, random_state=None):
        super().__init__(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         min_samples_split=min_samples_split, p_max=p_max, epsilon=epsilon,
                         random_state=random_state, top_ratio=top_ratio,
                         quality_mode=quality_mode, quality_alpha=quality_alpha)
        self._set_reg(reg_lambda, reg_alpha, reg_gamma)


# ---------------------------------------------------------------------------
# 팀원 Selective v2 B 의 정규화 이득 (Selective_v2_Research.ipynb, 보고서 식 그대로)
#   G_B = G_gini × R,  R = (n_R/n)·n_L/(n_L+γ) + (n_L/n)·n_R/(n_R+γ)
# γ = 0 이면 R = 1 이므로 기존 지니 이득과 같다. 자식 노드가 작을수록 이득이 줄어든다.
# ---------------------------------------------------------------------------
class ShrinkGainMixin:

    def _set_shrink(self, shrink_gamma):
        if not np.isfinite(shrink_gamma) or shrink_gamma < 0:
            raise ValueError("shrink_gamma must be a finite non-negative number")
        self.shrink_gamma = float(shrink_gamma)

    def _get_candidates(self, X, y):
        candidates = super()._get_candidates(X, y)
        g = self.shrink_gamma
        if g == 0:
            return candidates
        n = len(y)
        for feature, c in candidates.items():
            values = np.sort(X[:, feature])
            n_left = np.searchsorted(values, c["thresholds"], side="left").astype(float)
            n_right = n - n_left
            R = (n_right / n) * n_left / (n_left + g) + (n_left / n) * n_right / (n_right + g)
            c["gains"] = c["gains"] * R
        return candidates


class ShrinkCART(ShrinkGainMixin, CART):

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2,
                 shrink_gamma=0.0, random_state=None):
        super().__init__(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         min_samples_split=min_samples_split, random_state=random_state)
        self._set_shrink(shrink_gamma)


class ShrinkSelectiveSPT(ShrinkGainMixin, SelectiveSPT):
    """팀원 Selective v2 B: 축소 이득 + Selective 후보 제한(α)."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, p=0.2, alpha=0.8,
                 shrink_gamma=0.0, random_state=None):
        super().__init__(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         min_samples_split=min_samples_split, p=p, alpha=alpha,
                         random_state=random_state)
        self._set_shrink(shrink_gamma)
