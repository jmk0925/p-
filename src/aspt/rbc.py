"""
RBC-CART (팀원 Selective v2.5, research/rbc-cart 브랜치 커밋 241c940) — 자동 생성 파일, 직접 고치지 말 것.

scripts/build_rbc.py 가 노트북 셀 7·9·10의 함수·클래스 정의를 원문 그대로 조립했다. 노트북 SHA256: d3b5949c1af3293e
점수: S(s) = Gini(s) · R_γ(s) − η·B(s) − β·σ(s). 최종 RBC-CART 는 γ=5, η=1, β=0.
공통 실험 환경에서는 맨 아래 RBCCARTTunable 을 쓴다(깊이·최소 잎·γ 를 인자로 받음).
"""
import numpy as np
import pandas as pd

from aspt.spt import CART as TeamCART
from aspt.spt import gini_impurity


# ---- 노트북 셀 7: safe_split_midpoint_v25
def safe_split_midpoint_v25(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    with np.errstate(
        over="ignore",
        invalid="ignore"
    ):

        midpoint = (a + b) / 2.0

    valid = (
        np.isfinite(midpoint)
        & (midpoint > a)
        & (midpoint <= b)
    )

    return np.where(
        valid,
        midpoint,
        b
    )


# ---- 노트북 셀 7: generate_candidates_v25
def generate_candidates_v25(model, X, y):

    n_samples, n_features = X.shape

    parent_gini = gini_impurity(y)

    candidates = {}

    eye = np.eye(
        model.n_classes_,
        dtype=np.float64
    )

    for feature in range(n_features):

        order = np.argsort(
            X[:, feature]
        )

        values = X[order, feature]
        labels = y[order]

        positions = np.arange(
            1, n_samples
        )

        valid = (

            (values[:-1] < values[1:])

            & (
                positions
                >= model.min_samples_leaf
            )

            & (
                n_samples - positions
                >= model.min_samples_leaf
            )
        )

        positions = positions[valid]

        if len(positions) == 0:
            continue

        thresholds = safe_split_midpoint_v25(
            values[positions - 1],
            values[positions]
        )

        one_hot = eye[labels]

        cumulative = np.cumsum(
            one_hot,
            axis=0
        )

        left_counts = (
            cumulative[positions - 1]
        )

        right_counts = (
            cumulative[-1]
            - left_counts
        )

        n_left = positions

        n_right = (
            n_samples - positions
        )

        p_left = (
            left_counts
            / n_left[:, None]
        )

        p_right = (
            right_counts
            / n_right[:, None]
        )

        left_gini = (
            1.0
            - np.sum(
                p_left ** 2,
                axis=1
            )
        )

        right_gini = (
            1.0
            - np.sum(
                p_right ** 2,
                axis=1
            )
        )

        weighted_gini = (

            n_left * left_gini

            + n_right * right_gini

        ) / n_samples

        # Identical to the team CART arithmetic.

        gains = np.maximum(
            parent_gini - weighted_gini,
            0.0
        )

        candidates[feature] = {

            "thresholds": thresholds,

            "gains": gains,

            "n_left": n_left,

            "n_right": n_right,

            "left_counts": left_counts,

            "right_counts": right_counts
        }

        model.split_eval_count_ += len(
            gains
        )

    return candidates


# ---- 노트북 셀 7: gain_bias_v25
def gain_bias_v25(
    p_left,
    p_right,
    n_left,
    n_right
):

    n_left = np.asarray(
        n_left, dtype=float
    )

    n_right = np.asarray(
        n_right, dtype=float
    )

    if (
        np.any(n_left < 2)
        or np.any(n_right < 2)
    ):

        raise ValueError(
            "Both child nodes must have "
            "at least 2 samples."
        )

    n = n_left + n_right

    w_left = n_left / n
    w_right = n_right / n

    impurity_left = np.maximum(

        1.0
        - np.sum(
            p_left ** 2,
            axis=-1
        ),

        0.0
    )

    impurity_right = np.maximum(

        1.0
        - np.sum(
            p_right ** 2,
            axis=-1
        ),

        0.0
    )

    bias = w_left * w_right * (

        impurity_left / (n_left - 1)

        + impurity_right / (n_right - 1)

    )

    return bias


# ---- 노트북 셀 7: gain_variance_v25
def gain_variance_v25(
    p_left,
    p_right,
    n_left,
    n_right
):

    p_left = np.asarray(
        p_left, dtype=float
    )

    p_right = np.asarray(
        p_right, dtype=float
    )

    n_left = np.asarray(
        n_left, dtype=float
    )

    n_right = np.asarray(
        n_right, dtype=float
    )

    if (
        np.any(n_left < 2)
        or np.any(n_right < 2)
    ):

        raise ValueError(
            "Both child nodes must have "
            "at least 2 samples."
        )

    n = n_left + n_right

    w_left = n_left / n
    w_right = n_right / n

    d = p_left - p_right

    # d^T Sigma d
    #
    # = sum(p * d^2) - (sum(p * d))^2

    quad_left = (

        np.sum(
            p_left * d ** 2,
            axis=-1
        )

        - np.sum(
            p_left * d,
            axis=-1
        ) ** 2

    )

    quad_right = (

        np.sum(
            p_right * d ** 2,
            axis=-1
        )

        - np.sum(
            p_right * d,
            axis=-1
        ) ** 2

    )

    # tr(Sigma^2)
    #
    # = sum(p^2)
    #   - 2 * sum(p^3)
    #   + sum(p^2)^2

    sum_left_sq = np.sum(
        p_left ** 2,
        axis=-1
    )

    sum_right_sq = np.sum(
        p_right ** 2,
        axis=-1
    )

    trace_left = (

        sum_left_sq

        - 2.0 * np.sum(
            p_left ** 3,
            axis=-1
        )

        + sum_left_sq ** 2

    )

    trace_right = (

        sum_right_sq

        - 2.0 * np.sum(
            p_right ** 3,
            axis=-1
        )

        + sum_right_sq ** 2

    )

    # tr(Sigma_L Sigma_R)

    cross_product = np.sum(
        p_left * p_right,
        axis=-1
    )

    trace_cross = (

        cross_product

        - np.sum(
            p_left * p_right ** 2,
            axis=-1
        )

        - np.sum(
            p_right * p_left ** 2,
            axis=-1
        )

        + cross_product ** 2

    )

    variance = (

        (w_left * w_right) ** 2

        * (

            4.0 * quad_left / n_left

            + 4.0 * quad_right / n_right

            + 2.0 * trace_left
            / (
                n_left * (n_left - 1)
            )

            + 2.0 * trace_right
            / (
                n_right * (n_right - 1)
            )

            + 4.0 * trace_cross
            / (n_left * n_right)

        )

    )

    return np.maximum(
        variance,
        0.0
    )


# ---- 노트북 셀 7: SafeTeamCART
class SafeTeamCART(TeamCART):

    def _get_candidates(self, X, y):

        return generate_candidates_v25(
            self,
            X,
            y
        )


# ---- 노트북 셀 7: UncertaintyCART
class UncertaintyCART(SafeTeamCART):

    def __init__(
        self,

        max_depth=5,

        min_samples_leaf=2,

        min_samples_split=2,

        eta=1.0,

        beta=1.0,

        kappa=0.0,

        smooth_a=8.0,

        random_state=None
    ):

        super().__init__(

            max_depth=max_depth,

            min_samples_leaf=min_samples_leaf,

            min_samples_split=min_samples_split,

            random_state=random_state
        )

        if min_samples_leaf < 2:
            raise ValueError(
                "min_samples_leaf must be >= 2"
            )

        for name, value in {

            "eta": eta,

            "beta": beta,

            "kappa": kappa,

            "smooth_a": smooth_a

        }.items():

            if (
                not np.isfinite(value)
                or value < 0
            ):

                raise ValueError(
                    f"{name} must be finite "
                    "and nonnegative"
                )

        if eta > 1:
            raise ValueError(
                "eta must be <= 1"
            )

        self.eta = float(eta)
        self.beta = float(beta)
        self.kappa = float(kappa)
        self.smooth_a = float(smooth_a)


    # --------------------------------------------------------
    # 6-1. Fit and initialization
    # --------------------------------------------------------

    def fit(self, X, y):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        y = np.asarray(y)

        if X.ndim != 2 or y.ndim != 1:

            raise ValueError(
                "Invalid X or y dimensions"
            )

        if (
            len(X) != len(y)
            or len(y) == 0
            or X.shape[1] == 0
        ):

            raise ValueError(
                "Invalid training data size"
            )

        if not np.isfinite(X).all():

            raise ValueError(
                "X must be preprocessed "
                "and finite"
            )

        if not np.issubdtype(
            y.dtype,
            np.integer
        ):

            raise ValueError(
                "y must contain integer "
                "class labels"
            )

        unique = np.unique(y)

        if not np.array_equal(

            unique,

            np.arange(len(unique))

        ):

            raise ValueError(
                "Encode classes as "
                "0, 1, ..., K-1 before fit"
            )

        self.bias_eval_count_ = 0

        self.uncertainty_eval_count_ = 0

        self.negative_score_nodes_ = 0

        self.changed_split_count_ = 0

        self.validation_eval_count_ = 0

        self.regularization_eval_count_ = 0

        self.effective_random_split_count_ = 0

        return super().fit(X, y)


    # --------------------------------------------------------
    # 6-2. Node-specific beta
    # --------------------------------------------------------

    def _node_beta(self, y):

        if self.beta == 0:
            return 0.0

        if self.kappa == 0:
            return self.beta

        k = self.n_classes_

        if k <= 1:
            return 0.0

        p_parent = (

            np.bincount(
                y,
                minlength=k
            )

            / len(y)

        )

        parent_gini = (

            1.0
            - np.sum(p_parent ** 2)

        )

        n_eff = (

            len(y)

            * k / (k - 1)

            * parent_gini

        )

        n_eff = np.clip(
            n_eff,
            0.0,
            len(y)
        )

        return float(

            self.beta

            * n_eff

            / (n_eff + self.kappa)

        )


    # --------------------------------------------------------
    # 6-3. Score candidates
    # --------------------------------------------------------

    def _score_uncertainty_candidates(
        self,
        y,
        candidates
    ):

        beta_node = self._node_beta(y)

        p_parent = (

            np.bincount(
                y,
                minlength=self.n_classes_
            )

            / len(y)

        )

        scored = {}

        for feature, candidate in (
            candidates.items()
        ):

            raw = candidate["gains"]

            n_left = candidate["n_left"]

            n_right = candidate["n_right"]

            left_counts = (
                candidate["left_counts"]
            )

            right_counts = (
                candidate["right_counts"]
            )

            p_left = (

                left_counts

                / n_left[:, None]

            )

            p_right = (

                right_counts

                / n_right[:, None]

            )

            # Preserve exact original scores
            # when eta = beta = 0.

            if self.eta > 0:

                bias = gain_bias_v25(

                    p_left,
                    p_right,
                    n_left,
                    n_right
                )

                self.bias_eval_count_ += len(
                    raw
                )

            else:

                bias = np.zeros_like(raw)

            # Smoothed probabilities are used
            # for uncertainty estimation only.

            if beta_node > 0:

                a = self.smooth_a

                smooth_left = (

                    left_counts

                    + a * p_parent

                ) / (
                    n_left[:, None] + a
                )

                smooth_right = (

                    right_counts

                    + a * p_parent

                ) / (
                    n_right[:, None] + a
                )

                variance = gain_variance_v25(

                    smooth_left,

                    smooth_right,

                    n_left,

                    n_right
                )

                std = np.sqrt(variance)

                self.uncertainty_eval_count_ += (
                    len(raw)
                )

            else:

                std = np.zeros_like(raw)

            score = (

                raw

                - self.eta * bias

                - beta_node * std

            )

            assert np.isfinite(score).all()

            scored[feature] = {

                **candidate,

                "bias": bias,

                "std": std,

                "scores": score
            }

        return scored, beta_node


    # --------------------------------------------------------
    # 6-4. Recursive tree growth
    # --------------------------------------------------------

    def _grow_tree(self, X, y, depth):

        node_id = self.n_nodes_

        self.n_nodes_ += 1

        self.depth_ = max(
            self.depth_,
            depth
        )

        # Original CART stopping rules.

        if (

            depth >= self.max_depth

            or len(y) < self.min_samples_split

            or len(y) < (
                2 * self.min_samples_leaf
            )

            or len(np.unique(y)) == 1

        ):

            return self._make_leaf(y)

        count_before = (
            self.split_eval_count_
        )

        bias_before = (
            self.bias_eval_count_
        )

        uncertainty_before = (
            self.uncertainty_eval_count_
        )

        candidates = self._get_candidates(
            X, y
        )

        if not candidates:

            return self._make_leaf(y)

        scored, beta_node = (
            self._score_uncertainty_candidates(
                y,
                candidates
            )
        )

        # Global deterministic argmax.
        #
        # Tie-breaking:
        # 1. smaller feature index
        # 2. first valid threshold

        raw_best = []

        new_best = []

        for feature, candidate in (
            scored.items()
        ):

            idx_raw = int(

                np.argmax(
                    candidate["gains"]
                )

            )

            idx_score = int(

                np.argmax(
                    candidate["scores"]
                )

            )

            raw_best.append((

                float(
                    candidate["gains"][idx_raw]
                ),

                int(feature),

                idx_raw
            ))

            new_best.append((

                float(
                    candidate["scores"][idx_score]
                ),

                int(feature),

                idx_score
            ))

        raw_best.sort(
            key=lambda x: (-x[0], x[1], x[2])
        )

        new_best.sort(
            key=lambda x: (-x[0], x[1], x[2])
        )

        raw_best_gain, raw_feature, raw_idx = (
            raw_best[0]
        )

        best_score, feature, idx = (
            new_best[0]
        )

        selected = scored[feature]

        threshold = float(

            selected["thresholds"][idx]

        )

        selected_gain = float(

            selected["gains"][idx]

        )

        selected_bias = float(

            selected["bias"][idx]

        )

        selected_std = float(

            selected["std"][idx]

        )

        changed = (

            feature != raw_feature

            or idx != raw_idx

        )

        self.changed_split_count_ += int(
            changed
        )

        # Negative scores do NOT cause
        # additional early stopping.

        self.negative_score_nodes_ += int(
            best_score < 0
        )

        left = (
            X[:, feature] < threshold
        )

        right = ~left

        # Verify actual child sizes against
        # the cumulative candidate counts.

        assert left.sum() == (
            selected["n_left"][idx]
        )

        assert right.sum() == (
            selected["n_right"][idx]
        )

        assert left.sum() >= (
            self.min_samples_leaf
        )

        assert right.sum() >= (
            self.min_samples_leaf
        )

        # Node diagnostics

        counts = np.bincount(

            y,

            minlength=self.n_classes_

        )

        probs = counts / len(y)

        nonzero = probs[probs > 0]

        entropy = -np.sum(

            nonzero * np.log2(nonzero)

        )

        second_gain = (

            raw_best[1][0]

            if len(raw_best) >= 2

            else None
        )

        relative_gap = (

            float(np.clip(

                (
                    raw_best_gain
                    - second_gain
                )

                / (
                    raw_best_gain + self.epsilon
                ),

                0.0,

                1.0
            ))

            if second_gain is not None

            else 1.0
        )

        self._node_logs.append({

            "node_id": node_id,

            "depth": depth,

            "n_samples": len(y),

            "entropy": float(entropy),

            "gini": float(
                gini_impurity(y)
            ),

            "best_gain": raw_best_gain,

            "second_gain": second_gain,

            "relative_gap": relative_gap,

            "best_score": best_score,

            "p_node": 0.0,

            "split_type": "greedy",

            "selected_feature": feature,

            "selected_threshold": threshold,

            "selected_gain": selected_gain,

            "selected_bias": selected_bias,

            "selected_std": selected_std,

            "selected_score": best_score,

            "bias_penalty":
                self.eta * selected_bias,

            "uncertainty_penalty":
                beta_node * selected_std,

            "eta": self.eta,

            "beta_node": beta_node,

            "kappa": self.kappa,

            "smooth_a": self.smooth_a,

            "n_left": int(left.sum()),

            "n_right": int(right.sum()),

            "split_changed_from_gini": changed,

            "negative_best_score":
                best_score < 0,

            "lookahead_improvement": None,

            "split_eval_count": (

                self.split_eval_count_
                - count_before
            ),

            "bias_eval_count": (

                self.bias_eval_count_
                - bias_before
            ),

            "uncertainty_eval_count": (

                self.uncertainty_eval_count_
                - uncertainty_before
            )
        })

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


    # --------------------------------------------------------
    # 6-5. Complexity
    # --------------------------------------------------------

    def complexity(self):

        result = super().complexity()

        result.update({

            "bias_eval_count":
                self.bias_eval_count_,

            "uncertainty_eval_count":
                self.uncertainty_eval_count_,

            "validation_eval_count": 0,

            "regularization_eval_count": 0,

            "effective_random_split_count": 0,

            "total_split_eval_count":
                self.split_eval_count_,

            "negative_score_nodes":
                self.negative_score_nodes_,

            "changed_split_count":
                self.changed_split_count_

        })

        return result


# ---- 노트북 셀 7: tree_signature
def tree_signature(node):

    if node["is_leaf"]:

        return (

            "leaf",

            tuple(
                node["probabilities"]
            )
        )

    return (

        int(node["feature"]),

        float(node["threshold"]),

        tree_signature(node["left"]),

        tree_signature(node["right"])
    )


# ---- 노트북 셀 9: HybridUncertaintyCART
class HybridUncertaintyCART(UncertaintyCART):

    def __init__(
        self,
        gamma=5.0,
        **kwargs
    ):
        super().__init__(**kwargs)

        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError(
                "gamma must be finite and nonnegative"
            )

        self.gamma = float(gamma)

    def fit(self, X, y):

        self.hybrid_reg_evals_ = 0

        return super().fit(X, y)

    def _score_uncertainty_candidates(
        self, y, candidates
    ):

        scored, beta_node = (
            super()._score_uncertainty_candidates(
                y, candidates
            )
        )

        if self.gamma == 0:
            return scored, beta_node

        for feature, candidate in scored.items():

            n_l = candidate["n_left"].astype(float)
            n_r = candidate["n_right"].astype(float)

            n = n_l + n_r

            w_l = n_l / n
            w_r = n_r / n

            retention = (
                w_r * n_l / (n_l + self.gamma)
                + w_l * n_r / (n_r + self.gamma)
            )

            raw = candidate["gains"]

            reg_gain = raw * retention

            score = (
                reg_gain
                - self.eta * candidate["bias"]
                - beta_node * candidate["std"]
            )

            candidate["scores"] = score
            candidate["retention"] = retention
            candidate["regularized_gain"] = reg_gain

            self.hybrid_reg_evals_ += len(score)

            assert np.isfinite(score).all()

        return scored, beta_node

    def _grow_tree(self, X, y, depth):

        # Retain inherited tree growth and stopping rules.
        # The hybrid score is supplied through the overridden
        # candidate scoring function.

        return super()._grow_tree(X, y, depth)

    def complexity(self):

        result = super().complexity()

        result["regularization_eval_count"] = (
            self.hybrid_reg_evals_
        )

        return result


# ---- 노트북 셀 10: RBCCART
class RBCCART(HybridUncertaintyCART):

    def __init__(
        self,
        random_state=None
    ):

        super().__init__(

            max_depth=5,

            min_samples_leaf=2,

            min_samples_split=2,

            gamma=5.0,

            eta=1.0,

            beta=0.0,

            kappa=0.0,

            smooth_a=8.0,

            random_state=random_state
        )

# ---------------------------------------------------------------------------
# 공통 실험 환경용 래퍼 (scripts/build_rbc.py 가 추가). RBCCART 는 깊이 5·최소 잎 2가 고정이라,
# 같은 알고리즘(HybridUncertaintyCART)을 깊이·최소 잎·γ·η·β 를 인자로 받아 만든다(κ=0, smooth_a=8 은 팀원 값).
# 기본값(깊이 5, 최소 잎 2, γ 5)에서는 RBCCART 와 같다.
# ---------------------------------------------------------------------------
class RBCCARTTunable(HybridUncertaintyCART):

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, gamma=5.0, eta=1.0, beta=0.0,
                 random_state=None):
        super().__init__(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         min_samples_split=min_samples_split, gamma=gamma, eta=eta, beta=beta, kappa=0.0,
                         smooth_a=8.0, random_state=random_state)
