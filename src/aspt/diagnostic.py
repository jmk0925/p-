"""
τ 진단 실험용 모델 (2026-12-08). 새 제안 모델이 아니라, Adaptive 확률식의 한계를 확인하는 진단용이다.

실험 2에서 상위 두 변수의 상대 이득 차이 m 이 대부분 작아(중앙값 0.092) p_node 가 p_max 근처에 몰렸다.
같은 m 을 더 날카롭게 확률로 바꾸면 노드별 배분 효과가 생기는지 본다.

StepAdaptiveSPT: m < τ 이면 p_max, m ≥ τ 이면 0 (유효 변수가 2개 미만이면 0)
"""

import numpy as np

from .spt import AdaptiveSPT, calculate_relative_gap


class StepAdaptiveSPT(AdaptiveSPT):

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p_max=0.3,
        tau=0.1,
        epsilon=1e-6,
        random_state=None
    ):
        if not 0 <= tau <= 1:
            raise ValueError("tau must be between 0 and 1.")
        super().__init__(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            p_max=p_max,
            epsilon=epsilon,
            random_state=random_state
        )
        self.tau = tau

    def _get_split_probability(self, feature_results):
        if len(feature_results) < 2:
            return 0.0
        m = calculate_relative_gap(feature_results, epsilon=self.epsilon)
        return float(self.p_max) if m < self.tau else 0.0
