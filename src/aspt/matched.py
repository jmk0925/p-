"""
실험 2: 평균 탐색 확률을 맞춘 고정 확률 SPT (Matched SPT)

03_ASPT_Development.ipynb STEP 22-3 의 run_matched_p_experiment 절차를 모델 하나로 감쌌다.
같은 학습 데이터, 같은 하이퍼파라미터, 같은 random_state 로
  1) AdaptiveSPT 를 먼저 학습하고
  2) 그 트리의 분할 노드 p_node 평균(matched_p)을 구한 뒤
  3) p = matched_p 인 SPT 를 학습해 예측에 쓴다.
학습 데이터만 사용하므로 시험 데이터 정보가 들어가지 않는다.
Adaptive SPT 와 탐색량(평균 p)은 같고, 노드별 배분만 다르다.
"""

import numpy as np

from .spt import SPT, AdaptiveSPT
from .diagnostic import StepAdaptiveSPT


class MatchedSPT:

    def __init__(
        self,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=2,
        p_max=0.3,
        epsilon=1e-6,
        random_state=None,
        tau=None
    ):
        # tau 를 주면 기준 모델이 StepAdaptiveSPT(τ 진단 실험), 없으면 AdaptiveSPT(실험 2)
        self.tau = tau
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.p_max = p_max
        self.epsilon = epsilon
        self.random_state = random_state

    def fit(self, X, y):
        common = dict(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
        )
        if self.tau is None:
            adaptive = AdaptiveSPT(p_max=self.p_max, epsilon=self.epsilon, **common).fit(X, y)
        else:
            adaptive = StepAdaptiveSPT(p_max=self.p_max, tau=self.tau, epsilon=self.epsilon, **common).fit(X, y)
        p_nodes = [log["p_node"] for log in adaptive.node_logs() if log.get("p_node") is not None]
        # 분할 노드가 없으면(뿌리가 잎) 무작위 분할도 일어나지 않으므로 p = 0
        self.matched_p_ = float(np.mean(p_nodes)) if p_nodes else 0.0
        self.tree_ = SPT(p=self.matched_p_, **common).fit(X, y)
        self.classes_ = getattr(self.tree_, "classes_", None)
        return self

    def predict(self, X):
        return self.tree_.predict(X)

    def predict_proba(self, X):
        return self.tree_.predict_proba(X)

    def node_logs(self):
        return self.tree_.node_logs()

    def complexity(self):
        result = dict(self.tree_.complexity())
        result["matched_p"] = self.matched_p_
        return result
