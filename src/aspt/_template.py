"""새 트리 모델 템플릿. 복사해서 aspt/spt.py 등으로 만든 뒤 구현한다.

점검:  PYTHONPATH=src python3 -m aspt_bench check-model aspt.spt:SPT --params '{"p": 0.2}'
"""

import numpy as np


class TemplateTree:
    def __init__(self, max_depth=5, min_samples_leaf=5, p=0.2, random_state=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.p = p
        self.random_state = random_state  # 실행기가 (seed, fold) 에서 만든 정수를 넣어 준다

    def fit(self, X: np.ndarray, y: np.ndarray):
        """X: float64 (n, d), 결측 대체 완료 / y: int 0..K-1"""
        self.rng_ = np.random.default_rng(self.random_state)  # 모든 무작위성은 이 rng 만 사용
        self.classes_ = np.unique(y)
        self.n_classes_ = int(y.max()) + 1
        self.split_eval_count_ = 0      # 평가한 분할 후보 수 (Experiment 6)
        self.random_split_count_ = 0    # 실제 무작위 분할 횟수 (Experiment 2: 탐색 비율)
        self._node_logs = []
        # TODO: 트리 구축. 각 내부 노드마다 아래 형식으로 기록
        # self._node_logs.append(dict(node_id=..., depth=..., n_samples=..., entropy=..., best_gain=...,
        #                             second_gain=..., p_node=..., split_type="greedy"|"random",
        #                             lookahead_improvement=None, split_eval_count=...))
        raise NotImplementedError
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """(n, K) — 열 순서 0..K-1, 행 합 1"""
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(1)

    def complexity(self) -> dict:
        return {"depth": ..., "n_leaves": ..., "n_nodes": ...,
                "split_eval_count": self.split_eval_count_, "random_split_count": self.random_split_count_}

    def node_logs(self) -> list[dict]:
        return self._node_logs
