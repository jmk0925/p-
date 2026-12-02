"""공통 모델 인터페이스와 참고(reference) 모델.

팀원 구현체(CART·SPT·Adaptive SPT 등)는 아래 규약만 지키면 YAML 에서 ``class: "aspt.spt:SPT"`` 로 실행된다.

필수
    __init__(..., random_state=None)     # random_state 인자를 받으면 실행기가 seed 를 넣어 준다
    fit(X: np.ndarray[float64], y: np.ndarray[int]) -> self
        X 는 결측이 대체된 2차원 배열, y 는 0..K-1 정수
    predict(X) -> np.ndarray[int]
    predict_proba(X) -> np.ndarray (n, K)  # 열 순서는 classes_ (없으면 0..K-1)

선택
    classes_                              # 학습에 등장한 클래스(정렬)
    complexity() -> dict                  # depth, n_leaves, n_nodes, split_eval_count, random_split_count ...
    node_logs() -> list[dict]             # Experiment 3 노드 로그. 키는 storage.NODE_LOG_COLUMNS 참고

`check_model_contract` 로 규약 준수 여부를 미리 확인할 수 있다.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


class MajorityClassifier:
    """최빈 클래스 예측. 파이프라인 동작 확인용 하한선."""

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        counts = np.array([(y == c).sum() for c in self.classes_], dtype=float)
        self.prior_ = counts / counts.sum()
        self.majority_ = self.classes_[counts.argmax()]
        return self

    def predict(self, X):
        return np.full(len(X), self.majority_, dtype=np.int64)

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(X), 1))

    def complexity(self):
        return {"depth": 0, "n_leaves": 1, "n_nodes": 1}


class SklearnCART:
    """scikit-learn CART. 구현체 차이 확인용 참고 모델(계획서 Experiment 1).
    분할 기준은 팀 구현(CART·SPT·Adaptive·Selective)과 같은 Gini 가 기본이다(팀 결정 ①)."""

    def __init__(self, max_depth=None, min_samples_leaf=1, min_samples_split=2, criterion="gini",
                 random_state=None):
        self.params = dict(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                           min_samples_split=min_samples_split, criterion=criterion)
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = DecisionTreeClassifier(**self.params, random_state=self.random_state).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def complexity(self):
        t = self.model_.tree_
        return {"depth": int(self.model_.get_depth()), "n_leaves": int(self.model_.get_n_leaves()),
                "n_nodes": int(t.node_count)}


class SklearnRF:
    """Random Forest 참고 모델. n_jobs=1 로 고정해 다른 모델과 자원 측정 조건을 맞춘다. 분할 기준 Gini(팀 결정 ①)."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1, max_features="sqrt",
                 criterion="gini", random_state=None):
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                           max_features=max_features, criterion=criterion)
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = RandomForestClassifier(**self.params, n_jobs=1, random_state=self.random_state).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def complexity(self):
        ests = self.model_.estimators_
        return {"depth": float(np.mean([e.get_depth() for e in ests])),
                "n_leaves": int(sum(e.get_n_leaves() for e in ests)),
                "n_nodes": int(sum(e.tree_.node_count for e in ests))}


BUILTIN: dict[str, type] = {
    "majority": MajorityClassifier,
    "sk_cart": SklearnCART,
    "sk_rf": SklearnRF,
}


def resolve_class(spec: str) -> type:
    """'majority' 같은 내장 이름 또는 'package.module:ClassName'."""
    if spec in BUILTIN:
        return BUILTIN[spec]
    if ":" not in spec:
        raise ValueError(f"model class '{spec}' 는 내장 이름({', '.join(BUILTIN)}) 또는 'module:Class' 형식이어야 함")
    mod, cls = spec.split(":", 1)
    return getattr(importlib.import_module(mod), cls)


def build_model(cls_spec: str, params: dict[str, Any] | None = None, random_state: int | None = None):
    cls = resolve_class(cls_spec)
    params = dict(params or {})
    if "random_state" in inspect.signature(cls).parameters:
        params["random_state"] = random_state
    return cls(**params)


def align_proba(model, proba: np.ndarray, n_classes: int) -> np.ndarray:
    """학습 fold 에 일부 클래스가 없을 때도 (n, K) 열 순서를 0..K-1 로 맞춘다."""
    proba = np.asarray(proba, dtype=np.float64)
    if proba.shape[1] == n_classes:
        return proba
    classes = getattr(model, "classes_", None)
    if classes is None or len(classes) != proba.shape[1]:
        raise ValueError(f"predict_proba 열 수({proba.shape[1]})가 클래스 수({n_classes})와 다르고 classes_ 가 없음")
    out = np.zeros((len(proba), n_classes))
    out[:, np.asarray(classes, dtype=int)] = proba
    return out


def check_model_contract(cls_spec: str, params: dict | None = None) -> list[str]:
    """작은 데이터로 인터페이스 규약을 점검하고, 통과한 항목 메시지를 반환한다(실패 시 AssertionError)."""
    rng = np.random.default_rng(0)
    msgs = []
    for K in (2, 3):
        X = rng.normal(size=(120, 5))
        y = (np.digitize(X[:, 0], np.quantile(X[:, 0], np.linspace(0, 1, K + 1)[1:-1]))).astype(np.int64)
        m = build_model(cls_spec, params, random_state=0)
        assert m.fit(X, y) is m, "fit() 은 self 를 반환해야 함"
        pred = np.asarray(m.predict(X))
        assert pred.shape == (len(X),), f"predict shape {pred.shape}"
        assert set(np.unique(pred)) <= set(range(K)), "predict 는 0..K-1 정수를 반환해야 함"
        proba = align_proba(m, m.predict_proba(X), K)
        assert proba.shape == (len(X), K), f"predict_proba shape {proba.shape}"
        assert np.allclose(proba.sum(1), 1.0, atol=1e-6), "predict_proba 행 합이 1이 아님"
        msgs.append(f"K={K}: fit/predict/predict_proba OK (train acc={np.mean(pred == y):.3f})")
        if hasattr(m, "complexity"):
            msgs.append(f"K={K}: complexity() = {m.complexity()}")
        if hasattr(m, "node_logs"):
            logs = m.node_logs()
            assert isinstance(logs, list), "node_logs() 는 list[dict] 를 반환해야 함"
            msgs.append(f"K={K}: node_logs() {len(logs)} rows")
        # 같은 seed 재현성
        m2 = build_model(cls_spec, params, random_state=0).fit(X, y)
        assert np.array_equal(np.asarray(m2.predict(X)), pred), "같은 random_state 에서 결과가 재현되지 않음"
    msgs.append("same random_state → identical predictions OK")
    return msgs
