"""고운의 LLDT v2 노트북에서 최종 모델 코드를 모듈 하나로 조립한다 → src/aspt/lldt_v2.py

    python scripts/build_lldt_v2.py

노트북(LLDT_v2_Research.ipynb)은 다른 노트북(LLDT_Research.ipynb)의 셀을 문자열로 가져와
치환한 뒤 exec 하는 방식으로 모델을 만든다. 이 스크립트는 그 과정을 그대로 재현한다.
  - 같은 셀, 같은 문자열 치환(노트북 STEP 11, 24, 28)을 같은 순서로 적용
  - 각 셀에서는 함수·클래스 정의와 대문자 상수만 가져오고, 검증·출력 코드는 뺀다
  - 최종 설정은 노트북 STEP 32와 같다(원본 class_separation_scores 사용)
알고리즘은 바꾸지 않는다. 깊이·최소 잎 크기는 노트북에서 전역 상수이므로,
공통 환경용 래퍼(LLDTv2Model)가 학습할 때만 이 상수를 인스턴스 값으로 바꿔 쓴다.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIG = json.loads((ROOT / "LLDT_Research.ipynb").read_text(encoding="utf-8"))["cells"]
V2 = json.loads((ROOT / "LLDT_v2_Research.ipynb").read_text(encoding="utf-8"))["cells"]


def src(cells, i):
    return "".join(cells[i]["source"])


def defs_only(code, keep_consts=()):
    """함수·클래스 정의와 지정한 대문자 상수만 원문 그대로 남긴다."""
    tree = ast.parse(code)
    lines = code.split("\n")
    out = []
    for node in tree.body:
        keep = isinstance(node, (ast.FunctionDef, ast.ClassDef))
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            keep = node.targets[0].id in keep_consts
        if keep:
            start = (node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno) - 1
            out.append("\n".join(lines[start:node.end_lineno]))
    return "\n\n\n".join(out)


# --- 노트북 STEP 11: 기존 LLDT 클래스 추출과 수정 (LLDT_v2 셀 10과 동일한 치환)
original_source = src(ORIG, 41)
class_source = original_source[
    original_source.index("class LookaheadDecisionTree:"):
    original_source.index("# 모델 설정 및 호환성 사전 검증")
]
assert "if chosen.gain <= GAIN_TOL:" in class_source
class_source = class_source.replace("class LookaheadDecisionTree:", "class BaselineDecisionTree:")
class_source = class_source.replace("if chosen.gain <= GAIN_TOL:", "if not ALLOW_ZERO_GAIN and chosen.gain <= GAIN_TOL:")
class_source = class_source.replace("node_id = self.n_nodes_", "node_id = self.n_nodes_ + 1")
old_tie_break = """
                best_idx = int(
                    np.flatnonzero(
                        scores
                        >= scores.max() - GAIN_TOL
                    )[0]
                )
"""
new_tie_break = """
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
"""
assert old_tie_break.strip() in class_source
class_source = class_source.replace(old_tie_break.strip(), new_tie_break.strip())

# --- 노트북 STEP 24: 부모 후보 선정 메서드 분리 (LLDT_v2 셀 23)
old_parent_selection = """
            candidates = (
                ranked
                if self.policy in (
                    "full",
                    "feature_full"
                )
                else ranked[:self.parent_k]
            )
"""
new_parent_selection = """
            candidates = self._select_parent_candidates(
                X, ranked
            )
"""
assert old_parent_selection.strip() in class_source
v2_base_source = class_source.replace(old_parent_selection.strip(), new_parent_selection.strip())
parent_method_source = """
    def _select_parent_candidates(self, X, ranked):

        if self.policy in ("full", "feature_full"):
            return ranked

        return ranked[:self.parent_k]

"""
v2_base_source = v2_base_source.replace("    def fit(self, X, y):", parent_method_source + "    def fit(self, X, y):")
v2_base_source = v2_base_source.replace("class BaselineDecisionTree:", "class ConfigurableDecisionTree:")

# --- 노트북 STEP 28: 자식 노드 평가 메서드 분리 (LLDT_v2 셀 27)
old_child_evaluation = """
                    gains = np.array([
                        self._child_gain(
                            X[masks[j]],
                            ys[j],
                            depth + 1,
                            features=child_features
                        )
                        for j in range(2)
                    ])
"""
new_child_evaluation = """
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
"""
assert old_child_evaluation.strip() in v2_base_source
combined_source = v2_base_source.replace(old_child_evaluation.strip(), new_child_evaluation.strip())
child_method_source = """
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

"""
combined_source = combined_source.replace("    def _grow(self, X, y, depth):", child_method_source + "    def _grow(self, X, y, depth):")
combined_source = combined_source.replace("class ConfigurableDecisionTree:", "class AdaptiveChildDecisionTree:")

HEADER = '''"""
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
'''

parts = [
    HEADER,
    "# ---- LLDT_Research 셀 13~15: 분할 평가 엔진",
    defs_only(src(ORIG, 13), keep_consts=("GAIN_TOL",)),
    defs_only(src(ORIG, 14)),
    defs_only(src(ORIG, 15)),
    "# ---- LLDT_Research 셀 41 → 노트북 STEP 11 치환: BaselineDecisionTree",
    class_source,
    "# ---- 노트북 STEP 24 치환: ConfigurableDecisionTree",
    v2_base_source,
    "# ---- 노트북 STEP 28 치환: AdaptiveChildDecisionTree",
    combined_source,
    "# ---- LLDT_v2 셀 17, 19, 21: 부모 후보 다양성",
    defs_only(src(V2, 17)),
    defs_only(src(V2, 19)),
    defs_only(src(V2, 21)),
    "# ---- LLDT_v2 셀 25, 26: 자식 변수 선정",
    defs_only(src(V2, 25)),
    defs_only(src(V2, 26), keep_consts=("CHILD_METHODS",)),
    "# ---- LLDT_v2 셀 27: LLDTv2",
    defs_only(src(V2, 27)),
]

WRAPPER = '''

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
'''

out = ROOT / "src" / "aspt" / "lldt_v2.py"
out.write_text("\n\n\n".join(parts) + WRAPPER, encoding="utf-8")
print("작성:", out, sum(1 for _ in out.open(encoding="utf-8")), "줄")
