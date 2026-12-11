"""팀원의 Selective v2.5 노트북에서 RBC-CART 모델 코드를 모듈 하나로 조립한다 → src/aspt/rbc.py

    git show origin/research/rbc-cart:results/selective_v2.5.ipynb > /tmp/sv25.ipynb
    python scripts/build_rbc.py /tmp/sv25.ipynb

노트북 셀 7(UncertaintyCART), 9(HybridUncertaintyCART), 10(RBCCART)에서 함수·클래스 정의만 원문 그대로 가져온다.
알고리즘은 바꾸지 않는다. 공통 실험 환경용 래퍼(RBCCARTTunable)만 맨 아래에 추가한다.
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = Path(sys.argv[1])
cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
KEEP = {7: ["safe_split_midpoint_v25", "generate_candidates_v25", "gain_bias_v25", "gain_variance_v25",
            "SafeTeamCART", "UncertaintyCART", "tree_signature"],
        9: ["HybridUncertaintyCART"],
        10: ["RBCCART"]}

parts = []
for i, names in KEEP.items():
    code = "".join(cells[i]["source"])
    lines = code.split("\n")
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            parts.append(f"# ---- 노트북 셀 {i}: {node.name}\n" + "\n".join(lines[start:node.end_lineno]))

HEADER = f'''"""
RBC-CART (팀원 Selective v2.5, research/rbc-cart 브랜치 커밋 241c940) — 자동 생성 파일, 직접 고치지 말 것.

scripts/build_rbc.py 가 노트북 셀 7·9·10의 함수·클래스 정의를 원문 그대로 조립했다. 노트북 SHA256: {hashlib.sha256(NB.read_bytes()).hexdigest()[:16]}
점수: S(s) = Gini(s) · R_γ(s) − η·B(s) − β·σ(s). 최종 RBC-CART 는 γ=5, η=1, β=0.
공통 실험 환경에서는 맨 아래 RBCCARTTunable 을 쓴다(깊이·최소 잎·γ 를 인자로 받음).
"""
import numpy as np
import pandas as pd

from aspt.spt import CART as TeamCART
from aspt.spt import gini_impurity
'''

WRAPPER = '''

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
'''
out = ROOT / "src" / "aspt" / "rbc.py"
out.write_text(HEADER + "\n\n" + "\n\n\n".join(parts) + WRAPPER, encoding="utf-8")
print("작성:", out, sum(1 for _ in out.open(encoding="utf-8")), "줄")
