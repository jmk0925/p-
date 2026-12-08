"""τ 진단 실험 1단계: 내부 검증 Macro-F1(split='val')만으로 τ를 고른다. 시험 점수는 읽지 않는다.

    python scripts/select_tau.py results/tau_select.sqlite
규칙(docs/ANALYSIS_PLAN.md): 데이터셋별 평균 → 3종 동일 가중 평균 → 최댓값. 동점이면 작은 τ.
"""
import sqlite3
import sys

import pandas as pd

con = sqlite3.connect(sys.argv[1])
v = pd.read_sql("SELECT r.dataset, r.model, m.value FROM metrics m JOIN model_runs r USING(run_id) "
                "WHERE m.split='val' AND m.metric='macro_f1' AND m.scenario='clean' AND r.status='done'", con)
v["tau"] = v.model.str.replace("step_tau", "").astype(float)
per_ds = v.groupby(["tau", "dataset"]).value.mean().unstack()
per_ds["평균(3종 동일 가중)"] = per_ds.mean(axis=1)
print(per_ds.round(4).to_string())
best = per_ds["평균(3종 동일 가중)"]
tau = best[best == best.max()].index.min()
print(f"\n선정 τ = {tau}  (내부 검증 평균 Macro-F1 {best.max():.4f})")
