"""exp5_missing 결과 DB → 대시보드용 CSV 2개.

robust.csv    : 데이터셋·모델·시나리오·지표별 clean 값, 결손 시 값, 변화량
scenarios.csv : 시나리오별 주입량과 '모든 모델이 같은 마스크를 받았는지' 검증 결과
usage: python3 scripts/export_dashboard.py results/exp5_missing.sqlite out_dir
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aspt_bench.report import robustness_frames  # noqa: E402

db, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
robust, mask_check, info = robustness_frames(db)
r = robust[(robust.imbalance == "none") & robust.metric.isin(["macro_f1", "fnr", "recall", "pr_auc"])].copy()
r["group"] = r.scenario.where(r.scenario.str.startswith("group:") & ~r.scenario.str.contains(r"^group:[0-9.]+$"), "")
r["group"] = r["group"].str.replace("group:", "", regex=False)
cols = ["dataset", "model", "mode", "label", "rate", "scenario", "group", "metric", "clean", "value", "delta", "n_runs"]
r = r[cols].sort_values(["dataset", "model", "mode", "rate", "scenario", "metric"])
for c in ["clean", "value", "delta"]:
    r[c] = r[c].round(5)
r.to_csv(out / "robust.csv", index=False)

mc = mask_check.groupby(["dataset", "scenario"]).agg(
    checks=("n_unique_masks", "size"), consistent=("n_unique_masks", lambda s: int((s == 1).sum())),
    models=("n_models", "max")).reset_index()
s = info.merge(mc, on=["dataset", "scenario"])
s["injected_pct"] = (s.injected_rate_of_observed * 100).round(2)
s["missing_after_pct"] = (s.missing_rate_after * 100).round(2)
s["affected_columns"] = s.affected_columns.round(1)
s = s[["dataset", "scenario", "label", "mode", "rate", "injected_pct", "affected_columns", "missing_after_pct",
       "checks", "consistent", "models"]].sort_values(["dataset", "mode", "rate", "scenario"])
s.to_csv(out / "scenarios.csv", index=False)
print(len(r), "robust rows;", len(s), "scenario rows;", f"mask consistent {int(s.consistent.sum())}/{int(s.checks.sum())}")
