"""SQLite 결과 집계(계획서 9.3, 14장 결과표).

* 데이터셋별로 독립 집계한다(큰 데이터셋이 결론을 지배하지 않도록 데이터셋 간 평균은 순위로만 비교).
* std_seed : seed 별 fold 평균의 표준편차(반복 학습 안정성, H2)
* std_runs : 모든 (seed, fold) 실행의 표준편차
* Friedman 검정은 데이터셋 단위 평균값으로만 수행한다(fold 를 독립 데이터셋으로 취급하지 않음).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

KEY_METRICS = ["macro_f1", "accuracy", "balanced_accuracy", "recall", "fnr", "fpr", "pr_auc", "roc_auc"]
RES_METRICS = ["fit_wall_s", "fit_cpu_s", "predict_wall_s", "latency_us_per_sample", "peak_mem_fit_mb",
               "model_size_bytes", "depth", "n_leaves", "n_nodes", "split_eval_count", "random_split_count"]
GROUP = ["dataset", "model", "imbalance", "scenario"]


def load_frames(db: str | Path, experiment_id: int | None = None):
    con = sqlite3.connect(db)
    where = "r.status='done'" + (f" AND r.experiment_id={int(experiment_id)}" if experiment_id else "")
    runs = pd.read_sql(f"SELECT * FROM model_runs r WHERE {where}", con)
    met = pd.read_sql(f"SELECT m.* FROM metrics m JOIN model_runs r USING(run_id) WHERE {where}", con)
    res = pd.read_sql(f"SELECT s.* FROM resources s JOIN model_runs r USING(run_id) WHERE {where}", con)
    con.close()
    runs["imbalance"] = runs["imbalance_ratio"].map(lambda v: "none" if pd.isna(v) else f"{v:g}")
    return runs, met, res


def summarize_metrics(runs: pd.DataFrame, met: pd.DataFrame) -> pd.DataFrame:
    df = met.merge(runs[["run_id", "dataset", "model", "seed", "fold", "imbalance"]], on="run_id")
    test = df[df.split == "test"]
    rows = []
    for key, g in test.groupby(GROUP + ["metric"]):
        per_seed = g.groupby("seed")["value"].mean()
        rows.append({**dict(zip(GROUP + ["metric"], key)), "mean": g["value"].mean(),
                     "std_seed": per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan,
                     "std_runs": g["value"].std(ddof=1) if len(g) > 1 else np.nan, "n_runs": len(g)})
    out = pd.DataFrame(rows)
    # Train-Test Gap (clean, macro_f1)
    tr = df[(df.split == "train") & (df.metric == "macro_f1") & (df.scenario == "clean")]
    te = df[(df.split == "test") & (df.metric == "macro_f1") & (df.scenario == "clean")]
    gap = tr.merge(te, on=["run_id", "dataset", "model", "seed", "fold", "imbalance", "scenario", "metric"],
                   suffixes=("_tr", "_te"))
    if len(gap):
        gap["value"] = gap["value_tr"] - gap["value_te"]
        g2 = gap.groupby(GROUP)["value"].agg(["mean", "std", "count"]).reset_index()
        g2 = g2.rename(columns={"std": "std_runs", "count": "n_runs"})
        g2["metric"], g2["std_seed"] = "train_test_gap_macro_f1", np.nan
        out = pd.concat([out, g2], ignore_index=True)
    return out


def summarize_resources(runs: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    df = res.merge(runs[["run_id", "dataset", "model", "imbalance"]], on="run_id")
    cols = [c for c in RES_METRICS if c in df and df[c].notna().any()]
    return df.groupby(["dataset", "model", "imbalance"])[cols].mean().reset_index()


# 단일 트리 연구: 앙상블은 성능 상한을 보여 주는 참고 모델로만 보고하고 순위·검정에서 뺀다.
REFERENCE_MODELS = {"sk_rf", "rf", "rf_impute"}


def rank_table(summary: pd.DataFrame, metric: str = "macro_f1", higher_is_better: bool = True,
               exclude: set[str] | None = REFERENCE_MODELS):
    s = summary[(summary.metric == metric) & (summary.scenario == "clean") & (summary.imbalance == "none")]
    if exclude:
        s = s[~s.model.isin(exclude)]
    mat = s.pivot(index="dataset", columns="model", values="mean")
    ranks = mat.rank(axis=1, ascending=not higher_is_better)
    friedman = None
    complete = mat.dropna()
    if complete.shape[0] >= 3 and complete.shape[1] >= 3:
        from scipy.stats import friedmanchisquare

        stat, p = friedmanchisquare(*[complete[c].to_numpy() for c in complete.columns])
        friedman = {"statistic": float(stat), "p_value": float(p), "n_datasets": int(complete.shape[0]),
                    "n_models": int(complete.shape[1])}
    return mat, ranks, friedman


def pairwise_tests(summary: pd.DataFrame, metric: str = "macro_f1", exclude: set[str] | None = REFERENCE_MODELS):
    """단일 트리 쌍별 Wilcoxon 부호 순위 검정 (데이터셋 단위, 보정 전 p).

    성능(mean)이 더 높은 데이터셋 수와, seed 간 편차(std_seed)가 더 작은 데이터셋 수를 함께 보고한다.
    """
    from itertools import combinations

    from scipy.stats import wilcoxon

    s = summary[(summary.metric == metric) & (summary.scenario == "clean") & (summary.imbalance == "none")]
    if exclude:
        s = s[~s.model.isin(exclude)]
    mean = s.pivot(index="dataset", columns="model", values="mean").dropna()
    sd = s.pivot(index="dataset", columns="model", values="std_seed").reindex(mean.index)
    rows = []
    if len(mean) < 3:
        return pd.DataFrame(rows)

    def _p(x, y):
        d = (x - y).dropna()
        return float(wilcoxon(d).pvalue) if len(d) >= 3 and (d != 0).any() else float("nan")

    for a, b in combinations(sorted(mean.columns), 2):
        d = mean[a] - mean[b]
        e = (sd[a] - sd[b]).dropna()
        rows.append({"model_a": a, "model_b": b, "n_datasets": len(d),
                     "a_higher": int((d > 0).sum()), "mean_diff": float(d.mean()), "p_mean": _p(mean[a], mean[b]),
                     "a_lower_std": int((e < 0).sum()) if len(e) else np.nan,
                     "p_std_seed": _p(sd[a], sd[b]) if len(e) else np.nan})
    return pd.DataFrame(rows)


def _fmt(mean, std):
    if pd.isna(mean):
        return "—"
    return f"{mean:.4f}" if pd.isna(std) else f"{mean:.4f} ± {std:.4f}"


def write_report(db: str | Path, out_dir: str | Path | None = None, experiment_id: int | None = None) -> Path:
    db = Path(db)
    out = Path(out_dir) if out_dir else db.with_name(db.stem + "_report")
    out.mkdir(parents=True, exist_ok=True)
    runs, met, res = load_frames(db, experiment_id)
    if runs.empty:
        raise ValueError("완료된 실행(status='done')이 없음")
    summ = summarize_metrics(runs, met)
    rsum = summarize_resources(runs, res)
    mat, ranks, fried = rank_table(summ)
    summ.to_csv(out / "summary_metrics.csv", index=False)
    rsum.to_csv(out / "summary_resources.csv", index=False)
    mat.to_csv(out / "macro_f1_by_dataset.csv")
    ranks.to_csv(out / "macro_f1_ranks.csv")

    lines = [f"# 실험 결과 요약 — {db.name}", ""]
    clean = summ[(summ.scenario == "clean") & (summ.imbalance == "none")]
    for ds, g in clean.groupby("dataset"):
        lines += [f"## {ds}", "", "| 모델 | Macro-F1 (±std_seed) | 성능 편차(std_runs) | FNR | PR-AUC | Train-Test Gap |"
                  " 학습시간(s) | 노드 수 |", "|---|---|---|---|---|---|---|---|"]
        for model, gm in g.groupby("model"):
            get = lambda m: gm[gm.metric == m].iloc[0] if (gm.metric == m).any() else None
            f1, fnr, pr, gap = get("macro_f1"), get("fnr"), get("pr_auc"), get("train_test_gap_macro_f1")
            r = rsum[(rsum.dataset == ds) & (rsum.model == model) & (rsum.imbalance == "none")]
            t = r["fit_wall_s"].iloc[0] if len(r) else np.nan
            nn = r["n_nodes"].iloc[0] if len(r) and "n_nodes" in r else np.nan
            lines.append(
                f"| {model} | {_fmt(f1['mean'], f1['std_seed']) if f1 is not None else '—'} "
                f"| {f1['std_runs']:.4f} | {_fmt(fnr['mean'], np.nan) if fnr is not None else '—'} "
                f"| {_fmt(pr['mean'], np.nan) if pr is not None else '—'} "
                f"| {_fmt(gap['mean'], np.nan) if gap is not None else '—'} | {t:.3f} | {nn:.0f} |")
        lines.append("")
    ref = sorted(set(clean.model) & REFERENCE_MODELS)
    lines += ["## 데이터셋별 Macro-F1 순위 (1=최고, 단일 트리만)", "",
              f"참고 모델({', '.join(ref)})은 순위와 Friedman 검정에서 제외했다." if ref else "", "", ranks.round(2).to_markdown() if len(ranks) else "—", "",
              f"평균 순위: {ranks.mean().round(2).to_dict()}", ""]
    if fried:
        lines.append(f"Friedman: χ²={fried['statistic']:.3f}, p={fried['p_value']:.4f} "
                     f"({fried['n_datasets']} datasets × {fried['n_models']} models)")
    else:
        lines.append("Friedman: 데이터셋·모델이 각각 3개 이상일 때 계산")
    pw = pairwise_tests(summ)
    if len(pw):
        pw.to_csv(out / "pairwise_tests.csv", index=False)
        lines += ["", "## 단일 트리 쌍별 비교 (Wilcoxon 부호 순위 검정, 데이터셋 단위, 다중 비교 보정 전)", "",
                  "a_higher: A의 Macro-F1이 더 높은 데이터셋 수 / a_lower_std: A의 seed 간 편차가 더 작은 데이터셋 수", "",
                  pw.round(4).to_markdown(index=False)]
    thr = summ[(summ.scenario == "clean_thr") & summ.metric.isin(["macro_f1", "fnr", "recall", "threshold"])]
    if len(thr):
        base = summ[(summ.scenario == "clean") & summ.metric.isin(["macro_f1", "fnr", "recall"])].assign(scenario="0.5")
        both = pd.concat([base, thr.assign(scenario=thr.scenario.replace("clean_thr", "tuned"))])
        lines += ["", "## 불량 판정 임계값: 기본 0.5 vs 내부 검증으로 고른 값 (test)", "",
                  both.pivot_table(index=["dataset", "model", "imbalance"], columns=["metric", "scenario"],
                                   values="mean").round(4).to_markdown()]
    sc = summ[~summ.scenario.str.startswith("clean") & (summ.metric.isin(["macro_f1", "fnr"]))]
    if len(sc):
        lines += ["", "## 결손 시나리오 (test)", "",
                  sc.pivot_table(index=["dataset", "model", "imbalance"], columns=["metric", "scenario"],
                                 values="mean").round(4).to_markdown()]
    imb = summ[(summ.imbalance != "none") & (summ.scenario == "clean") & summ.metric.isin(["macro_f1", "fnr", "recall"])]
    if len(imb):
        lines += ["", "## 학습 데이터 불균형 조절 (test, clean)", "",
                  imb.pivot_table(index=["dataset", "model"], columns=["metric", "imbalance"],
                                  values="mean").round(4).to_markdown()]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# --------------------------------------------------------------------------- 모의 결손(Experiment 5) 집계
ROBUST_METRICS = ["macro_f1", "recall", "fnr", "fpr", "pr_auc", "balanced_accuracy"]


def robustness_frames(db: str | Path, experiment_id: int | None = None):
    """결손 시나리오별 성능과 clean 대비 변화량, 마스크 동일성 검증 결과를 반환한다.

    반환: (robust, mask_check, scenario_info)
      robust      : dataset, model, imbalance, scenario, mode, rate, metric, clean, value, delta, rel_change, n_runs
      mask_check  : (dataset, seed, fold, scenario) 별 모델 간 mask_hash 고유값 개수 (1이어야 정상)
      scenario_info: 시나리오별 평균 주입 셀 수·영향 변수 수
    """
    import json

    runs, met, _ = load_frames(db, experiment_id)
    con = sqlite3.connect(db)
    sc = pd.read_sql("SELECT * FROM scenarios", con)
    con.close()
    sc = sc[sc.run_id.isin(runs.run_id)]
    info = pd.json_normalize(sc["info"].map(json.loads))
    sc = pd.concat([sc[["run_id"]].reset_index(drop=True), info], axis=1)
    sc = sc.merge(runs[["run_id", "dataset", "model", "seed", "fold", "imbalance"]], on="run_id")

    mask_check = (sc.groupby(["dataset", "seed", "fold", "scenario"])
                  .agg(n_models=("model", "nunique"), n_unique_masks=("mask_hash", "nunique")).reset_index())

    agg_cols = {c: "mean" for c in ["injected_cells", "injected_rate_of_observed", "affected_columns",
                                     "affected_rows", "missing_rate_after"] if c in sc}
    scen_info = sc.groupby(["dataset", "scenario", "mode", "rate", "label"]).agg(agg_cols).reset_index()

    df = met.merge(runs[["run_id", "dataset", "model", "seed", "fold", "imbalance"]], on="run_id")
    df = df[(df.split == "test") & df.metric.isin(ROBUST_METRICS)]
    clean = df[df.scenario == "clean"][["run_id", "metric", "value"]].rename(columns={"value": "clean"})
    dirty = df[df.scenario != "clean"].merge(clean, on=["run_id", "metric"])
    dirty["delta"] = dirty["value"] - dirty["clean"]
    keys = ["dataset", "model", "imbalance", "scenario", "metric"]
    robust = dirty.groupby(keys).agg(clean=("clean", "mean"), value=("value", "mean"), delta=("delta", "mean"),
                                     delta_std=("delta", "std"), n_runs=("delta", "size")).reset_index()
    robust["rel_change"] = robust["delta"] / robust["clean"].where(robust["clean"].abs() > 1e-12)
    meta = scen_info[["dataset", "scenario", "mode", "rate", "label"]].drop_duplicates(["dataset", "scenario"])
    robust = robust.merge(meta, on=["dataset", "scenario"], how="left")
    return robust, mask_check, scen_info


def write_robustness(db: str | Path, out_dir: str | Path | None = None, experiment_id: int | None = None) -> Path:
    db = Path(db)
    out = Path(out_dir) if out_dir else db.with_name(db.stem + "_report")
    out.mkdir(parents=True, exist_ok=True)
    robust, mask_check, scen_info = robustness_frames(db, experiment_id)
    robust.to_csv(out / "robustness.csv", index=False)
    mask_check.to_csv(out / "mask_check.csv", index=False)
    scen_info.to_csv(out / "scenario_info.csv", index=False)
    bad = mask_check[mask_check.n_unique_masks > 1]
    print(f"mask check: {len(mask_check) - len(bad)}/{len(mask_check)} (dataset·seed·fold·scenario) 조합에서 "
          f"모든 모델이 같은 마스크 사용")
    return out
