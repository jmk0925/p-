import numpy as np
import pandas as pd
import pytest

from aspt_bench import Preprocessor, compute_metrics, get_folds, load_dataset
from aspt_bench.datasets import PLAN_DATASETS
from aspt_bench.missing import inject_missing
from aspt_bench.models import check_model_contract
from aspt_bench.runner import run_experiment
from aspt_bench.splits import subsample_minority

EXPECTED_N = {"secom": 1567, "wine_quality": 5320, "steel": 1941, "seismic_bumps": 2584, "hydraulic": 2205,
              "breast_cancer": 569, "ionosphere": 351, "sonar": 208, "qsar_biodeg": 1055,
              "diabetic_retinopathy": 1151}
POSITIVE_IS_MAJORITY = {"diabetic_retinopathy"}  # 질환(DR) 클래스가 53.1% 로 근소한 다수


@pytest.mark.parametrize("name", PLAN_DATASETS)
def test_dataset_shapes(name):
    ds = load_dataset(name)
    assert ds.n_samples == EXPECTED_N[name]
    assert ds.y.min() == 0 and ds.y.max() == ds.n_classes - 1
    assert all(np.issubdtype(t, np.number) for t in ds.X.dtypes)
    if ds.task == "binary":
        assert ds.positive_class == 1
        if name not in POSITIVE_IS_MAJORITY:
            assert (ds.y == 1).sum() <= (ds.y == 0).sum(), "양성은 소수/불량 클래스여야 함"


def test_no_label_leak():
    assert "quality" not in load_dataset("wine_quality").X.columns
    assert "class" not in load_dataset("seismic_bumps").X.columns
    assert "Class" not in load_dataset("diabetic_retinopathy").X.columns


def test_seismic_encoding_and_groups():
    ds = load_dataset("seismic_bumps")
    assert set(ds.X["seismic"].unique()) <= {0, 1, 2, 3} and set(ds.X["shift"].unique()) == {0, 1}
    grouped = sum(ds.feature_groups.values(), [])
    assert len(grouped) == len(set(grouped)) and set(grouped) <= set(ds.X.columns)


def test_preprocessor_uses_train_only():
    tr = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [5.0, 5.0, 5.0, 5.0], "c": [np.nan] * 4})
    te = pd.DataFrame({"a": [np.nan, 100.0], "b": [1.0, 2.0], "c": [1.0, 2.0]})
    pp = Preprocessor().fit(tr)
    assert pp.columns_ == ["a"]  # b 상수, c 전부 결측 → 학습 기준으로 제거
    out = pp.transform(te)
    assert out[0, 0] == 2.0  # 학습 중앙값, 시험값(100)과 무관


def test_folds_cached_and_disjoint(tmp_path, monkeypatch):
    import aspt_bench.splits as sp

    monkeypatch.setattr(sp, "SPLIT_DIR", tmp_path)
    ds = load_dataset("diabetic_retinopathy")
    f1 = get_folds(ds, "stratified", 5, 42)
    f2 = get_folds(ds, "stratified", 5, 42)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(f1, f2))
    allte = np.concatenate([te for _, te in f1])
    assert np.array_equal(np.sort(allte), np.arange(ds.n_samples))
    assert not np.array_equal(get_folds(ds, "stratified", 5, 123)[0][1], f1[0][1])


def test_missing_mask_deterministic_and_observed_only():
    ds = load_dataset("secom")
    X = ds.X.iloc[:200]
    a, _ = inject_missing(X, {"mode": "cell", "rate": 0.1}, seed=1, fold=0)
    b, _ = inject_missing(X, {"mode": "cell", "rate": 0.1}, seed=1, fold=0)
    assert a.isna().equals(b.isna())
    assert (X.isna() <= a.isna()).all().all()  # 원본 결측 유지
    added = a.isna().to_numpy().sum() - X.isna().to_numpy().sum()
    assert abs(added / X.notna().to_numpy().sum() - 0.1) < 0.01


def test_group_missing_hydraulic():
    ds = load_dataset("hydraulic")
    Xm, info = inject_missing(ds.X.iloc[:50], {"mode": "group", "groups": ["PS1"]}, 0, 0, ds.feature_groups)
    assert Xm[ds.feature_groups["PS1"]].isna().all().all()
    assert Xm.drop(columns=ds.feature_groups["PS1"]).notna().all().all()


def test_subsample_minority():
    y = np.array([0] * 900 + [1] * 100)
    idx = subsample_minority(np.arange(1000), y, 1, 0.02, seed=0)
    assert (y[idx] == 0).sum() == 900
    assert abs((y[idx] == 1).mean() - 0.02) < 0.005


def test_metrics_binary():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0, 1, 0, 1, 0])
    m = compute_metrics(y, p, None, 2, 1)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 2)
    assert m["fnr"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("cls", ["majority", "sk_cart", "sk_rf"])
def test_builtin_contract(cls):
    check_model_contract(cls)


def test_runner_end_to_end(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "experiment: {name: t}\n"
        "datasets: [qsar_biodeg]\n"
        "models:\n  - {name: cart, class: sk_cart, params: {max_depth: 3}, param_grid: {max_depth: [2, 3]}}\n"
        "validation: {folds: 2, seeds: [0]}\n"
        "robustness: [{mode: cell, rate: 0.1}]\n"
    )
    db = run_experiment(cfg, tmp_path / "r.sqlite", quiet=True)
    import sqlite3

    con = sqlite3.connect(db)
    assert con.execute("SELECT count(*) FROM model_runs WHERE status='done'").fetchone()[0] == 2
    assert con.execute("SELECT count(DISTINCT split) FROM metrics").fetchone()[0] == 3  # train/val/test
    assert con.execute("SELECT count(*) FROM error_logs").fetchone()[0] == 0


from aspt_bench.missing import MODES, build_test_scenarios, expand_scenarios


def test_all_modes_observed_only_and_deterministic():
    ds = load_dataset("secom")
    folds = get_folds(ds, "stratified", 5, 42)
    tr, te = folds[0]
    specs = [{"mode": m, "rate": 0.1} for m in MODES if m != "group"]
    a = build_test_scenarios(ds, specs, tr, te, 42, 0)
    b = build_test_scenarios(ds, specs, tr, te, 42, 0)
    X = ds.X.iloc[te]
    for (na, Xa, ia), (_, Xb, ib) in zip(a, b):
        assert ia["mask_hash"] == ib["mask_hash"], na
        assert (X.isna() <= Xa.isna()).all().all(), na  # 원본 결측 유지
        assert ia["injected_cells"] > 0, na


def test_expand_group_each_and_skip():
    hyd, sec = load_dataset("hydraulic"), load_dataset("secom")
    assert len(expand_scenarios([{"mode": "group", "each": True}], hyd)) == 17
    assert expand_scenarios([{"mode": "group", "rate": 0.1}], sec) == []
    assert expand_scenarios([{"mode": "group", "groups": ["PS1"]}], load_dataset("seismic_bumps")) == []
    assert len(expand_scenarios([{"mode": "cell", "rates": [0.1, 0.2]}], sec)) == 2


def test_block_is_contiguous_in_time():
    ds = load_dataset("hydraulic")
    tr, te = get_folds(ds, "stratified", 5, 42)[0]
    [(_, Xm, info)] = build_test_scenarios(ds, [{"mode": "block", "rate": 0.2, "col_frac": 0.5}], tr, te, 42, 0)
    rows = np.flatnonzero(Xm.isna().any(axis=1).to_numpy())
    ranks = np.sort(te[rows])  # hydraulic 은 행 순서 = 사이클 순서
    pos = np.searchsorted(np.sort(te), ranks)
    assert pos.max() - pos.min() + 1 == len(rows)


def test_same_mask_across_models(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "experiment: {name: m}\n"
        "datasets: [qsar_biodeg]\n"
        "models:\n  - {name: a, class: sk_cart}\n  - {name: b, class: sk_cart, preprocessing: {impute: none}}\n"
        "validation: {folds: 2, seeds: [0]}\n"
        "robustness: [{mode: cell, rates: [0.1, 0.3]}, {mode: mnar, rate: 0.1}, {mode: informative, rate: 0.25}]\n"
        "monitoring: {peak_memory: false}\n"
    )
    db = run_experiment(cfg, tmp_path / "r.sqlite", quiet=True)
    from aspt_bench.report import robustness_frames

    robust, mask_check, _ = robustness_frames(db)
    assert (mask_check.n_models == 2).all() and (mask_check.n_unique_masks == 1).all()
    assert set(robust.scenario) == {"cell:0.1", "cell:0.3", "mnar:0.1", "informative:0.25"}


@pytest.mark.parametrize("cls", ["aspt.spt:CART", "aspt.spt:SPT", "aspt.spt:AdaptiveSPT", "aspt.spt:SelectiveSPT"])
def test_team_model_contract(cls):
    check_model_contract(cls)


def test_team_cart_matches_sklearn_gini():
    """자체 CART(Gini)가 같은 조건의 sklearn CART 와 거의 같게 동작하는지."""
    from sklearn.tree import DecisionTreeClassifier

    from aspt.spt import CART

    ds = load_dataset("hydraulic")
    tr, te = get_folds(ds, "stratified", 5, 42)[0]
    X, y = ds.X.to_numpy(), ds.y
    ours = CART(max_depth=5, min_samples_leaf=2, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    ref = DecisionTreeClassifier(max_depth=5, min_samples_leaf=2, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    assert (ours == ref).mean() > 0.97


# --------------------------------------------------------------------------- 팀 공통 실험 기준 (docs/DECISIONS.md)
def test_wine_dedup_before_split():
    ds = load_dataset("wine_quality")
    full = ds.X.assign(_y=ds.y)
    assert not full.duplicated().any()            # ④ 완전 중복 제거
    assert ds.X["is_red"].sum() == 1359           # red 1,599 → 1,359 (중복 제거 후)
    assert (ds.y == 1).sum() == 1988              # ③ quality <= 5


def test_forward_split_trains_on_past_only():
    ds = load_dataset("secom")
    rank = np.empty(ds.n_samples, dtype=int)
    rank[ds.order] = np.arange(ds.n_samples)
    folds = get_folds(ds, "forward", 5, 0, cache=False)
    assert len(folds) == 5
    for tr, te in folds:
        assert rank[tr].max() < rank[te].min()      # ⑧ 학습은 모두 시험 구간보다 과거
        assert (ds.y[te] == 1).sum() > 0             # 시험 구간마다 불량 표본 존재


def test_block_skipped_without_time_order():
    spec = [{"mode": "block", "rate": 0.1}]
    assert expand_scenarios(spec, load_dataset("wine_quality")) == []   # ⑤
    assert len(expand_scenarios(spec, load_dataset("secom"))) == 1


def test_reference_models_use_gini():
    from aspt_bench.models import SklearnCART, SklearnRF

    assert SklearnCART().params["criterion"] == "gini"   # ①
    assert SklearnRF().params["criterion"] == "gini"


def test_max_missing_rate_drops_by_train_fold():
    ds = load_dataset("secom")
    tr, _ = get_folds(ds, "forward", 5, 0, cache=False)[-1]
    pp = Preprocessor(max_missing_rate=0.5).fit(ds.X.iloc[tr])
    kept_rate = ds.X.iloc[tr][pp.columns_].isna().mean()
    assert (kept_rate <= 0.5).all() and len(pp.columns_) < ds.n_features   # ⑥


def test_inner_split_keeps_time_order_for_forward():
    from aspt_bench.splits import inner_split

    rank = np.array([5, 0, 9, 3, 7, 1, 8, 2, 6, 4])
    fit, val = inner_split(np.zeros(10, dtype=int), 0.2, 0, time_rank=rank)
    assert rank[fit].max() < rank[val].min() and len(val) == 2   # ⑧ 내부 검증도 과거→이후


def test_rank_table_excludes_reference_ensembles():
    import pandas as pd
    from aspt_bench.report import rank_table

    rows = [{"dataset": d, "model": m, "metric": "macro_f1", "scenario": "clean", "imbalance": "none", "mean": v}
            for d in ["a", "b", "c"]
            for m, v in [("cart", 0.7), ("spt", 0.6), ("adaptive_spt", 0.65), ("sk_rf", 0.9)]]
    mat, ranks, fried = rank_table(pd.DataFrame(rows))
    assert "sk_rf" not in mat.columns and fried["n_models"] == 3
    assert (ranks["cart"] == 1).all()


def test_threshold_tuning_adds_separate_results(tmp_path):
    import sqlite3

    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "experiment: {name: t}\n"
        "datasets: [seismic_bumps]\n"
        "models:\n  - {name: cart, class: 'aspt.spt:CART', params: {max_depth: 3}}\n"
        "validation: {folds: 2, seeds: [0], threshold_tuning: true}\n"
    )
    db = run_experiment(cfg, tmp_path / "r.sqlite", quiet=True)
    con = sqlite3.connect(db)
    t = [r[0] for r in con.execute("SELECT value FROM metrics WHERE scenario='clean_thr' AND metric='threshold'")]
    assert len(t) == 2 and all(0.0 <= x <= 1.0 for x in t)
    # 기본(0.5) 결과는 그대로 남는다
    assert con.execute("SELECT count(*) FROM metrics WHERE scenario='clean' AND split='test' "
                       "AND metric='macro_f1'").fetchone()[0] == 2


def test_pairwise_tests_report_p_values():
    import pandas as pd
    from aspt_bench.report import pairwise_tests

    rows = []
    for i, d in enumerate("abcdefgh"):
        for m, v, sd in [("cart", 0.70 + i * 0.01, 0.01), ("spt", 0.68 + i * 0.01, 0.02), ("sk_rf", 0.9, 0.0)]:
            rows.append({"dataset": d, "model": m, "metric": "macro_f1", "scenario": "clean", "imbalance": "none",
                         "mean": v, "std_seed": sd})
    pw = pairwise_tests(pd.DataFrame(rows))
    assert len(pw) == 1 and set(pw[["model_a", "model_b"]].iloc[0]) == {"cart", "spt"}
    r = pw.iloc[0]
    assert r.a_higher == 8 and r.a_lower_std == 8 and 0 < r.p_mean < 0.05


def test_team_extension_models_contract_and_consistency():
    from aspt.matched import MatchedSPT
    from aspt.spt import ASPT, ASPT_LLDT, CART, SPT

    for spec in ("aspt.spt:ASPT", "aspt.spt:ASPT_LLDT", "aspt.matched:MatchedSPT"):
        check_model_contract(spec)
    ds = load_dataset("breast_cancer")
    X, y = ds.X.to_numpy(float), ds.y
    P = dict(max_depth=5, min_samples_leaf=2, min_samples_split=2, random_state=3)

    def same(a, b):
        return (a.predict(X) == b.predict(X)).all() and np.allclose(a.predict_proba(X), b.predict_proba(X))

    # 결합 모델에서 Look-ahead 를 끄면 ASPT, ASPT 에서 확률을 0으로 두면 CART 와 같아야 한다
    assert same(ASPT_LLDT(use_lookahead=False, **P).fit(X, y), ASPT(**P).fit(X, y))
    assert same(ASPT(p_max=0.0, **P).fit(X, y), CART(**P).fit(X, y))
    # LLDT 단독(p_max=0)은 무작위 분할이 없다
    assert ASPT_LLDT(p_max=0.0, **P).fit(X, y).complexity()["random_split_count"] == 0
    # Matched SPT = Adaptive 평균 p 를 고정 확률로 쓴 SPT
    m = MatchedSPT(p_max=0.3, **P).fit(X, y)
    assert 0.0 < m.matched_p_ <= 0.3
    assert same(m, SPT(p=m.matched_p_, **P).fit(X, y))
