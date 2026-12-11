"""YAML 설정 기반 공통 실험 실행기.

루프 순서: dataset → seed → fold → imbalance → model
* fold·결손 마스크·불균형 표본은 모델과 무관하게 먼저 정해지므로 모든 모델이 같은 데이터로 평가된다.
* 하이퍼파라미터는 학습 fold 내부 검증 분할(inner split)에서만 고른다. 시험 데이터는 선택에 쓰지 않는다.
* 실행 단위 하나가 실패해도 error_logs 에 남기고 다음으로 넘어간다.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import os
import pickle
import platform
import socket
import subprocess
import sys
import time
import tracemalloc
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.model_selection import ParameterGrid

from .datasets import PROJECT_ROOT, load_dataset
from .metrics import compute_metrics
from .missing import build_test_scenarios
from .models import align_proba, build_model
from .preprocess import Preprocessor
from .splits import get_folds, inner_split, subsample_minority
from .storage import Storage

DEFAULTS: dict[str, Any] = {
    "experiment": {"name": "unnamed", "db": None},
    "datasets": [],
    "models": [],
    "validation": {"strategy": "stratified", "folds": 5, "seeds": [42], "inner_val_size": 0.2,
                   "selection_metric": "macro_f1", "overrides": {}, "threshold_tuning": False},
    "preprocessing": {"impute": "median", "max_missing_rate": None, "drop_constant": True,
                      "add_indicator": False},
    "imbalance": [None],
    "robustness": [],
    "monitoring": {"peak_memory": True, "node_logs": True, "train_metrics": True},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> tuple[dict, str]:
    text = Path(path).read_text(encoding="utf-8")
    cfg = _merge(DEFAULTS, yaml.safe_load(text) or {})
    if not cfg["datasets"]:
        raise ValueError("config: datasets 가 비어 있음")
    if not cfg["models"]:
        raise ValueError("config: models 가 비어 있음")
    for m in cfg["models"]:
        if "name" not in m:
            raise ValueError(f"config: model 에 name 이 없음: {m}")
        m.setdefault("class", m["name"])
        m.setdefault("params", {})
        m.setdefault("param_grid", None)
    if cfg["imbalance"] in (None, []):
        cfg["imbalance"] = [None]
    return cfg, text


def code_version() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (sha or "nogit") + ("-dirty" if dirty and sha else "")
    except Exception:
        return "nogit"


def _lib_versions() -> dict:
    import pandas, scipy, sklearn

    return {"numpy": np.__version__, "pandas": pandas.__version__, "sklearn": sklearn.__version__,
            "scipy": scipy.__version__}


def model_seed(seed: int, fold: int) -> int:
    return int(np.random.SeedSequence([seed, fold]).generate_state(1)[0] % (2**31 - 1))


def _predict(model, X: np.ndarray, K: int):
    pred = np.asarray(model.predict(X)).astype(np.int64)
    proba = None
    if hasattr(model, "predict_proba"):
        proba = align_proba(model, model.predict_proba(X), K)
    return pred, proba


def _select_params(spec: dict, X_train, y_train, ds, pp_cfg, sel_metric, val_size, seed, mseed,
                   time_rank=None, groups=None):
    """학습 fold 내부 검증 분할에서 param_grid 를 탐색한다. time_rank 가 있으면 시간 순서 내부 검증."""
    grid = spec.get("param_grid")
    if not grid:
        return dict(spec["params"]), None, []
    fit_idx, val_idx = inner_split(y_train, val_size, seed, time_rank, groups)
    Xf, Xv = X_train.iloc[fit_idx], X_train.iloc[val_idx]
    pp = Preprocessor.from_config(pp_cfg).fit(Xf)
    Af, Av = pp.transform(Xf), pp.transform(Xv)
    results = []
    for g in ParameterGrid(grid):
        params = {**spec["params"], **g}
        m = build_model(spec["class"], params, mseed).fit(Af, y_train[fit_idx])
        pred, proba = _predict(m, Av, ds.n_classes)
        score = compute_metrics(y_train[val_idx], pred, proba, ds.n_classes, ds.positive_class)[sel_metric]
        results.append({"params": g, "score": score})
    best = max(results, key=lambda r: (np.nan_to_num(r["score"], nan=-np.inf)))  # 동점이면 먼저 나온 조합
    return {**spec["params"], **best["params"]}, best["score"], results


def _tune_threshold(spec: dict, params: dict, X_train, y_train, ds, pp_cfg, metric, val_size, seed, mseed,
                    time_rank=None, groups=None) -> float:
    """이진 분류에서 불량(양성) 판정 임계값을 학습 fold 내부 검증으로 고른다. 시험 데이터는 쓰지 않는다.

    하이퍼파라미터 선택과 같은 내부 분할에서, 선택된 파라미터로 학습한 모델의 양성 확률에 대해
    metric 이 가장 높은 임계값을 고른다. 동점이면 기본값 0.5에 가장 가까운 값을 쓴다.
    """
    pos = ds.positive_class
    fit_idx, val_idx = inner_split(y_train, val_size, seed, time_rank, groups)
    Xf, Xv = X_train.iloc[fit_idx], X_train.iloc[val_idx]
    pp = Preprocessor.from_config(pp_cfg).fit(Xf)
    m = build_model(spec["class"], params, mseed).fit(pp.transform(Xf), y_train[fit_idx])
    _, proba = _predict(m, pp.transform(Xv), ds.n_classes)
    score_pos, yv = proba[:, pos], y_train[val_idx]
    best_t, best = 0.5, -np.inf
    for t in np.unique(np.concatenate([score_pos, [0.5]])):
        pred = np.where(score_pos >= t, pos, 1 - pos)
        sc = np.nan_to_num(compute_metrics(yv, pred, proba, ds.n_classes, pos)[metric], nan=-np.inf)
        if sc > best + 1e-12 or (abs(sc - best) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best = float(t), sc
    return best_t


def run_single(store: Storage, exp_id: int, cfg: dict, ds, spec: dict, seed: int, fold: int,
               strategy: str, imb, tr_idx: np.ndarray, te_idx: np.ndarray, scenarios: list, run_key: str):
    val_cfg, mon = cfg["validation"], cfg["monitoring"]
    # 결측 처리 방식은 모델 특성: 모델별 preprocessing 이 공통 설정을 덮어쓴다(예: NaN 직접 처리 모델은 impute: none)
    pp_cfg = {**cfg["preprocessing"], **(spec.get("preprocessing") or {})}
    K, pos = ds.n_classes, ds.positive_class
    mseed = model_seed(seed, fold)
    X_tr, y_tr = ds.X.iloc[tr_idx], ds.y[tr_idx]
    X_te, y_te = ds.X.iloc[te_idx], ds.y[te_idx]
    run_id = store.start_run(
        experiment_id=exp_id, run_key=run_key, dataset=ds.name, model=spec["name"], model_class=spec["class"],
        seed=seed, model_seed=mseed, fold=fold, split_strategy=strategy, imbalance_ratio=imb,
        n_train=len(tr_idx), n_test=len(te_idx),
        n_train_pos=int((y_tr == pos).sum()) if pos is not None else None,
    )
    stage = "hp_search"
    try:
        time_rank = None
        if strategy in ("forward", "ordered") and ds.order is not None:
            rank = np.empty(ds.n_samples, dtype=np.int64)
            rank[ds.order] = np.arange(ds.n_samples)
            time_rank = rank[tr_idx]          # 시간 분할이면 내부 검증도 시간 순서 보존
        params, val_score, hp_results = _select_params(
            spec, X_tr, y_tr, ds, pp_cfg, val_cfg["selection_metric"], val_cfg["inner_val_size"], seed, mseed,
            time_rank, None if ds.groups is None else ds.groups[tr_idx])

        stage = "preprocess"
        pp = Preprocessor.from_config(pp_cfg).fit(X_tr)
        A_tr = pp.transform(X_tr)
        A_te = pp.transform(X_te)

        stage = "fit"
        model = build_model(spec["class"], params, mseed)
        gc.collect()
        w0, c0 = time.perf_counter(), time.process_time()
        model.fit(A_tr, y_tr)
        fit_wall, fit_cpu = time.perf_counter() - w0, time.process_time() - c0

        stage = "predict"
        w0, c0 = time.perf_counter(), time.process_time()
        pred, proba = _predict(model, A_te, K)
        pred_wall, pred_cpu = time.perf_counter() - w0, time.process_time() - c0

        stage = "metrics"
        store.add_metrics(run_id, "clean", "test", compute_metrics(y_te, pred, proba, K, pos))
        if mon.get("train_metrics", True):
            ptr, prtr = _predict(model, A_tr, K)
            store.add_metrics(run_id, "clean", "train", compute_metrics(y_tr, ptr, prtr, K, pos))
        if val_score is not None:
            store.add_metrics(run_id, "clean", "val", {val_cfg["selection_metric"]: val_score})
        if val_cfg.get("threshold_tuning") and K == 2 and pos is not None and proba is not None:
            # 보조 분석: 내부 검증으로 고른 임계값을 적용한 결과를 'clean_thr' 로 따로 저장 (기본 결과는 그대로)
            stage = "threshold"
            t = _tune_threshold(spec, params, X_tr, y_tr, ds, pp_cfg, val_cfg["selection_metric"],
                                val_cfg["inner_val_size"], seed, mseed, time_rank,
                                None if ds.groups is None else ds.groups[tr_idx])
            pred_t = np.where(proba[:, pos] >= t, pos, 1 - pos)
            store.add_metrics(run_id, "clean_thr", "test",
                              {**compute_metrics(y_te, pred_t, proba, K, pos), "threshold": t})
        for name, X_sc, info in scenarios:
            p_sc, pr_sc = _predict(model, pp.transform(X_sc), K)
            store.add_metrics(run_id, name, "test", compute_metrics(y_te, p_sc, pr_sc, K, pos))
            store.add_scenario(run_id, name, info)

        stage = "resources"
        res = {"fit_wall_s": fit_wall, "fit_cpu_s": fit_cpu, "predict_wall_s": pred_wall,
               "predict_cpu_s": pred_cpu, "latency_us_per_sample": pred_wall / max(1, len(te_idx)) * 1e6,
               "n_features_dropped": pp.n_dropped_}
        try:
            res["model_size_bytes"] = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
        except Exception as e:  # 피클 불가 모델
            res["model_size_error"] = repr(e)
        if hasattr(model, "complexity"):
            res.update(model.complexity())
        if mon.get("peak_memory", True):
            # tracemalloc 오버헤드가 시간 측정에 섞이지 않도록 같은 seed 로 별도 학습해 측정
            gc.collect()
            tracemalloc.start()
            m2 = build_model(spec["class"], params, mseed).fit(A_tr, y_tr)
            res["peak_mem_fit_mb"] = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
            _predict(m2, A_te, K)
            res["peak_mem_predict_mb"] = (tracemalloc.get_traced_memory()[1] - base) / 2**20
            tracemalloc.stop()
            del m2
        store.add_resources(run_id, res)
        if mon.get("node_logs", True) and hasattr(model, "node_logs"):
            store.add_node_logs(run_id, model.node_logs())

        store.finish_run(run_id, "done", params=params, hp_search=hp_results, val_score=val_score,
                         n_features_used=A_tr.shape[1])
        return run_id, store.con.execute(
            "SELECT value FROM metrics WHERE run_id=? AND split='test' AND scenario='clean' AND metric='macro_f1'",
            (run_id,)).fetchone()[0], fit_wall
    except Exception as e:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        store.con.rollback()
        store.finish_run(run_id, "failed")
        store.log_error(experiment_id=exp_id, run_id=run_id, dataset=ds.name, model=spec["name"], seed=seed,
                        fold=fold, stage=stage, error_type=type(e).__name__, message=str(e)[:2000],
                        traceback=traceback.format_exc())
        raise


def run_experiment(config_path: str | Path, db_path: str | Path | None = None, resume: bool = False,
                   fail_fast: bool = False, quiet: bool = False) -> Path:
    cfg, text = load_config(config_path)
    name = cfg["experiment"]["name"]
    db_path = Path(db_path or cfg["experiment"].get("db") or PROJECT_ROOT / "results" / f"{name}.sqlite")
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path
    store = Storage(db_path)
    exp_id = store.start_experiment(
        name=name, config_yaml=text, config_hash=hashlib.sha256(text.encode()).hexdigest()[:12],
        code_version=code_version(), host=socket.gethostname(), platform=platform.platform(),
        python=sys.version.split()[0], n_cpu=os.cpu_count(), library_versions=str(_lib_versions()),
    )
    log = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    log(f"[exp {exp_id}] {name} → {db_path}")
    val = cfg["validation"]
    n_done = n_fail = n_skip = 0
    status = "done"
    try:
        for ds_name in cfg["datasets"]:
            try:
                ds = load_dataset(ds_name)
            except Exception as e:
                n_fail += 1
                store.log_error(experiment_id=exp_id, dataset=ds_name, stage="load_dataset",
                                error_type=type(e).__name__, message=str(e), traceback=traceback.format_exc())
                log(f"  ! {ds_name}: 데이터 로드 실패 {e!r}")
                if fail_fast:
                    raise
                continue
            store.upsert_dataset(ds)
            log(f"  {ds.summary()}")
            ov = val.get("overrides", {}).get(ds_name, {})
            strategy, n_folds = ov.get("strategy", val["strategy"]), ov.get("folds", val["folds"])
            seeds = ov.get("seeds", val["seeds"])
            for seed in seeds:
                folds = get_folds(ds, strategy, n_folds, seed)
                for fold, (tr_idx, te_idx) in enumerate(folds):
                    # 결손 시나리오: 모델과 무관하게 (seed, fold) 마다 한 번 생성 → 모든 모델이 공유
                    scenarios = build_test_scenarios(ds, cfg["robustness"], tr_idx, te_idx, seed, fold)
                    for imb in cfg["imbalance"]:
                        if imb is not None and ds.positive_class is None:
                            continue  # 다중 분류는 불균형 조절 대상 아님
                        tr_used = tr_idx if imb is None else subsample_minority(
                            tr_idx, ds.y, ds.positive_class, float(imb), model_seed(seed, fold))
                        for spec in cfg["models"]:
                            key = f"{name}|{ds_name}|{spec['name']}|{strategy}|k{n_folds}|s{seed}|f{fold}|imb{imb}"
                            if resume and store.is_done(key):
                                n_skip += 1
                                continue
                            try:
                                rid, f1, t = run_single(store, exp_id, cfg, ds, spec, seed, fold, strategy, imb,
                                                        tr_used, te_idx, scenarios, key)
                                n_done += 1
                                log(f"    {spec['name']:18s} seed={seed:<5d} fold={fold} imb={imb!s:5s} "
                                    f"macroF1={f1:.4f} fit={t:.2f}s (run {rid})")
                            except Exception as e:
                                n_fail += 1
                                log(f"    ! {spec['name']} seed={seed} fold={fold}: {type(e).__name__}: {e}")
                                if fail_fast:
                                    raise
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception:
        status = "failed"
        raise
    finally:
        if status == "done" and n_fail:
            status = "done_with_errors"
        store.finish_experiment(exp_id, status)
        store.close()
        log(f"[exp {exp_id}] {status}: done={n_done} failed={n_fail} skipped={n_skip}")
    return db_path
