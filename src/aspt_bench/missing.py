"""모의 결손 환경(Experiment 5).

설계 원칙: 결손은 '모델 밖' 공통 환경에서 주입한다.
* 마스크는 (seed, fold, 시나리오) 와 학습 fold 통계에서만 결정되며 모델·불균형 설정과 무관하다
  → 모든 모델이 같은 셀을 잃는다. scenarios 테이블의 mask_hash 로 검증할 수 있다.
* 원본 결측은 그대로 두고 '관측된 값' 에서만 추가로 지운다(원본 결측과 모의 결손 구분).
* 주입 대상은 시험 fold 이다. 대체값은 학습 fold 에서 정한 공통 전처리를 그대로 쓴다.
* 결측 처리 방식(대체 / NaN 직접 처리)은 모델 설정의 preprocessing 으로 정한다.

mode        현장 상황                                 rate 의미
cell        통신 오류 등 무작위 누락(MCAR)            관측 셀 중 누락 비율
column      특정 센서 단절                             통째로 누락되는 변수 비율
group       물리 센서(그룹) 고장                       누락 그룹 비율 (groups 로 직접 지정 가능)
block       일정 시간 동안 일부 센서 정지              시간순 연속 구간이 차지하는 시험 표본 비율
mnar        측정 한계 초과 값 유실(센서 포화)          변수별 학습 상위 rate 분위수 초과값 누락
informative 가장 중요한 센서가 고장난 최악 상황         누락 변수 비율(학습 fold 상호정보량 상위)
"""

from __future__ import annotations

import hashlib
import zlib

import numpy as np
import pandas as pd

MODES = ("cell", "column", "group", "block", "mnar", "informative")
MODE_LABELS = {
    "cell": "무작위 셀 누락",
    "column": "변수 단절",
    "group": "센서 그룹 고장",
    "block": "시간 구간 장애",
    "mnar": "센서 포화",
    "informative": "중요 변수 고장",
}


def scenario_name(spec: dict) -> str:
    if spec.get("name"):
        return spec["name"]
    mode = spec["mode"]
    if spec.get("groups"):
        return f"{mode}:{'+'.join(spec['groups'])}"
    name = f"{mode}:{float(spec.get('rate', 0)):g}"
    if mode == "block" and spec.get("col_frac", 0.3) != 0.3:
        name += f"@{spec['col_frac']:g}"
    return name


def scenario_seed(seed: int, fold: int, name: str) -> np.random.SeedSequence:
    return np.random.SeedSequence([seed, fold, zlib.crc32(name.encode())])


def expand_scenarios(specs: list[dict], ds) -> list[dict]:
    """설정 축약형을 펼치고, 데이터셋에 적용할 수 없는 시나리오는 뺀다.

    {mode: cell, rates: [0.05, 0.1]}  → rate 별 시나리오
    {mode: group, each: true}         → 데이터셋의 센서 그룹마다 하나씩
    block 은 시간 순서 정보(ds.order)가 있는 데이터셋에만 적용한다. 시간 정보가 없으면 연속된 행을 지워도
    '시간 구간 장애'로 해석할 근거가 없기 때문이다(팀 결정 ⑤).
    """
    out: list[dict] = []
    for sp in specs or []:
        sp = dict(sp)
        if sp.get("mode") not in MODES:
            raise ValueError(f"unknown missing mode: {sp.get('mode')} (가능: {', '.join(MODES)})")
        if sp["mode"] == "block" and getattr(ds, "order", None) is None:
            continue
        if sp["mode"] == "group":
            if not ds.feature_groups:
                continue
            if sp.pop("each", False):
                out += [{"mode": "group", "groups": [g]} for g in ds.feature_groups]
                continue
            if sp.get("groups") and not set(sp["groups"]) <= set(ds.feature_groups):
                continue
        rates = sp.pop("rates", None)
        if rates is not None:
            out += [{**sp, "rate": r} for r in rates]
        else:
            out.append(sp)
    return out


def _mask_hash(drop: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(drop, axis=None).tobytes() + str(drop.shape).encode()).hexdigest()[:12]


def informative_ranking(X_train: pd.DataFrame, y_train: np.ndarray, seed: int, max_rows: int = 5000) -> list[str]:
    """학습 fold 에서 상호정보량이 큰 순서의 변수 목록(모델과 무관)."""
    from sklearn.feature_selection import mutual_info_classif

    rng = np.random.default_rng(seed)
    idx = np.arange(len(X_train))
    if len(idx) > max_rows:
        idx = np.sort(rng.choice(idx, max_rows, replace=False))
    Xs = X_train.iloc[idx]
    Xs = Xs.loc[:, Xs.notna().any()]
    Xs = Xs.fillna(Xs.median())
    mi = mutual_info_classif(Xs.to_numpy(), y_train[idx], random_state=seed)
    return list(Xs.columns[np.argsort(-mi, kind="stable")])


def inject_missing(X: pd.DataFrame, spec: dict, seed: int, fold: int,
                   feature_groups: dict[str, list[str]] | None = None,
                   time_rank: np.ndarray | None = None,
                   X_train: pd.DataFrame | None = None,
                   informative_order: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """X(시험 fold)에 결손을 주입한 복사본과 주입 기록을 반환한다."""
    name = scenario_name(spec)
    rng = np.random.default_rng(scenario_seed(seed, fold, name))
    mode = spec["mode"]
    rate = float(spec.get("rate", 0.0))
    observed = X.notna().to_numpy()
    n, p = X.shape
    drop = np.zeros((n, p), dtype=bool)
    cols_idx: np.ndarray | None = None
    info: dict = {"scenario": name, "mode": mode, "rate": rate, "label": MODE_LABELS[mode]}

    if mode == "cell":
        drop = rng.random((n, p)) < rate
    elif mode == "column":
        k = max(1, int(round(rate * p)))
        cols_idx = np.sort(rng.choice(p, k, replace=False))
        drop[:, cols_idx] = True
    elif mode == "group":
        if not feature_groups:
            raise ValueError("group 결손은 feature_groups 가 있는 데이터셋(hydraulic, seismic_bumps 등)에만 적용 가능")
        groups = spec.get("groups")
        if not groups:
            names = sorted(feature_groups)
            k = max(1, int(round(rate * len(names))))
            groups = [str(g) for g in rng.choice(names, k, replace=False)]
        cols = {c for g in groups for c in feature_groups[g]}
        cols_idx = np.flatnonzero(X.columns.isin(cols))
        drop[:, cols_idx] = True
        info["groups"] = list(groups)
    elif mode == "block":
        rank = time_rank if time_rank is not None else np.arange(n)
        order = np.argsort(rank, kind="stable")  # 시험 표본을 시간순으로
        L = max(1, int(round(rate * n)))
        start = int(rng.integers(0, n - L + 1))
        rows = order[start:start + L]
        col_frac = float(spec.get("col_frac", 0.3))
        k = max(1, int(round(col_frac * p)))
        cols_idx = np.sort(rng.choice(p, k, replace=False))
        drop[np.ix_(rows, cols_idx)] = True
        info.update(col_frac=col_frac, n_rows_affected=int(L))
    elif mode == "mnar":
        if X_train is None:
            raise ValueError("mnar 결손은 X_train 이 필요")
        thr = X_train.quantile(1.0 - rate)
        nun = X_train.nunique()
        eligible = (nun >= 10).to_numpy()  # 이진·범주형 변수는 포화 개념이 없으므로 제외
        drop = (X.to_numpy() > thr.to_numpy()[None, :]) & eligible[None, :]
        info["n_eligible_columns"] = int(eligible.sum())
    elif mode == "informative":
        if informative_order is None:
            raise ValueError("informative 결손은 informative_order 가 필요")
        k = max(1, int(round(rate * p)))
        top = informative_order[:k]
        cols_idx = np.flatnonzero(X.columns.isin(top))
        drop[:, cols_idx] = True
        info["columns"] = [str(c) for c in top]

    drop &= observed
    Xm = X.mask(drop)
    if cols_idx is not None and mode in ("column", "group"):
        info["columns"] = [str(c) for c in X.columns[cols_idx]]
    n_obs = int(observed.sum())
    info.update(
        n_cells=int(n * p),
        original_missing_cells=int(n * p - n_obs),
        injected_cells=int(drop.sum()),
        injected_rate_of_observed=float(drop.sum() / n_obs) if n_obs else 0.0,
        affected_columns=int(drop.any(axis=0).sum()),
        affected_rows=int(drop.any(axis=1).sum()),
        missing_rate_after=float((~observed | drop).mean()),
        mask_hash=_mask_hash(drop),
    )
    return Xm, info


def build_test_scenarios(ds, specs: list[dict], tr_idx: np.ndarray, te_idx: np.ndarray, seed: int, fold: int):
    """(seed, fold) 마다 한 번 호출. 반환한 시험 데이터 목록을 모든 모델이 공유한다."""
    expanded = expand_scenarios(specs, ds)
    if not expanded:
        return []
    X_tr, X_te = ds.X.iloc[tr_idx], ds.X.iloc[te_idx]
    time_rank = None
    if ds.order is not None:
        rank = np.empty(ds.n_samples, dtype=np.int64)
        rank[ds.order] = np.arange(ds.n_samples)
        time_rank = rank[te_idx]
    else:
        time_rank = te_idx  # 순서 정보가 없으면 원본 행 순서
    inf_order = None
    if any(s["mode"] == "informative" for s in expanded):
        inf_order = informative_ranking(X_tr, ds.y[tr_idx], int(np.random.SeedSequence([seed, fold]).generate_state(1)[0]))
    out = []
    for sp in expanded:
        Xm, info = inject_missing(X_te, sp, seed, fold, ds.feature_groups, time_rank, X_tr, inf_order)
        out.append((scenario_name(sp), Xm, info))
    return out
