"""데이터 분할. 모든 모델이 같은 fold 를 쓰도록 인덱스를 디스크에 캐시한다.

strategy
* stratified : 층화 K-Fold (shuffle, seed 별로 다른 분할) — 기본값
* official   : 데이터셋이 제공하는 공식 train/test (현재 계획 데이터셋에는 없음, 보조 aps). fold 1개
* ordered    : 시간·사이클 순서대로 연속 구간 K-Fold (SECOM 시각, Hydraulic 사이클 순서).
               seed 와 무관하게 동일. 인접 표본 간 정보 누설을 줄이는 용도. 미래 구간도 학습에 들어간다.
* forward    : 전진(expanding window) 시간 분할. fold k 는 시간상 앞의 모든 구간으로 학습하고 바로 다음
               구간으로 시험한다(TimeSeriesSplit). 과거 데이터로 이후 제품을 예측하는 실제 제조 환경을
               반영한다(팀 결정 ⑧, SECOM). seed 와 무관하게 동일.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedGroupKFold, TimeSeriesSplit, train_test_split

from .datasets import DATA_ROOT, Dataset

SPLIT_DIR = DATA_ROOT / "splits"

Fold = tuple[np.ndarray, np.ndarray]


def _make_folds(ds: Dataset, strategy: str, n_folds: int, seed: int) -> list[Fold]:
    if strategy == "stratified":
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in skf.split(np.zeros(ds.n_samples), ds.y)]
    if strategy == "group_auto":
        # 같은 특성 벡터가 학습·시험에 동시에 들어가지 않게 묶는다. 중복이 없으면 stratified 와 같다
        # (팀원 Selective v2.5 STEP 6-2B와 같은 규칙: StratifiedGroupKFold(shuffle, random_state=seed)).
        g = ds.groups
        if g is None or len(np.unique(g)) == ds.n_samples:
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            return [(tr, te) for tr, te in skf.split(np.zeros(ds.n_samples), ds.y)]
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in sgkf.split(np.zeros(ds.n_samples), ds.y, groups=g)]
    if strategy == "official":
        if ds.official_split is None:
            raise ValueError(f"{ds.name}: 공식 분할이 없음")
        return [ds.official_split]
    if strategy == "ordered":
        order = ds.order if ds.order is not None else np.arange(ds.n_samples)
        folds = []
        for tr_pos, te_pos in KFold(n_splits=n_folds, shuffle=False).split(order):
            folds.append((np.sort(order[tr_pos]), np.sort(order[te_pos])))
        return folds
    if strategy == "forward":
        if ds.order is None:
            raise ValueError(f"{ds.name}: 시간 순서 정보가 없어 forward 분할을 할 수 없음")
        return [(np.sort(ds.order[tr]), np.sort(ds.order[te]))
                for tr, te in TimeSeriesSplit(n_splits=n_folds).split(ds.order)]
    raise ValueError(f"unknown split strategy: {strategy}")


def get_folds(ds: Dataset, strategy: str = "stratified", n_folds: int = 5, seed: int = 42,
              cache: bool = True) -> list[Fold]:
    path = SPLIT_DIR / f"{ds.name}__{strategy}__k{n_folds}__s{seed}.npz"
    if cache and path.exists():
        z = np.load(path)
        if int(z["n_samples"]) == ds.n_samples:
            k = int(z["n_folds"])
            return [(z[f"train_{i}"], z[f"test_{i}"]) for i in range(k)]
    folds = _make_folds(ds, strategy, n_folds, seed)
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0, "train/test 인덱스 중복"
    if cache:
        SPLIT_DIR.mkdir(parents=True, exist_ok=True)
        arrays = {"n_samples": ds.n_samples, "n_folds": len(folds)}
        for i, (tr, te) in enumerate(folds):
            arrays[f"train_{i}"] = tr
            arrays[f"test_{i}"] = te
        np.savez_compressed(path, **arrays)
    return folds


def inner_split(y_train: np.ndarray, val_size: float = 0.2, seed: int = 0,
                time_rank: np.ndarray | None = None, groups: np.ndarray | None = None) -> Fold:
    """하이퍼파라미터 선택용 학습 fold 내부 검증 분할(위치 인덱스 반환).

    time_rank 가 주어지면(시간 순서 분할) 학습 fold 안에서도 시간 순서를 지킨다:
    가장 늦은 val_size 비율을 검증, 나머지 과거를 학습으로 쓴다(팀 결정 ⑧). 아니면 층화 무작위 분할.
    """
    idx = np.arange(len(y_train))
    if time_rank is not None:
        order = np.argsort(time_rank, kind="stable")
        n_val = max(1, int(round(len(idx) * val_size)))
        return np.sort(order[:-n_val]), np.sort(order[-n_val:])
    if groups is not None and len(np.unique(groups)) < len(groups):
        # 같은 특성 벡터가 학습·검증에 나뉘지 않게: StratifiedGroupKFold 의 첫 fold를 검증으로 씀
        k = max(2, int(round(1 / val_size)))
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        fit_idx, val_idx = next(sgkf.split(idx, y_train, groups=groups))
        return np.sort(fit_idx), np.sort(val_idx)
    counts = np.bincount(y_train)
    stratify = y_train if counts[counts > 0].min() >= 2 else None
    fit_idx, val_idx = train_test_split(idx, test_size=val_size, random_state=seed, stratify=stratify)
    return np.sort(fit_idx), np.sort(val_idx)


def subsample_minority(train_idx: np.ndarray, y: np.ndarray, positive_class: int, ratio: float,
                       seed: int) -> np.ndarray:
    """학습 데이터의 양성 비율을 ratio 로 낮춘다(음성 전체 유지). 시험 데이터는 건드리지 않는다.
    현재 비율이 이미 ratio 이하이면 그대로 반환한다."""
    ytr = y[train_idx]
    pos = train_idx[ytr == positive_class]
    neg = train_idx[ytr != positive_class]
    n_pos = int(round(ratio * len(neg) / (1.0 - ratio)))
    n_pos = max(2, n_pos)
    if n_pos >= len(pos):
        return train_idx
    rng = np.random.default_rng(seed)
    keep = rng.choice(pos, n_pos, replace=False)
    return np.sort(np.concatenate([neg, keep]))
