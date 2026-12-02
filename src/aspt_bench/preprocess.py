"""학습 fold 내부에서만 fit 하는 공통 전처리.

순서: (1) 학습 데이터 결측률 기준 열 제거 → (2) 결측 대체값 계산 → (3) 학습 데이터에서 상수인 열 제거
모든 통계는 학습 데이터에서만 계산하며, 검증·시험 데이터에는 transform 만 적용한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class Preprocessor:
    def __init__(self, impute: str = "median", max_missing_rate: float | None = None,
                 drop_constant: bool = True, add_indicator: bool = False):
        if impute not in ("median", "mean", "none"):
            raise ValueError("impute must be median | mean | none")
        self.impute = impute
        self.max_missing_rate = max_missing_rate
        self.drop_constant = drop_constant
        self.add_indicator = add_indicator

    @classmethod
    def from_config(cls, cfg: dict | None) -> "Preprocessor":
        return cls(**(cfg or {}))

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        miss = X.isna().mean()
        keep = miss < 1.0
        if self.max_missing_rate is not None:
            keep &= miss <= self.max_missing_rate
        cols = list(X.columns[keep.to_numpy()])
        Xk = X[cols]
        if self.drop_constant:
            nun = Xk.nunique(dropna=True)
            cols = [c for c in cols if nun[c] > 1]
            Xk = X[cols]
        if self.impute == "median":
            fill = Xk.median()
        elif self.impute == "mean":
            fill = Xk.mean()
        else:
            fill = None
        self.columns_ = cols
        self.fill_ = fill
        self.indicator_columns_ = [c for c in cols if self.add_indicator and Xk[c].isna().any()]
        self.feature_names_ = cols + [f"{c}__missing" for c in self.indicator_columns_]
        self.n_dropped_ = X.shape[1] - len(cols)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xc = X[self.columns_]
        parts = []
        out = Xc.fillna(self.fill_) if self.fill_ is not None else Xc
        parts.append(out.to_numpy(dtype=np.float64))
        if self.indicator_columns_:
            parts.append(Xc[self.indicator_columns_].isna().to_numpy(dtype=np.float64))
        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)
