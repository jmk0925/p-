"""평가 지표(계획서 9.3). 이진 분류의 양성은 불량/고장/소수 클래스."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

NAN = float("nan")


def _safe(fn, *a, **k) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(fn(*a, **k))
    except ValueError:
        return NAN


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None,
                    n_classes: int, positive_class: int | None = None) -> dict[str, float]:
    labels = list(range(n_classes))
    m: dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": _safe(balanced_accuracy_score, y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
    }
    per_rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for k, r in enumerate(per_rec):
        m[f"recall_c{k}"] = float(r)

    if n_classes == 2:
        p = 1 if positive_class is None else positive_class
        n = 1 - p
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[n, p]).ravel()
        m.update(tn=tn, fp=fp, fn=fn, tp=tp)
        m["recall"] = tp / (tp + fn) if tp + fn else NAN
        m["fnr"] = fn / (tp + fn) if tp + fn else NAN
        m["fpr"] = fp / (fp + tn) if fp + tn else NAN
        m["precision"] = tp / (tp + fp) if tp + fp else NAN
        m["f1_pos"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else NAN
        if proba is not None:
            s = proba[:, p]
            m["roc_auc"] = _safe(roc_auc_score, y_true == p, s)
            m["pr_auc"] = _safe(average_precision_score, y_true == p, s)
    elif proba is not None:
        present = np.unique(y_true)
        if len(present) == n_classes:
            m["roc_auc"] = _safe(roc_auc_score, y_true, proba, multi_class="ovr", average="macro", labels=labels)
        aps = [_safe(average_precision_score, y_true == k, proba[:, k]) for k in present]
        m["pr_auc"] = float(np.nanmean(aps)) if aps else NAN
    return {k: float(v) for k, v in m.items()}
