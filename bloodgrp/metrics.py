"""Evaluation metrics with 95% confidence intervals (small medical datasets need them)."""

from __future__ import annotations

from math import comb, sqrt

import numpy as np
from sklearn.metrics import roc_auc_score


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k: int, n: int) -> dict:
    return {"value": (k / n) if n else None, "k": int(k), "n": int(n), "ci95": wilson_ci(k, n)}


def binary_report(y_true, y_pred, y_score=None) -> dict:
    """Confusion matrix + sensitivity/specificity etc. Positive class = clumped (1)."""
    t = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    tp = int(((t == 1) & (p == 1)).sum())
    tn = int(((t == 0) & (p == 0)).sum())
    fp = int(((t == 0) & (p == 1)).sum())
    fn = int(((t == 1) & (p == 0)).sum())
    out = {
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "n": len(t),
        "sensitivity": rate(tp, tp + fn),
        "specificity": rate(tn, tn + fp),
        "ppv": rate(tp, tp + fp),
        "npv": rate(tn, tn + fn),
        "accuracy": rate(tp + tn, len(t)),
    }
    if y_score is not None and len(set(t)) == 2:
        out["roc_auc"] = float(roc_auc_score(t, y_score))
    return out


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: do two classifiers differ in error rate on the same items?"""
    t, a, b = (np.asarray(x).astype(int) for x in (y_true, pred_a, pred_b))
    a_right_b_wrong = int(((a == t) & (b != t)).sum())
    a_wrong_b_right = int(((a != t) & (b == t)).sum())
    n = a_right_b_wrong + a_wrong_b_right
    k = min(a_right_b_wrong, a_wrong_b_right)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"a_right_b_wrong": a_right_b_wrong, "a_wrong_b_right": a_wrong_b_right, "p_value": p}


def multiclass_confusion(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), int)
    for a, b in zip(y_true, y_pred):
        m[idx[a], idx[b]] += 1
    return {"labels": labels, "matrix": m.tolist()}
