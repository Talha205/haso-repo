"""Evaluation metrics and the corrected resampled t-test (Section III.E)."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def recall_at_k(y_true, y_score, k: float = 0.20) -> float:
    """Share of positives found in the top-scored k fraction of customers."""
    y_true = np.asarray(y_true)
    n_top = max(1, int(round(k * len(y_true))))
    top = np.argsort(y_score)[::-1][:n_top]
    pos = y_true.sum()
    return 100.0 * y_true[top].sum() / pos if pos else float("nan")


def lift_at_k(y_true, y_score, k: float = 0.10) -> float:
    y_true = np.asarray(y_true)
    n_top = max(1, int(round(k * len(y_true))))
    top = np.argsort(y_score)[::-1][:n_top]
    base = y_true.mean()
    return (y_true[top].mean() / base) if base else float("nan")


def evaluate(y_true, y_score) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "brier": brier_score_loss(y_true, y_score),
        "lift@10": lift_at_k(y_true, y_score, 0.10),
        "recall@20": recall_at_k(y_true, y_score, 0.20),
    }


def nadeau_bengio_ttest(a, b, n_train: int, n_test: int):
    """Corrected resampled t-test [47] for repeated cross-validation.

    The naive paired t-test is anti-conservative here because the training
    sets overlap across folds; the correction inflates the variance by
    (1/k + n_test/n_train).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    k = len(d)
    if k < 2:
        return float("nan"), float("nan")
    var = d.var(ddof=1)
    if var == 0:
        return float("nan"), 1.0
    corrected = var * (1.0 / k + n_test / n_train)
    t = d.mean() / np.sqrt(corrected)
    return t, 2.0 * (1.0 - stats.t.cdf(abs(t), df=k - 1))


def holm(pvals: dict) -> dict:
    """Holm step-down adjustment."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (key, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[key] = running
    return out
