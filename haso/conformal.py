"""Mondrian (label- and group-conditional) conformal router.

Implements Section III.B of:
  "Risk-Controlled Human-AI Task Allocation for AI Sales Agents Using
   Conformal Prediction" (ICACS'27, paper 5780).

The router releases a customer to the automated channel only when the
prediction set at level alpha rules out a positive outcome, i.e. when
Gamma(x) == {0}.  Under exchangeability of calibration and test positives
this bounds the miss rate P(A = AI | Y = 1) by alpha -- Eq. (4).
"""
from __future__ import annotations

import numpy as np


def nonconformity(proba: np.ndarray, label: int) -> np.ndarray:
    """Eq. (2):  s_k(x) = 1 - p_hat(y = k | x).

    Parameters
    ----------
    proba : array of shape (n, 2), predicted class probabilities.
    label : 0 or 1.
    """
    return 1.0 - proba[:, label]


def conformal_pvalues(
    cal_proba: np.ndarray,
    cal_y: np.ndarray,
    test_proba: np.ndarray,
) -> np.ndarray:
    """Eq. (3): class-conditional p-values for both labels.

    Returns an array of shape (n_test, 2) where column k holds p_k(x),
    computed against the calibration points that actually carry label k.
    The +1 in numerator and denominator is the finite-sample correction
    that keeps the p-value valid for calibration sets of any size.
    """
    n_test = test_proba.shape[0]
    pvals = np.zeros((n_test, 2), dtype=float)

    for k in (0, 1):
        mask = cal_y == k
        n_k = int(mask.sum())
        if n_k == 0:
            # No calibration data for this label: the most conservative
            # p-value is 1, which keeps the customer with a human.
            pvals[:, k] = 1.0
            continue

        s_cal = np.sort(nonconformity(cal_proba[mask], k))
        s_test = nonconformity(test_proba, k)
        # |{i : s_k(x_i) >= s_k(x)}| via binary search on the sorted array
        ge = n_k - np.searchsorted(s_cal, s_test, side="left")
        pvals[:, k] = (ge + 1.0) / (n_k + 1.0)

    return pvals


def prediction_sets(pvals: np.ndarray, alpha: float) -> list[set[int]]:
    """Gamma(x) = {k : p_k(x) > alpha}."""
    return [
        {k for k in (0, 1) if pvals[i, k] > alpha}
        for i in range(pvals.shape[0])
    ]


def route(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """Boolean mask: True where the customer is released to the AI agent.

    A customer goes to the agent only when Gamma(x) == {0}; sets {1},
    {0, 1} and the empty set all go to a human seller.
    """
    keep_0 = pvals[:, 0] > alpha
    keep_1 = pvals[:, 1] > alpha
    return keep_0 & ~keep_1


class MondrianConformalRouter:
    """Label-conditional router, optionally conditioned on a group variable.

    When ``groups`` are supplied to :meth:`calibrate` and :meth:`route`, the
    Mondrian taxonomy becomes the pair (label, group), so the guarantee of
    Eq. (4) holds inside each group rather than only on average.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = alpha
        self._cal_proba: np.ndarray | None = None
        self._cal_y: np.ndarray | None = None
        self._cal_groups: np.ndarray | None = None

    def calibrate(self, cal_proba, cal_y, groups=None) -> "MondrianConformalRouter":
        cal_proba = np.asarray(cal_proba, dtype=float)
        if cal_proba.ndim != 2 or cal_proba.shape[1] != 2:
            raise ValueError("cal_proba must have shape (n, 2)")
        self._cal_proba = cal_proba
        self._cal_y = np.asarray(cal_y).astype(int)
        self._cal_groups = None if groups is None else np.asarray(groups)
        return self

    def pvalues(self, test_proba, groups=None) -> np.ndarray:
        if self._cal_proba is None:
            raise RuntimeError("call calibrate() first")
        test_proba = np.asarray(test_proba, dtype=float)

        if self._cal_groups is None or groups is None:
            return conformal_pvalues(self._cal_proba, self._cal_y, test_proba)

        groups = np.asarray(groups)
        out = np.ones((test_proba.shape[0], 2), dtype=float)
        for g in np.unique(groups):
            te = groups == g
            ca = self._cal_groups == g
            if not ca.any():
                continue  # unseen group: p = 1, routed to a human
            out[te] = conformal_pvalues(
                self._cal_proba[ca], self._cal_y[ca], test_proba[te]
            )
        return out

    def route(self, test_proba, groups=None) -> np.ndarray:
        return route(self.pvalues(test_proba, groups), self.alpha)


def routing_metrics(to_ai: np.ndarray, y_true: np.ndarray) -> dict:
    """Automation rate, miss rate and human-tier concentration.

    miss rate = P(A = AI | Y = 1), the quantity bounded by alpha.
    """
    to_ai = np.asarray(to_ai).astype(bool)
    y_true = np.asarray(y_true).astype(int)
    pos = y_true == 1
    base = pos.mean() if len(y_true) else float("nan")
    human = ~to_ai
    human_pos_rate = y_true[human].mean() if human.any() else float("nan")
    return {
        "automated_pct": 100.0 * to_ai.mean(),
        "missed_pos_pct": 100.0 * to_ai[pos].mean() if pos.any() else float("nan"),
        "human_tier_pos_rate_pct": 100.0 * human_pos_rate,
        "human_tier_lift": human_pos_rate / base if base else float("nan"),
    }
