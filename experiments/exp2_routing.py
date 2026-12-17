#!/usr/bin/env python3
"""Experiment 2 (RQ2-RQ3): conformal routing, subgroup audit, drift.

Reproduces Table IV, Table V, Fig. 3 and Fig. 4.

    python experiments/exp2_routing.py --dataset bank
    python experiments/exp2_routing.py --dataset telco
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from haso.conformal import MondrianConformalRouter, routing_metrics   # noqa: E402
from haso.data import load_bank, load_telco                            # noqa: E402
from haso.metrics import recall_at_k                                   # noqa: E402
from haso.models import SEED, build_models                             # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
ALPHAS = [0.01, 0.05, 0.10, 0.20, 0.30]

# Bank -> CatBoost (best in Experiment 1); Telco -> LR (simplest of the tied set)
SCORER = {"bank": "CatBoost", "telco": "LR"}


def _fit_scorer(ds, name, tr_idx):
    model = build_models(ds.categorical, ds.numeric)[name]
    model.fit(ds.X.iloc[tr_idx], ds.y[tr_idx])
    return model


def routing_sweep(ds, model_name: str, n_splits: int = 5) -> pd.DataFrame:
    """Five stratified outer folds; inner 75/25 proper-train / calibration split."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(cv.split(ds.X, ds.y)):
        proper, calib = train_test_split(
            tr, test_size=0.25, random_state=SEED, stratify=ds.y[tr]
        )
        model = _fit_scorer(ds, model_name, proper)
        cal_p = model.predict_proba(ds.X.iloc[calib])
        te_p = model.predict_proba(ds.X.iloc[te])

        for alpha in ALPHAS:
            r = MondrianConformalRouter(alpha).calibrate(cal_p, ds.y[calib])
            m = routing_metrics(r.route(te_p), ds.y[te])
            rows.append({"fold": fold, "rule": f"alpha={alpha:.2f}", "alpha": alpha, **m})

        # Baseline 1: the common fixed cut-off.
        rows.append({"fold": fold, "rule": "naive p<0.5", "alpha": np.nan,
                     **routing_metrics(te_p[:, 1] < 0.5, ds.y[te])})

        # Baseline 2: fixed budget -- reserve the top 20% for human sellers.
        cut = np.quantile(te_p[:, 1], 0.80)
        rows.append({"fold": fold, "rule": "budget top-20% to humans", "alpha": np.nan,
                     **routing_metrics(te_p[:, 1] < cut, ds.y[te])})
    return pd.DataFrame(rows)


def subgroup_audit(ds, model_name: str, alpha: float = 0.10,
                   n_splits: int = 5) -> pd.DataFrame:
    """Class-conditional vs. group-conditional calibration, per group."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(cv.split(ds.X, ds.y)):
        proper, calib = train_test_split(
            tr, test_size=0.25, random_state=SEED, stratify=ds.y[tr]
        )
        model = _fit_scorer(ds, model_name, proper)
        cal_p, te_p = model.predict_proba(ds.X.iloc[calib]), model.predict_proba(ds.X.iloc[te])
        g_cal, g_te = ds.groups[calib], ds.groups[te]

        marginal = MondrianConformalRouter(alpha).calibrate(cal_p, ds.y[calib]).route(te_p)
        grouped = (MondrianConformalRouter(alpha)
                   .calibrate(cal_p, ds.y[calib], g_cal).route(te_p, g_te))

        for g in np.unique(g_te):
            sel = g_te == g
            for label, routed in (("class-conditional", marginal), ("group-conditional", grouped)):
                rows.append({"fold": fold, "group": g, "calibration": label,
                             **routing_metrics(routed[sel], ds.y[te][sel])})
    return pd.DataFrame(rows)


def temporal(ds, model_name: str, recent_only: bool = False) -> pd.DataFrame:
    """Bank only: train 0-60%, calibrate 60-80% (or the most recent 5%), test 80-100%."""
    n = len(ds.y)
    proper = np.arange(0, int(0.60 * n))
    calib = np.arange(int(0.75 * n) if recent_only else int(0.60 * n), int(0.80 * n))
    test = np.arange(int(0.80 * n), n)

    model = _fit_scorer(ds, model_name, proper)
    cal_p, te_p = model.predict_proba(ds.X.iloc[calib]), model.predict_proba(ds.X.iloc[test])
    rows = []
    for alpha in ALPHAS:
        r = MondrianConformalRouter(alpha).calibrate(cal_p, ds.y[calib])
        rows.append({"alpha": alpha, "recent_only": recent_only,
                     **routing_metrics(r.route(te_p), ds.y[test])})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bank", "telco"], required=True)
    args = ap.parse_args()

    ds = load_bank() if args.dataset == "bank" else load_telco()
    name = SCORER[args.dataset]
    available = build_models(ds.categorical, ds.numeric)
    if name not in available:
        raise SystemExit(f"{name} unavailable -- install it (see requirements.txt)")
    print(f"{ds.summary()}\nscoring model: {name}")
    RESULTS.mkdir(exist_ok=True)

    sweep = routing_sweep(ds, name)
    sweep.to_csv(RESULTS / f"exp2_{args.dataset}_routing_per_fold.csv", index=False)
    agg = sweep.groupby("rule")[["automated_pct", "missed_pos_pct",
                                 "human_tier_pos_rate_pct", "human_tier_lift"]]
    print("\n== Table IV / Table V ==")
    print(agg.agg(["mean", "std"]).round(2))
    agg.mean().round(2).to_csv(RESULTS / f"exp2_{args.dataset}_routing_summary.csv")

    audit = subgroup_audit(ds, name)
    audit.to_csv(RESULTS / f"exp2_{args.dataset}_subgroup_per_fold.csv", index=False)
    print("\n== Fig. 4: missed positives by group at alpha = 0.10 ==")
    print(audit.groupby(["group", "calibration"])["missed_pos_pct"].mean().round(2))

    if args.dataset == "bank":
        tmp = pd.concat([temporal(ds, name, False), temporal(ds, name, True)])
        tmp.to_csv(RESULTS / "exp2_bank_temporal.csv", index=False)
        print("\n== Fig. 3c: chronological split ==")
        print(tmp.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
