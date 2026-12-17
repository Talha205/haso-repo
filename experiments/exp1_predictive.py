#!/usr/bin/env python3
"""Experiment 1 (RQ1): predictive performance.

Stratified 5-fold cross-validation repeated 3 times (15 folds), plus a
chronological 80/20 hold-out on Bank.  Reproduces Tables II and III.

    python experiments/exp1_predictive.py --dataset bank
    python experiments/exp1_predictive.py --dataset telco
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from haso.data import load_bank, load_telco                      # noqa: E402
from haso.metrics import evaluate, holm, nadeau_bengio_ttest     # noqa: E402
from haso.models import SEED, build_models                       # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"


def cross_validate(ds, n_splits=5, n_repeats=3) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    rows = []
    for fold, (tr, te) in enumerate(cv.split(ds.X, ds.y)):
        for name, model in build_models(ds.categorical, ds.numeric).items():
            model.fit(ds.X.iloc[tr], ds.y[tr])
            score = model.predict_proba(ds.X.iloc[te])[:, 1]
            rows.append({"fold": fold, "model": name, **evaluate(ds.y[te], score)})
            print(f"  fold {fold:2d}  {name:<15} AUC={rows[-1]['roc_auc']:.4f}", flush=True)
    return pd.DataFrame(rows)


def significance(df: pd.DataFrame, n: int, n_splits: int = 5) -> dict:
    """Friedman test, then Nadeau-Bengio vs. the best model with Holm."""
    wide = df.pivot(index="fold", columns="model", values="roc_auc")
    chi2, p_fried = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    best = wide.mean().idxmax()
    n_test = n // n_splits
    n_train = n - n_test
    raw = {
        m: nadeau_bengio_ttest(wide[best], wide[m], n_train, n_test)[1]
        for m in wide.columns if m != best
    }
    return {
        "friedman_chi2": float(chi2),
        "friedman_p": float(p_fried),
        "best_model": best,
        "holm_p_vs_best": {k: float(v) for k, v in holm(raw).items()},
    }


def chronological(ds, frac: float = 0.80) -> pd.DataFrame:
    """Bank only: train on the first 80% of contacts, test on the last 20%."""
    cut = int(len(ds.y) * frac)
    tr, te = slice(0, cut), slice(cut, None)
    print(f"  train positives {ds.y[tr].mean():.3%} -> test positives {ds.y[te].mean():.3%}")
    rows = []
    for name, model in build_models(ds.categorical, ds.numeric).items():
        model.fit(ds.X.iloc[tr], ds.y[tr])
        score = model.predict_proba(ds.X.iloc[te])[:, 1]
        rows.append({"model": name, **evaluate(ds.y[te], score)})
        print(f"  {name:<15} temporal AUC={rows[-1]['roc_auc']:.4f}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bank", "telco"], required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    ds = load_bank() if args.dataset == "bank" else load_telco()
    print(ds.summary())
    RESULTS.mkdir(exist_ok=True)

    print("Cross-validation...")
    per_fold = cross_validate(ds, n_repeats=args.repeats)
    per_fold.to_csv(RESULTS / f"exp1_{args.dataset}_per_fold.csv", index=False)

    summary = per_fold.groupby("model").agg(["mean", "std"]).round(4)
    summary.to_csv(RESULTS / f"exp1_{args.dataset}_summary.csv")
    print(summary[("roc_auc", "mean")].sort_values(ascending=False))

    stats_out = significance(per_fold, len(ds.y))
    (RESULTS / f"exp1_{args.dataset}_significance.json").write_text(
        json.dumps(stats_out, indent=2)
    )
    print(json.dumps(stats_out, indent=2))

    if args.dataset == "bank":
        print("Chronological hold-out...")
        chronological(ds).to_csv(RESULTS / "exp1_bank_temporal.csv", index=False)


if __name__ == "__main__":
    main()
