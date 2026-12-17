"""The seven learners of Section III.D.

Hyperparameters are fixed in advance and identical in every fold, which
keeps the comparison fair at the cost of possibly understating the best
achievable accuracy for each family.  All runs use SEED.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42


def _one_hot(categorical, numeric, scale: bool):
    """One-hot for categoricals; standardise numerics for LR / MLP / FT."""
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:          # scikit-learn < 1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer(
        [
            ("cat", ohe, categorical),
            ("num", StandardScaler() if scale else "passthrough", numeric),
        ]
    )


def build_models(categorical, numeric) -> dict:
    """Return {name: estimator}. Optional dependencies are skipped if absent."""
    models: dict[str, object] = {
        "LR": Pipeline([
            ("prep", _one_hot(categorical, numeric, scale=True)),
            # scikit-learn applies L2 by default; naming it explicitly is deprecated in >=1.8
            ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
        ]),
        "RF": Pipeline([
            ("prep", _one_hot(categorical, numeric, scale=False)),
            ("clf", RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1)),
        ]),
        "MLP": Pipeline([
            ("prep", _one_hot(categorical, numeric, scale=True)),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                  max_iter=500, random_state=SEED)),
        ]),
    }

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = Pipeline([
            ("prep", _one_hot(categorical, numeric, scale=False)),
            ("clf", XGBClassifier(n_estimators=400, learning_rate=0.05,
                                  eval_metric="logloss", random_state=SEED,
                                  n_jobs=-1, tree_method="hist")),
        ])
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = Pipeline([
            ("prep", _one_hot(categorical, numeric, scale=False)),
            ("clf", LGBMClassifier(n_estimators=400, learning_rate=0.05,
                                   random_state=SEED, n_jobs=-1, verbose=-1)),
        ])
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier
        # CatBoost handles categorical features natively -- no one-hot step.
        models["CatBoost"] = CatBoostClassifier(
            iterations=600, depth=6, random_seed=SEED, verbose=0,
            cat_features=list(categorical),
        )
    except ImportError:
        pass

    try:
        from haso.ft_transformer import FTTransformerClassifier
        models["FT-Transformer"] = Pipeline([
            ("prep", _one_hot(categorical, numeric, scale=True)),
            ("clf", FTTransformerClassifier(random_state=SEED)),
        ])
    except Exception:
        pass

    return models
