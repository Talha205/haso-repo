"""Dataset loading and preprocessing (Section III.C of the paper).

Bank  : UCI Bank Marketing, 'bank-additional-full.csv' -- 41,188 contacts,
        4,640 positives (11.3%), chronological May 2008 - Nov 2010.
Telco : IBM Telco customer churn sample -- 7,043 customers, 1,869 churners
        (26.5%), cross-sectional.

Neither file is redistributed here; see README.md for download links.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Dataset:
    X: pd.DataFrame
    y: np.ndarray
    categorical: list[str]
    numeric: list[str]
    groups: np.ndarray | None = None
    name: str = ""

    def __post_init__(self) -> None:
        assert len(self.X) == len(self.y), "X and y length mismatch"

    def summary(self) -> str:
        return (
            f"{self.name}: n={len(self.y)}, positives={int(self.y.sum())} "
            f"({100 * self.y.mean():.1f}%), "
            f"{len(self.categorical)} categorical / {len(self.numeric)} numeric"
        )


def load_bank(path: str | Path | None = None) -> Dataset:
    """Load Bank, preserving the file's chronological row order.

    Preprocessing, exactly as described in Section III.C:
      * ``duration`` is dropped -- it is only known once the call has ended
        and leaks the outcome (the dataset documentation advises this).
      * ``pdays == 999`` is a placeholder for 'not previously contacted';
        it is replaced by a binary flag and removed as a numeric feature.
    """
    path = Path(path) if path else DATA_DIR / "bank-additional-full.csv"
    df = pd.read_csv(path, sep=";")
    assert len(df) == 41188, f"expected 41,188 rows, found {len(df)}"

    y = (df.pop("y").str.strip().str.lower() == "yes").to_numpy().astype(int)
    df = df.drop(columns=["duration"])
    df["previously_contacted"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns=["pdays"])

    # Age bands used for the group-conditional audit (Section IV.C)
    groups = pd.cut(
        df["age"], bins=[-np.inf, 29, 59, np.inf], labels=["<30", "30-59", "60+"]
    ).astype(str).to_numpy()

    categorical = [c for c in df.columns if not is_numeric_dtype(df[c])]
    numeric = [c for c in df.columns if c not in categorical]
    return Dataset(df, y, categorical, numeric, groups, "Bank")


def load_telco(path: str | Path | None = None) -> Dataset:
    """Load Telco.

      * ``customerID`` is dropped.
      * The 11 blank ``TotalCharges`` values, all for zero-tenure customers,
        are set to 0.
    """
    path = Path(path) if path else DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    df = pd.read_csv(path)
    assert len(df) == 7043, f"expected 7,043 rows, found {len(df)}"

    y = (df.pop("Churn").str.strip().str.lower() == "yes").to_numpy().astype(int)
    df = df.drop(columns=[c for c in ("customerID",) if c in df.columns])

    tc = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blank = int(tc.isna().sum())
    assert n_blank == 11, f"expected 11 blank TotalCharges, found {n_blank}"
    assert (df.loc[tc.isna(), "tenure"] == 0).all(), "blanks are not all zero-tenure"
    df["TotalCharges"] = tc.fillna(0.0)

    groups = np.where(df["SeniorCitizen"] == 1, "senior", "non-senior")

    # SeniorCitizen is a 0/1 indicator and is treated as categorical, giving
    # the 16 categorical / 3 numeric split reported in Table I.
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    categorical = [c for c in df.columns if not is_numeric_dtype(df[c])]
    numeric = [c for c in df.columns if c not in categorical]
    return Dataset(df, y, categorical, numeric, groups, "Telco")
