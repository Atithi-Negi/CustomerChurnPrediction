"""Loading, validation and splitting."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


class ValidationError(ValueError):
    """Raised when customer records do not match the expected schema."""


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the ten model inputs and return them with canonical order and types.

    Used for training, for single predictions and for batch files, so all three
    paths share exactly the same preprocessing. Extra columns are ignored.
    """
    missing = [c for c in C.FEATURES if c not in df.columns]
    if missing:
        raise ValidationError(f"Missing column(s): {', '.join(missing)}")
    if df.empty:
        raise ValidationError("No customer records found.")

    out = pd.DataFrame(index=df.index)
    problems = []
    for col, (low, high) in C.NUMERIC_RANGES.items():
        # Rounding matters for Total Spend: only some records carry decimals, so the number
        # format itself would otherwise become a signal the model could exploit.
        values = pd.to_numeric(df[col], errors="coerce").astype(float).round()
        bad = int((~values.between(low, high)).sum())
        if bad:
            problems.append(f"{col}: {bad} value(s) missing, non-numeric or outside {low}-{high}")
        out[col] = values
    for col, levels in C.CATEGORIES.items():
        text = df[col].astype("string").str.strip().str.title()
        valid = text.isin(levels).fillna(False).astype(bool)
        bad = int((~valid).sum())
        if bad:
            problems.append(f"{col}: {bad} value(s) not in {', '.join(levels)}")
        out[col] = pd.Categorical(text.where(valid).astype(object), categories=levels)
    if problems:
        raise ValidationError("; ".join(problems))
    return out[C.FEATURES].astype({c: "int64" for c in C.NUMERIC})


def load_raw() -> pd.DataFrame:
    """Load the raw dataset, drop CustomerID and validate every column."""
    raw = pd.read_csv(C.RAW).drop(columns=C.ID_COLUMN)
    if not raw[C.TARGET].isin([0, 1]).all():
        raise ValidationError("Churn must contain only 0 and 1")
    return clean_features(raw).assign(**{C.TARGET: raw[C.TARGET].astype("int64")})


def load_processed() -> pd.DataFrame:
    if not C.PROCESSED.exists():
        raise FileNotFoundError("Run scripts/1_prepare_data.py first.")
    df = pd.read_csv(C.PROCESSED)
    return clean_features(df).assign(**{C.TARGET: df[C.TARGET]})


def split_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random 80/20 split that keeps the churn rate the same in both parts."""
    dev, holdout = train_test_split(
        df, test_size=C.HOLDOUT_SIZE, stratify=df[C.TARGET], random_state=C.SEED
    )
    return dev.reset_index(drop=True), holdout.reset_index(drop=True)
