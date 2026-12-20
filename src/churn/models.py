"""The three gradient-boosting models behind one common interface."""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from . import config as C

MODEL_NAMES = ["CatBoost", "XGBoost", "LightGBM"]


def build(name: str, params: dict | None = None):
    """Create a model. All three handle the categorical columns natively."""
    params = dict(params or {})
    if name == "CatBoost":
        return CatBoostClassifier(
            cat_features=C.CATEGORICAL, random_seed=C.SEED, verbose=False,
            allow_writing_files=False, **params,
        )
    if name == "XGBoost":
        return XGBClassifier(
            enable_categorical=True, tree_method="hist", eval_metric="logloss",
            random_state=C.SEED, n_jobs=-1, **params,
        )
    if name == "LightGBM":
        return LGBMClassifier(random_state=C.SEED, n_jobs=-1, verbose=-1, subsample_freq=1, **params)
    raise ValueError(f"Unknown model: {name}")


def to_input(name: str, X: pd.DataFrame) -> pd.DataFrame:
    """CatBoost wants plain strings; the other two use the pandas category type."""
    X = X[C.FEATURES]
    return X.astype({c: str for c in C.CATEGORICAL}) if name == "CatBoost" else X


def fit(name: str, params: dict, X: pd.DataFrame, y: pd.Series):
    return build(name, params).fit(to_input(name, X), y)


def churn_probability(name: str, model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(to_input(name, X))[:, 1].astype(float)


def search_space(name: str, trial) -> dict:
    """Equivalent search ranges, expressed in each library's own parameter names."""
    trees = trial.suggest_int("trees", 150, 500, step=50)
    rate = trial.suggest_float("learning_rate", 0.03, 0.20, log=True)
    depth = trial.suggest_int("depth", 4, 8)
    l2 = trial.suggest_float("l2", 0.5, 20.0, log=True)
    if name == "CatBoost":
        return {"iterations": trees, "learning_rate": rate, "depth": depth, "l2_leaf_reg": l2}
    row = trial.suggest_float("subsample", 0.6, 1.0)
    col = trial.suggest_float("colsample", 0.6, 1.0)
    shared = {"n_estimators": trees, "learning_rate": rate, "max_depth": depth,
              "reg_lambda": l2, "subsample": row, "colsample_bytree": col}
    if name == "LightGBM":
        shared["num_leaves"] = 2 ** depth - 1
    return shared
