"""Metrics, threshold choice and the model selection rule."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config as C


def scores(y, p, threshold: float) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "Specificity": recall_score(y, pred, pos_label=0, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC AUC": roc_auc_score(y, p),
        "PR AUC": average_precision_score(y, p),
        "Brier Score": brier_score_loss(y, p),
    }


def pick_threshold(y, p) -> float:
    """Cut-off that maximises balanced accuracy, so churners and non-churners count equally."""
    y, p = np.asarray(y), np.asarray(p)
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    balanced = [((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) / 2 for t in grid]
    return float(grid[int(np.argmax(balanced))])


def risk_level(p, threshold: float) -> np.ndarray:
    """Low: predicted to stay. Medium: predicted to churn. High: predicted to churn with a score of 90% or more."""
    p = np.asarray(p)
    return np.select([p < threshold, p < C.HIGH_RISK], ["Low", "Medium"], "High")


def churn_rate_by_risk(y, p, threshold: float) -> dict:
    """Share of customers in each risk level who actually churned."""
    return pd.Series(np.asarray(y)).groupby(risk_level(p, threshold)).mean().to_dict()


def select_winner(cv: pd.DataFrame) -> tuple[str, str]:
    """Rule fixed before training: best mean ROC AUC; ties go to the better F1, then speed."""
    best = cv["cv_auc_mean"].idxmax()
    cutoff = cv.loc[best, "cv_auc_mean"] - cv.loc[best, "cv_auc_std"]
    tied = cv[cv["cv_auc_mean"] >= cutoff]
    if len(tied) == 1:
        return best, f"{best} had the highest cross-validated ROC AUC by more than one standard deviation."
    ranked = tied.assign(f1=tied["cv_f1"].round(4)).sort_values(["f1", "predict_ms_per_1000"], ascending=[False, True])
    winner = ranked.index[0]
    return winner, (f"{', '.join(tied.index)} were within one standard deviation on ROC AUC, so the choice went to "
                    f"the best cross-validated F1 (then prediction speed): {winner}.")
