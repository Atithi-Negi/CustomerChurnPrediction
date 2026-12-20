"""Step 2: tune, cross-validate and select the model. The holdout is never opened here."""
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from churn import config as C
from churn import models
from churn.data import load_processed, split_holdout
from churn.evaluate import churn_rate_by_risk, pick_threshold, scores, select_winner

TRIALS = 20
TUNING_ROWS = 120_000


def tune(name: str, dev: pd.DataFrame) -> dict:
    """Same rows, same split and same number of trials for every model."""
    sample, _ = train_test_split(dev, train_size=TUNING_ROWS, stratify=dev[C.TARGET], random_state=C.SEED)
    fit_part, val_part = train_test_split(sample, test_size=0.25, stratify=sample[C.TARGET], random_state=C.SEED)

    def objective(trial):
        params = models.search_space(name, trial)
        trial.set_user_attr("params", params)
        model = models.fit(name, params, fit_part, fit_part[C.TARGET])
        return roc_auc_score(val_part[C.TARGET], models.churn_probability(name, model, val_part))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    study.optimize(objective, n_trials=TRIALS)
    return study.best_trial.user_attrs["params"]


def cross_validate(name: str, params: dict, dev: pd.DataFrame):
    oof, fold_auc = np.zeros(len(dev)), []
    folds = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for train_idx, val_idx in folds.split(dev, dev[C.TARGET]):
        train, val = dev.iloc[train_idx], dev.iloc[val_idx]
        model = models.fit(name, params, train, train[C.TARGET])
        oof[val_idx] = models.churn_probability(name, model, val)
        fold_auc.append(roc_auc_score(val[C.TARGET], oof[val_idx]))
    return oof, fold_auc


def main() -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    C.MODELS_DIR.mkdir(exist_ok=True)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    dev, _ = split_holdout(load_processed())
    rows, settings = {}, {}

    for name in models.MODEL_NAMES:
        start = time.perf_counter()
        params = tune(name, dev)
        tune_s = time.perf_counter() - start
        oof, fold_auc = cross_validate(name, params, dev)
        threshold = pick_threshold(dev[C.TARGET], oof)
        result = scores(dev[C.TARGET], oof, threshold)

        start = time.perf_counter()
        final = models.fit(name, params, dev, dev[C.TARGET])
        train_s = time.perf_counter() - start
        sample = dev.head(50_000)
        timings = []
        for _ in range(5):
            start = time.perf_counter()
            models.churn_probability(name, final, sample)
            timings.append(time.perf_counter() - start)

        joblib.dump(final, C.MODELS_DIR / f"{name.lower()}.joblib", compress=3)
        settings[name] = {"params": params, "threshold": threshold, "churn_rate_by_risk": churn_rate_by_risk(dev[C.TARGET], oof, threshold)}
        rows[name] = {
            "cv_auc_mean": float(np.mean(fold_auc)), "cv_auc_std": float(np.std(fold_auc, ddof=1)),
            "cv_f1": result["F1"], "cv_accuracy": result["Accuracy"],
            "threshold": threshold, "tuning_seconds": tune_s, "training_seconds": train_s,
            "predict_ms_per_1000": float(np.median(timings)) * 1000 / (len(sample) / 1000),
        }
        print(name, json.dumps({k: round(v, 5) for k, v in rows[name].items()}), flush=True)

    cv = pd.DataFrame(rows).T.rename_axis("Model")
    winner, reason = select_winner(cv)
    cv.to_csv(C.REPORTS_DIR / "cross_validation.csv", float_format="%.6f")
    metadata = {
        "selected_model": winner, "selection_reason": reason, "features": C.FEATURES,
        "models": settings, "seed": C.SEED, "development_rows": len(dev),
        "versions": {p: version(p) for p in ("catboost", "xgboost", "lightgbm", "scikit-learn", "pandas")},
    }
    (C.MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(reason)


if __name__ == "__main__":
    main()
