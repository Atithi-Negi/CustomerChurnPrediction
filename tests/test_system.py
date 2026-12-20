import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import config as C
from churn.data import (
    ValidationError,
    clean_features,
    load_processed,
    split_holdout,
)
from churn.evaluate import pick_threshold, scores, select_winner
from churn.predict import ChurnPredictor

SAFE = {"Age": 35, "Tenure": 36, "Usage Frequency": 20, "Support Calls": 0, "Payment Delay": 3, "Total Spend": 800,
        "Last Interaction": 5, "Gender": "Male", "Subscription Type": "Premium", "Contract Length": "Annual"}
RISKY = SAFE | {"Age": 58, "Support Calls": 9, "Payment Delay": 28, "Total Spend": 200, "Contract Length": "Monthly", "Gender": "Female"}


@pytest.fixture(scope="session")
def predictor():
    return ChurnPredictor()


@pytest.fixture(scope="session")
def holdout():
    return split_holdout(load_processed())[1]


def test_identifier_and_target_are_not_features():
    assert not {C.ID_COLUMN, C.TARGET} & set(C.FEATURES)
    assert len(C.FEATURES) == 10


def test_processed_data_has_no_customer_id_and_expected_size():
    df = pd.read_csv(C.PROCESSED)
    assert set(df.columns) == {*C.FEATURES, C.TARGET}
    assert len(df) == 505_206
    assert df.notna().all().all()


def test_spend_is_rounded_to_whole_numbers():
    assert clean_features(pd.DataFrame([SAFE | {"Total Spend": 517.6}]))["Total Spend"].iloc[0] == 518


@pytest.mark.parametrize("change", [{"Age": 17}, {"Support Calls": "many"}, {"Gender": "X"}, {"Total Spend": None}])
def test_invalid_values_are_rejected(change):
    with pytest.raises(ValidationError, match=next(iter(change))):
        clean_features(pd.DataFrame([SAFE | change]))


def test_missing_column_is_named_in_the_error():
    with pytest.raises(ValidationError, match="Tenure"):
        clean_features(pd.DataFrame([SAFE]).drop(columns="Tenure"))


def test_split_is_80_20_and_keeps_the_churn_rate(holdout):
    df = load_processed()
    assert len(holdout) == pytest.approx(0.2 * len(df), abs=1)
    assert holdout[C.TARGET].mean() == pytest.approx(df[C.TARGET].mean(), abs=1e-4)


def test_selection_rule_prefers_auc_then_f1():
    cv = pd.DataFrame({"cv_auc_mean": [0.90, 0.95, 0.9499], "cv_auc_std": [0.001] * 3,
                       "cv_f1": [0.99, 0.70, 0.75], "predict_ms_per_1000": [1, 1, 1]}, index=["A", "B", "C"])
    assert select_winner(cv)[0] == "C"
    cv.loc["C", "cv_auc_mean"] = 0.94
    assert select_winner(cv)[0] == "B"


def test_threshold_counts_churners_and_non_churners_equally():
    y = [1] * 9 + [0] * 2
    p = [0.9] * 8 + [0.5] + [0.6, 0.1]
    assert 0.6 < pick_threshold(y, p) <= 0.9


def test_risk_levels_hold_up_on_unseen_customers(predictor, holdout):
    out = predictor.predict(holdout)
    assert (out["Risk Level"].eq("Low") == out["Prediction"].eq("No churn")).all()
    rate = holdout[C.TARGET].groupby(out["Risk Level"]).mean()
    assert rate["Low"] < rate["Medium"] < rate["High"]
    for level, expected in predictor.churn_rate_by_risk.items():
        assert rate[level] == pytest.approx(expected, abs=0.02), level


def test_risky_customer_scores_higher_than_safe_customer(predictor):
    out = predictor.predict(pd.DataFrame([SAFE, RISKY]))
    assert out["Prediction"].tolist() == ["No churn", "Churn"]
    assert out["Churn Probability"].between(0, 1).all()


def test_single_and_batch_predictions_agree(predictor, holdout):
    batch = holdout.head(20)
    together = predictor.predict(batch)["Churn Probability"].to_numpy()
    alone = [predictor.predict(batch.iloc[[i]])["Churn Probability"].iloc[0] for i in range(len(batch))]
    np.testing.assert_allclose(together, alone, atol=1e-6)


def test_saved_model_reproduces_reported_holdout_metrics(predictor, holdout):
    reported = pd.read_csv(C.REPORTS_DIR / "model_metrics.csv", index_col="Model").loc[predictor.name]
    p = predictor.predict(holdout)["Churn Probability"]
    for metric, value in scores(holdout[C.TARGET], p, predictor.threshold).items():
        assert value == pytest.approx(reported[metric], abs=1e-5), metric


def test_explanation_covers_every_feature(predictor):
    out = predictor.explain(pd.DataFrame([RISKY]))
    assert set(out["Detail"]) == set(C.FEATURES)
    assert out["Impact"].abs().is_monotonic_decreasing
    assert predictor.suggest(out)


def test_app_predicts_from_the_form():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any("churn" in m.value.lower() for m in app.markdown)
