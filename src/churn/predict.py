"""Prediction service shared by the app and the tests."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import shap

from . import config as C
from . import models
from .data import ValidationError, clean_features
from .evaluate import risk_level

# Suggested action when a detail is both actionable and pushing this customer towards churn.
ACTIONS = {
    "Support Calls": "Have a senior agent review and close the customer's open support issues.",
    "Payment Delay": "Offer a payment reminder, autopay or a short payment plan.",
    "Contract Length": "Offer an incentive to move to a quarterly or annual contract.",
    "Total Spend": "Offer a bundle or loyalty benefit that matches how the customer uses the service.",
    "Last Interaction": "Schedule a personal check-in; the customer has been quiet for a while.",
    "Usage Frequency": "Share onboarding help or feature tips to increase usage.",
}


class ChurnPredictor:
    """Loads the selected model and scores customers."""

    def __init__(self, models_dir=C.MODELS_DIR):
        meta_path = models_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError("No trained model found. Run scripts/2_train.py first.")
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.name = self.metadata["selected_model"]
        self.threshold = self.metadata["models"][self.name]["threshold"]
        self.churn_rate_by_risk = self.metadata["models"][self.name]["churn_rate_by_risk"]
        self.model = joblib.load(models_dir / f"{self.name.lower()}.joblib")
        self._explainer = None

    def predict(self, customers: pd.DataFrame) -> pd.DataFrame:
        """Return churn probability, prediction and risk level for each customer."""
        X = clean_features(customers)
        p = models.churn_probability(self.name, self.model, X)
        return pd.DataFrame({
            "Churn Probability": p,
            "Prediction": np.where(p >= self.threshold, "Churn", "No churn"),
            "Risk Level": risk_level(p, self.threshold),
        }, index=customers.index)

    def explain(self, customer: pd.DataFrame) -> pd.DataFrame:
        """SHAP contributions for one customer: positive values push towards churn."""
        X = clean_features(customer)
        if len(X) != 1:
            raise ValidationError("Explanations are available for one customer at a time.")
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.model)
        values = self._explainer.shap_values(models.to_input(self.name, X))
        values = np.asarray(values[1] if isinstance(values, list) else values)
        values = values[..., 1] if values.ndim == 3 else values
        out = pd.DataFrame({"Detail": C.FEATURES, "Value": [X.iloc[0][c] for c in C.FEATURES],
                            "Impact": values.reshape(-1).astype(float)})
        return out.sort_values("Impact", key=np.abs, ascending=False, ignore_index=True)

    @staticmethod
    def suggest(explanation: pd.DataFrame, limit: int = 3) -> list[str]:
        raising = explanation[(explanation["Impact"] > 0.1) & explanation["Detail"].isin(ACTIONS)]
        return [ACTIONS[d] for d in raising["Detail"].head(limit)]
