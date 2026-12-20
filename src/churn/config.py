"""Single source of truth for paths, schema and modelling constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "customer_churn_data.csv"
PROCESSED = ROOT / "data" / "processed" / "customers.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "Churn"
ID_COLUMN = "CustomerID"   # identifier only; dropped on load

# Valid ranges observed in the data. Inputs outside them would be extrapolation.
NUMERIC_RANGES = {
    "Age": (18, 65),
    "Tenure": (1, 60),
    "Usage Frequency": (1, 30),
    "Support Calls": (0, 10),
    "Payment Delay": (0, 30),
    "Total Spend": (100, 1000),
    "Last Interaction": (1, 30),
}
CATEGORIES = {
    "Gender": ["Female", "Male"],
    "Subscription Type": ["Basic", "Standard", "Premium"],
    "Contract Length": ["Monthly", "Quarterly", "Annual"],
}
NUMERIC = list(NUMERIC_RANGES)
CATEGORICAL = list(CATEGORIES)
FEATURES = NUMERIC + CATEGORICAL

SEED = 2024
HOLDOUT_SIZE = 0.20
N_FOLDS = 5
HIGH_RISK = 0.90           # scores from here up are high risk
