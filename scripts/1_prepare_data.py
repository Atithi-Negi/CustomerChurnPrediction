"""Step 1: validate the raw dataset and write the analysis table used by Power BI and the models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import config as C
from churn.data import load_raw


def main() -> None:
    df = load_raw()
    C.PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED, index=False)

    print(f"Wrote {len(df):,} customers to {C.PROCESSED.relative_to(C.ROOT)}")
    print(f"Churn rate: {df[C.TARGET].mean():.1%}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Identical customer profiles after rounding spend: {int(df.duplicated().sum())}")


if __name__ == "__main__":
    main()
