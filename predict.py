"""CairoGo request-failure predictor (Task 8).

Contract (PREDICT_CONTRACT.md):
    python predict.py --input in.csv --output out.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np

import pandas as pd

from features import build_features

# predict how likely the request will fail
ROOT = Path(__file__).resolve().parent
def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with columns trip_id and p_fail."""
    X = build_features(df)
    model = joblib.load(ROOT / "models" / "cairogo_model.joblib")["model"]
    p = np.clip(model.predict_proba(X)[:,1], 0.0, 1.0)
    return pd.DataFrame({
        "trip_id": df["trip_id"].values,
        "p_fail": p
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="CairoGo request-failure predictor")
    parser.add_argument("--input", required=True, help="CSV with holdout_inputs columns")
    parser.add_argument("--output", required=True, help="destination CSV: trip_id,p_fail")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    out = predict(df)
    out.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
