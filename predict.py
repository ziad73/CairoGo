"""CairoGo request-failure predictor (skeleton).

Contract (PREDICT_CONTRACT.md):
    python predict.py --input in.csv --output out.csv

`in.csv` has the columns of holdout_inputs.csv.
`out.csv` must be exactly: trip_id,p_fail (one row per input row).

TODO (Task 8):
  - load the saved model from models/ (do not read the pack CSVs);
  - apply the zone-name and unit repairs found in the audit;
  - handle unseen customers/drivers, unseen categories and missing values;
  - return a finite probability in [0, 1] for every row.
"""
from __future__ import annotations

import argparse

import pandas as pd


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with columns trip_id and p_fail."""
    raise NotImplementedError("TODO: implement Task 8 prediction")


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
