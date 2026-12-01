import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from m2_pipeline import prepare_features_df, recall_at_top_frac, time_split

PACK = Path("data/CairoGo_pack_v02")
RESULTS = Path("results.json")
N_RESAMPLES = 200
SEED = 42

# Splits the data as M2; first 80% -> Training, last 20% -> Validation
# and calculates failure probabilities for validation data.
def load_validation():
    trips = pd.read_csv(PACK / "trips.csv", parse_dates=["request_ts"])
    zones = pd.read_csv(PACK / "zones.csv")
    drivers = pd.read_csv(PACK / "drivers.csv")

    # No need for training data
    _, val = time_split(trips)
    # Features needed
    X = prepare_features_df(val, zones, drivers)
    # target result
    y = val["request_failed"].astype(int).to_numpy()

    model = joblib.load(Path("models/cairogo_model.joblib"))["model"]

    # Taking probability of class 1 (failure)
    p = np.clip(model.predict_proba(X)[:,1], 0.0, 1.0)
    return  X,y,p


def calibration_block(y: np.ndarray, p: np.ndarray) -> dict:
    # Isotonic corrector: fit on the FIRST half of validation, score on the SECOND.
    mid = len(y) // 2

    # Fit the Isotonic Regression the relationship between the prob of model and actual labels
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(p[:mid], y[:mid])

    # Predict the probabilities of the second half of the training data after the calibrator
    p_cal = calibrator.predict(p[mid:])

    # BS = 1/N Sum(predicted - actual)^2
    brier_before = brier_score_loss(y[mid:], p[mid:])
    brier_after = brier_score_loss(y[mid:], p_cal)

    return {"method": "isotonic",
            "split": "first_half_fit_second_half_score",
            "brier_before": float(brier_before),
            "brier_after": float(brier_after)}


def uncertainty_block(y: np.ndarray, p: np.ndarray) -> dict:
    # 95% bootstrap interval for Recall@15.
    point = recall_at_top_frac(y, p)

    # To fix the random numbers generated every time
    rng = np.random.default_rng(SEED)
    n = len(y)

    scores = []
    for _ in range(N_RESAMPLES):
        # Generate new bootstrap sample and calculate the Recall@15 for it
        idx = rng.integers(0, n, n)
        score = recall_at_top_frac(y[idx], p[idx])
        scores.append(score)

    # Calculate the Confidence Interval 95%
    lo, hi = np.nanpercentile(scores, [2.5, 97.5])

    return {"metric": "recall_at_15", "point": float(point),
            "ci_low": float(lo), "ci_high": float(hi),
            "method": "bootstrap", "n_resamples": N_RESAMPLES}


def error_by_group_block(X: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict:
    # Share of each zone type's failures missed (outside the top 15%).
    # same n_top formula as recall_at_top_frac:
    n_top = max(1, int(np.ceil(len(y) * 0.15)))

    top = np.zeros(len(y), dtype=bool)

    # Arranging the prob descendingly and choose the n_top predictions of them.
    top[np.argsort(-p)[:n_top]] = True

    # Array of failed results
    failed = (y == 1)

    zone_type = X["zone_type"].fillna("unknown").astype(str)
    all_types = sorted(pd.read_csv(PACK / "zones.csv")["zone_type"].unique())

    miss = {}
    for z in all_types:
        # Detect the actual Failures in the current group
        m = failed & (zone_type == z)
        # m & ~top -> actual failed and not chosen 'Missed failure'
        # Miss Rate = Missed failure / Total failures
        miss[z] = float((m & ~top).sum() / m.sum()) if m.sum() else 0.0

    return {"group": "pickup_zone_type", "miss_rate": miss,
            "worst_group": max(miss, key=miss.get)}



def main() -> None:
    X, y, p = load_validation()
    blocks = {
        "calibration": calibration_block(y, p),
        "uncertainty": uncertainty_block(y, p),
        "error_by_group": error_by_group_block(X, y, p),
    }

    with open(RESULTS, encoding="utf-8") as f:
        R = json.load(f)
    R["decision"].update(blocks)
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)
    for k, v in blocks.items():
        print(k, "->", v)


if __name__ == "__main__":
    main()
