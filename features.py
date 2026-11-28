from __future__ import annotations
from pathlib import Path
import pandas as pd
from prep import LEAKY_COLUMNS, TARGET, fix_distance_units, fix_zone_columns

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

EXPECTED_FEATURES = [
    "customer_id", "driver_id", "pickup_zone", "dropoff_zone",
    "distance_km", "surge_multiplier", "est_fare", "eta_estimate_min",
    "weather", "payment_method", "service_level",
    "pickup_zone_fixed", "dropoff_zone_fixed",
    "pickup_zone_name", "zone_type", "has_metro",
    "rating_avg", "experience_months",
    "request_hour", "request_dayofweek",
]

# Columns that ride the model's numeric lane (median imputer).
NUMERIC_FEATURES = [
    "customer_id", "driver_id", "distance_km", "surge_multiplier",
    "est_fare", "eta_estimate_min", "has_metro", "rating_avg",
    "experience_months", "request_hour", "request_dayofweek",
]
def load_lookups() -> tuple[pd.DataFrame,pd.DataFrame]:
    zones = pd.read_csv(MODELS / "zone_lookup.csv")
    drivers = pd.read_csv(MODELS / "driver_lookup.csv")

    return zones, drivers

# Turning the raw request rows into the 20 model features
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["request_ts"] = pd.to_datetime(out["request_ts"], errors="coerce")
    out = fix_distance_units(out)

    zones, drivers = load_lookups()
    out = fix_zone_columns(out, zones=zones)
    zone_lookup = zones[["zone_name", "zone_type", "has_metro"]].rename(
        columns={"zone_name": "pickup_zone_name"}
    )

    # Request * <---> 1 Zone lookup
    out = out.merge(
        zone_lookup,
        left_on="pickup_zone_fixed",
        right_on="pickup_zone_name",
        how="left",
        validate="many_to_one"
    )
    # Request * <---> 1 driver lookup
    # matching column name is "driver_id"
    out = out.merge(
        drivers[["driver_id", "rating_avg", "experience_months"]],
        on="driver_id",
        how="left",
        validate="many_to_one"
    )

    ts = out["request_ts"]

    out["request_hour"] = ts.dt.hour.fillna(-1).astype(int)
    out["request_dayofweek"] = ts.dt.dayofweek.fillna(-1).astype(int)

    # Drop forbidden columns for the prediction (Union of the leakage and target columns)
    forbidden = set(LEAKY_COLUMNS) | {TARGET, "trip_id", "request_ts"}

    out = out[[c for c in out.columns if c not in forbidden]]

    out = out.reindex(columns=EXPECTED_FEATURES)

    # Garbage in a numeric column must become "missing",instead of crashing the model's median imputer.
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out