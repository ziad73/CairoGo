"""Shared CairoGo data repairs.

These helpers are used by ``team_analysis.ipynb`` and by ``predict.py`` so the
Task 1 repairs cannot drift between the audit and the deployed scorer.

The module has no side effects and does not read the pack CSVs at import time.
"""
from __future__ import annotations

import pandas as pd

# The recent period switched distance_km from kilometres to miles.
MILES_TO_KM = 1.609344
SHIFT_START = pd.Timestamp("2026-08-27")

TARGET = "request_failed"

# Columns recorded only after the request (see data_dictionary.md).
LEAKY_COLUMNS = [
    "actual_trip_time_min",
    "cancel_reason",
    "fare_final",
    "support_ticket_flag",
]

# Columns known when the request is made. ``trip_id`` is an identifier, not a
# model feature, but it is still a request-time column.
REQUEST_TIME_COLUMNS = [
    "trip_id",
    "customer_id",
    "driver_id",
    "request_ts",
    "pickup_zone",
    "dropoff_zone",
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "weather",
    "payment_method",
    "service_level",
]

# Legacy names present in pack v02. The full mapping is built from zones.csv
# during the audit; this small table is enough for predict.py, which may not
# read the pack CSVs.
LEGACY_ZONE_MAP = {
    "Badr City": "Badr City District",
    "Dokki": "Dokki District",
    "Qalyub": "Qalyub District",
}


def build_zone_map(zones: pd.DataFrame) -> dict[str, str]:
    """Return a mapping from every accepted zone name to its canonical name."""
    mapping = dict(
        zip(
            zones["legacy_name"].astype(str),
            zones["zone_name"].astype(str),
        )
    )
    mapping.update(
        dict(
            zip(
                zones["zone_name"].astype(str),
                zones["zone_name"].astype(str),
            )
        )
    )
    return mapping


def fix_zone_columns(
    df: pd.DataFrame,
    zones: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add canonical ``pickup_zone_fixed`` and ``dropoff_zone_fixed`` columns.

    When ``zones`` is provided, the full ``zones.csv`` mapping is used. When it
    is omitted (as in ``predict.py``), the small legacy map is used and unknown
    names are kept unchanged.
    """
    df = df.copy()
    mapping = dict(LEGACY_ZONE_MAP)
    if zones is not None:
        mapping.update(build_zone_map(zones))

    df["pickup_zone_fixed"] = df["pickup_zone"].map(mapping).fillna(df["pickup_zone"])
    df["dropoff_zone_fixed"] = df["dropoff_zone"].map(mapping).fillna(df["dropoff_zone"])
    return df


def add_zone_features(df: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """Repair zone names and join the zone attributes used by later tasks."""
    df = fix_zone_columns(df, zones)
    zone_cols = [c for c in ("zone_name", "zone_type", "has_metro") if c in zones.columns]
    zone_lookup = zones[zone_cols].rename(columns={"zone_name": "pickup_zone_name"})
    return df.merge(
        zone_lookup,
        left_on="pickup_zone_fixed",
        right_on="pickup_zone_name",
        how="left",
        validate="many_to_one",
    )


def fix_distance_units(
    df: pd.DataFrame,
    date_col: str = "request_ts",
    start: pd.Timestamp = SHIFT_START,
) -> pd.DataFrame:
    """Convert ``distance_km`` from miles to kilometres from ``start`` onward."""
    df = df.copy()
    if "distance_km" not in df.columns:
        raise KeyError("distance_km column is required")
    if date_col not in df.columns:
        raise KeyError(f"{date_col} column is required")

    timestamps = pd.to_datetime(df[date_col])
    mask = timestamps >= start
    df.loc[mask, "distance_km"] = df.loc[mask, "distance_km"] * MILES_TO_KM
    return df
