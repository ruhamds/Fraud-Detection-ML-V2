"""
time_features.py — Derive temporal fraud signals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_datetime_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    for col in columns:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            raise TypeError(
                f"Column '{col}' is not datetime-typed (got {df[col].dtype}). "
                f"Check that load.py's parse_dates was applied."
            )


def add_time_since_signup(df: pd.DataFrame, log_transform: bool = False) -> pd.DataFrame:
    """Compute elapsed time between signup and purchase, in hours.

    log_transform defaults to False: this is the dominant feature in the
    e-commerce dataset so any transform to it should be an explicit caller
    decision, not a silent default.
    """
    _validate_datetime_columns(df, ["signup_time", "purchase_time"])

    df = df.copy()
    df["time_since_signup_hours"] = (
        (df["purchase_time"] - df["signup_time"]).dt.total_seconds() / 3600
    )

    if log_transform:
        df["log_time_since_signup"] = np.log1p(df["time_since_signup_hours"])

    return df


def add_calendar_features(df: pd.DataFrame, cyclical: bool = True) -> pd.DataFrame:
    """Add hour_of_day (0-23) and day_of_week (0=Monday..6=Sunday).

    Named add_calendar_features (not add_hour_and_weekday) so month, weekend,
    or holiday flags can be added later without changing the API.

    cyclical=True by default: raw integers treat hour 23 and hour 0 as
    maximally distant, though harmless for tree models — so defaulting it on costs nothing.
    """
    _validate_datetime_columns(df, ["purchase_time"])

    df = df.copy()
    df["hour_of_day"] = df["purchase_time"].dt.hour
    df["day_of_week"] = df["purchase_time"].dt.dayofweek  # 0=Monday

    if cyclical:
        df["hour_of_day_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
        df["hour_of_day_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df


def add_time_features(
    df: pd.DataFrame, cyclical: bool = True, log_transform: bool = False
) -> pd.DataFrame:
    """Apply all time-based feature functions in order."""
    df = add_time_since_signup(df, log_transform=log_transform)
    df = add_calendar_features(df, cyclical=cyclical)
    return df


if __name__ == "__main__":
    from src.data.load import load_all
    from src.data.clean import validate_schema, clean_fraud_pipeline

    data = load_all()
    validate_schema(data["fraud"], data["ip_to_country"], data["creditcard"])
    fraud = clean_fraud_pipeline(data["fraud"], data["ip_to_country"])

    fraud = add_time_features(fraud, log_transform=True)

    print("Created features:")
    print(fraud[[
        "time_since_signup_hours", "log_time_since_signup",
        "hour_of_day", "day_of_week",
        "hour_of_day_sin", "hour_of_day_cos", "class",
    ]].head())

    under_1hr = fraud["time_since_signup_hours"] < 1
    print(f"\n<1hr fraud rate: {fraud.loc[under_1hr, 'class'].mean():.4f}")
    print(f">=1hr fraud rate: {fraud.loc[~under_1hr, 'class'].mean():.4f}")