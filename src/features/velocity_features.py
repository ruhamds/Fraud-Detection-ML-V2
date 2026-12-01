"""
velocity_features.py — Derive behavioral fraud signals (device sharing).
"""

from __future__ import annotations

import pandas as pd


def _validate_required_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if not pd.api.types.is_datetime64_any_dtype(df["purchase_time"]):
        raise TypeError(
            f"'purchase_time' is not datetime-typed (got {df['purchase_time'].dtype}). "
            f"Check that load.py's parse_dates was applied."
        )


def _prior_distinct_user_count(group: pd.DataFrame) -> pd.Series:
    """For one device's transactions (already chronological), return per-row
    count of distinct user_ids seen on this device strictly before that row.
    """
    seen: set = set()
    counts = []
    for uid in group["user_id"]:
        counts.append(len(seen))
        seen.add(uid)
    return pd.Series(counts, index=group.index)


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add device_prior_user_count and device_shared_with_prior_user.

    device_prior_user_count: distinct users seen on this device strictly
    before this transaction. 0 for every device's first transaction, by
    construction — no future user is knowable at that point.

    device_shared_with_prior_user: 1 if device_prior_user_count > 0, else 0.
    This is the model-facing binary feature.
    """
    _validate_required_columns(df, ["user_id", "device_id", "purchase_time"])

    df = df.sort_values(
        ["purchase_time", "user_id", "device_id"], kind="stable"
    ).copy()

    df["device_prior_user_count"] = (
        df.groupby("device_id", group_keys=False)
        .apply(_prior_distinct_user_count, include_groups=False)
    )
    df["device_shared_with_prior_user"] = (
        (df["device_prior_user_count"] > 0).astype("int8")
    )

    return df


if __name__ == "__main__":
    from src.data.load import load_all
    from src.data.clean import validate_schema, clean_fraud_pipeline

    data = load_all()
    validate_schema(data["fraud"], data["ip_to_country"], data["creditcard"])
    fraud = clean_fraud_pipeline(data["fraud"], data["ip_to_country"])

    fraud = add_velocity_features(fraud)

    print("Created features:")
    print(fraud[[
        "device_id", "user_id", "purchase_time",
        "device_prior_user_count", "device_shared_with_prior_user", "class",
    ]].head(10))

    first_txn_counts = (
        fraud.sort_values("purchase_time")
        .groupby("device_id")["device_prior_user_count"]
        .first()
    )
    assert (first_txn_counts == 0).all(), (
        "Some device's first transaction has a nonzero prior user count — "
        "bug in sort/grouping logic"
    )
    print("\nSanity check passed: every device's first transaction has count == 0")

    print("\nOverall fraud rate:", fraud["class"].mean())
    print("\nFraud rate by device_shared_with_prior_user (leakage-safe):")
    print(
        fraud.groupby("device_shared_with_prior_user")["class"]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "fraud_count", "mean": "fraud_rate"})
    )