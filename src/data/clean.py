"""
clean.py — Make the raw data trustworthy.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


_FRAUD_DATA_REQUIRED_COLUMNS = {
    "user_id", "signup_time", "purchase_time", "purchase_value", "device_id",
    "source", "browser", "sex", "age", "ip_address", "class",
}
_IP_TO_COUNTRY_REQUIRED_COLUMNS = {
    "lower_bound_ip_address", "upper_bound_ip_address", "country",
}
_CREDITCARD_REQUIRED_COLUMNS = {"Time", "Amount", "Class"}


def validate_schema(fraud, ip_to_country, creditcard):
    missing = _FRAUD_DATA_REQUIRED_COLUMNS - set(fraud.columns)
    assert not missing, f"fraud_data missing required columns: {missing}"

    missing = _IP_TO_COUNTRY_REQUIRED_COLUMNS - set(ip_to_country.columns)
    assert not missing, f"ip_to_country missing required columns: {missing}"

    missing = _CREDITCARD_REQUIRED_COLUMNS - set(creditcard.columns)
    assert not missing, f"creditcard missing required columns: {missing}"

    v_cols = {f"V{i}" for i in range(1, 29)}
    missing = v_cols - set(creditcard.columns)
    assert not missing, f"creditcard missing PCA columns: {missing}"

    assert set(fraud["class"].unique()) <= {0, 1}, "fraud_data 'class' is not binary"
    assert set(creditcard["Class"].unique()) <= {0, 1}, "creditcard 'Class' is not binary"

    assert pd.api.types.is_datetime64_any_dtype(fraud["signup_time"]), (
        "signup_time is not datetime — check load.py parse_dates"
    )
    assert pd.api.types.is_datetime64_any_dtype(fraud["purchase_time"]), (
        "purchase_time is not datetime — check load.py parse_dates"
    )
    bad_order = (fraud["purchase_time"] < fraud["signup_time"]).sum()
    assert bad_order == 0, (
        f"{bad_order} rows have purchase_time before signup_time — "
        f"investigate before proceeding, do not silently drop"
    )

    bad_ranges = (ip_to_country["upper_bound_ip_address"]
                  < ip_to_country["lower_bound_ip_address"]).sum()
    assert bad_ranges == 0, f"{bad_ranges} rows in ip_to_country have upper < lower bound"

    assert (fraud["ip_address"] >= 0).all(), "fraud_data has negative ip_address values"

    logger.info("Schema validation passed for all three datasets.")


def drop_duplicates(df, subset=None, name=""):
    before = len(df)
    deduped = df.drop_duplicates(subset=subset)
    n_dropped = before - len(deduped)
    if n_dropped:
        logger.info("%s: dropped %d duplicate rows", name or "dataset", n_dropped)
    else:
        logger.info("%s: no duplicates found", name or "dataset")
    return deduped.reset_index(drop=True)


def convert_ip_columns_to_int(fraud, ip_to_country):
    fraud = fraud.copy()
    ip_to_country = ip_to_country.copy()

    fraud["ip_address"] = fraud["ip_address"].astype("int64")
    ip_to_country["lower_bound_ip_address"] = (
        ip_to_country["lower_bound_ip_address"].astype("int64")
    )
    ip_to_country["upper_bound_ip_address"] = (
        ip_to_country["upper_bound_ip_address"].astype("int64")
    )
    return fraud, ip_to_country


def merge_ip_to_country(fraud, ip_to_country):
    fraud_sorted = fraud.sort_values("ip_address").reset_index(drop=True)
    lookup_sorted = ip_to_country.sort_values("lower_bound_ip_address").reset_index(drop=True)

    merged = pd.merge_asof(
        fraud_sorted,
        lookup_sorted[["lower_bound_ip_address", "upper_bound_ip_address", "country"]],
        left_on="ip_address",
        right_on="lower_bound_ip_address",
        direction="backward",
    )

    within_range = merged["ip_address"] <= merged["upper_bound_ip_address"]
    merged.loc[~within_range, "country"] = "Unknown"

    n_unmatched = (~within_range).sum()
    if n_unmatched:
        logger.warning(
            "%d / %d fraud_data rows (%.2f%%) did not fall inside any known IP range "
            "and were labeled 'Unknown'",
            n_unmatched, len(merged), 100 * n_unmatched / len(merged),
        )

    merged = merged.drop(columns=["lower_bound_ip_address", "upper_bound_ip_address"])
    return merged


def clean_fraud_pipeline(fraud, ip_to_country):
    fraud = drop_duplicates(fraud, name="fraud_data")
    ip_to_country = drop_duplicates(ip_to_country, name="ip_to_country")

    fraud, ip_to_country = convert_ip_columns_to_int(fraud, ip_to_country)
    enriched = merge_ip_to_country(fraud, ip_to_country)

    return enriched


def clean_creditcard(creditcard):
    return drop_duplicates(creditcard, name="creditcard")


if __name__ == "__main__":
    from src.data.load import load_all

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    data = load_all()
    validate_schema(data["fraud"], data["ip_to_country"], data["creditcard"])

    fraud_clean = clean_fraud_pipeline(data["fraud"], data["ip_to_country"])
    creditcard_clean = clean_creditcard(data["creditcard"])

    print(f"\nfraud_clean: {fraud_clean.shape}")
    print(fraud_clean[["ip_address", "country"]].head())
    print(f"\ncreditcard_clean: {creditcard_clean.shape}")