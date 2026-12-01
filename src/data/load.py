"""
load.py — Reliable loading of raw fraud-detection datasets.

Responsibility: "How do I reliably load the raw datasets?"
No cleaning, no schema validation, no feature engineering here — see clean.py.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Resolve project root relative to this file: src/data/load.py -> project root
# is two levels up. Confirmed working against the actual folder layout.
_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _ROOT / "data" / "raw"

_PATHS = {
    "fraud": _DATA_DIR / "Fraud_Data.csv",
    "ip_to_country": _DATA_DIR / "IpAddress_to_Country.csv",
    "creditcard": _DATA_DIR / "creditcard.csv",
}

_FRAUD_DATA_DTYPES = {
    "user_id": "int64",
    "device_id": "string",
    "source": "category",
    "browser": "category",
    "sex": "category",
    "age": "int64",
    "purchase_value": "int64",
    "class": "int8",
}
_FRAUD_DATA_PARSE_DATES = ["signup_time", "purchase_time"]

_IP_TO_COUNTRY_DTYPES = {"country": "string"}
_CREDITCARD_DTYPES = {"Class": "int8"}


def _read_csv_or_raise(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected raw data file at '{path}' but it does not exist. "
            f"Confirm the file is in data/raw/ with the exact expected filename."
        )
    try:
        df = pd.read_csv(path, **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Failed to parse '{path}' as CSV: {exc}") from exc
    if df.empty:
        raise ValueError(f"Loaded '{path}' but the resulting DataFrame is empty.")
    logger.info("Loaded %s: %d rows, %d columns", path.name, *df.shape)
    return df


def load_fraud_data() -> pd.DataFrame:
    return _read_csv_or_raise(
        _PATHS["fraud"], dtype=_FRAUD_DATA_DTYPES, parse_dates=_FRAUD_DATA_PARSE_DATES
    )


def load_ip_to_country() -> pd.DataFrame:
    return _read_csv_or_raise(_PATHS["ip_to_country"], dtype=_IP_TO_COUNTRY_DTYPES)


def load_creditcard() -> pd.DataFrame:
    return _read_csv_or_raise(_PATHS["creditcard"], dtype=_CREDITCARD_DTYPES)


def load_all() -> dict[str, pd.DataFrame]:
    return {
        "fraud": load_fraud_data(),
        "ip_to_country": load_ip_to_country(),
        "creditcard": load_creditcard(),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data = load_all()
    for name, df in data.items():
        print(f"\n{name}: {df.shape}")
        print(df.dtypes)
        nulls = df.isnull().sum()
        if (nulls > 0).any():
            print(nulls[nulls > 0])