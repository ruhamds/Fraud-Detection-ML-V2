"""Point-in-time (leakage) tests for src/features/velocity_features.py."""

import pandas as pd
import pytest

from src.features.velocity_features import add_velocity_features

FEATURE_COLS = ["device_prior_user_count", "device_shared_with_prior_user"]


def _make_df() -> pd.DataFrame:
    """Four transactions: D1 is used by users 1, 2, 4 (in time order); D2 by user 3."""
    return pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "device_id": ["D1", "D1", "D2", "D1"],
            "purchase_time": pd.to_datetime(
                [
                    "2015-01-01 10:00",
                    "2015-01-01 11:00",
                    "2015-01-01 11:30",
                    "2015-01-01 12:00",
                ]
            ),
        }
    )


def test_counts_follow_chronological_order():
    out = add_velocity_features(_make_df()).set_index("user_id")
    assert out.loc[1, "device_prior_user_count"] == 0  # first on D1
    assert out.loc[2, "device_prior_user_count"] == 1
    assert out.loc[4, "device_prior_user_count"] == 2
    assert out.loc[3, "device_prior_user_count"] == 0  # first on D2
    assert out.loc[1, "device_shared_with_prior_user"] == 0
    assert out.loc[2, "device_shared_with_prior_user"] == 1


def test_future_rows_do_not_change_past_features():
    """Appending later transactions must leave every earlier row's features unchanged."""
    base = _make_df()
    future = pd.DataFrame(
        {
            "user_id": [5, 6],
            "device_id": ["D2", "D2"],
            "purchase_time": pd.to_datetime(
                ["2015-01-02 09:00", "2015-01-02 10:00"]
            ),
        }
    )
    out_base = add_velocity_features(base).set_index("user_id")
    out_ext = add_velocity_features(
        pd.concat([base, future], ignore_index=True)
    ).set_index("user_id")

    pd.testing.assert_frame_equal(
        out_base[FEATURE_COLS], out_ext.loc[out_base.index, FEATURE_COLS]
    )


def test_input_row_order_does_not_matter():
    a = (
        add_velocity_features(_make_df())
        .set_index("user_id")[FEATURE_COLS]
        .sort_index()
    )
    shuffled = _make_df().sample(frac=1, random_state=0)
    b = (
        add_velocity_features(shuffled)
        .set_index("user_id")[FEATURE_COLS]
        .sort_index()
    )
    pd.testing.assert_frame_equal(a, b)


def test_non_datetime_purchase_time_raises():
    bad = _make_df().assign(purchase_time=lambda d: d["purchase_time"].astype(str))
    with pytest.raises(TypeError):
        add_velocity_features(bad)
