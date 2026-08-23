import numpy as np
import pandas as pd

from demand_forecasting.features import build_features


def test_features_do_not_see_current_or_future_target():
    base = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=35),
            "series_id": "a",
            "sales": np.arange(35, dtype=float),
        }
    )
    original = build_features(base)
    changed = base.copy()
    changed.loc[20:, "sales"] = 999_999
    mutated = build_features(changed)
    feature_columns = [column for column in original if column.startswith(("lag_", "rolling_"))]
    pd.testing.assert_series_equal(
        original.loc[20, feature_columns], mutated.loc[20, feature_columns]
    )


def test_lag_seven_is_correct():
    frame = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=10), "series_id": "a", "sales": np.arange(10)}
    )
    assert build_features(frame).loc[7, "lag_7"] == 0
