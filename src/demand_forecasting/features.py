import numpy as np
import pandas as pd

LAGS = (1, 7, 14, 28)
WINDOWS = (7, 28)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build causal features. Every target-derived feature for t uses values < t."""
    result = frame.copy()
    result["_original_order"] = np.arange(len(result))
    result = result.sort_values(["series_id", "date"])
    dates = pd.to_datetime(result["date"])
    result["day_of_week"] = dates.dt.dayofweek
    result["day_of_month"] = dates.dt.day
    result["month"] = dates.dt.month
    result["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    result["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
    grouped = result.groupby("series_id", sort=False)["sales"]
    for lag in LAGS:
        result[f"lag_{lag}"] = grouped.shift(lag)
    shifted = grouped.shift(1)
    for window in WINDOWS:
        by_series = shifted.groupby(result["series_id"], sort=False)
        result[f"rolling_mean_{window}"] = by_series.transform(
            lambda x, w=window: x.rolling(w, min_periods=1).mean()
        )
        result[f"rolling_std_{window}"] = by_series.transform(
            lambda x, w=window: x.rolling(w, min_periods=2).std()
        ).fillna(0)
    if "sell_price" not in result:
        result["sell_price"] = 0.0
    result["sell_price"] = (
        result.groupby("series_id")["sell_price"].transform(lambda x: x.ffill().bfill()).fillna(0)
    )
    return result.sort_values("_original_order").drop(columns="_original_order")


def future_rows(history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    if not 7 <= horizon <= 30:
        raise ValueError("horizon must be between 7 and 30 days")
    latest = history.sort_values("date").groupby("series_id", as_index=False).tail(1)
    rows = []
    for _, row in latest.iterrows():
        for step in range(1, horizon + 1):
            future = {column: row[column] for column in history.columns if column != "sales"}
            future["date"] = pd.Timestamp(row["date"]) + pd.Timedelta(days=step)
            future["sales"] = np.nan
            rows.append(future)
    return pd.DataFrame(rows)[history.columns]
