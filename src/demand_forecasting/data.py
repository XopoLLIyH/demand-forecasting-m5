from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"date", "series_id", "sales"}


def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"])
    result["series_id"] = result["series_id"].astype(str)
    result["sales"] = pd.to_numeric(result["sales"], errors="raise").astype(float)
    if result.duplicated(["series_id", "date"]).any():
        raise ValueError("Each series_id/date pair must be unique")
    if (result["sales"] < 0).any():
        raise ValueError("Sales cannot be negative")
    return result.sort_values(["series_id", "date"]).reset_index(drop=True)


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return validate_frame(frame)


def make_demo_data(n_items: int = 10, days: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    rows = []
    for item in range(n_items):
        level = rng.uniform(2, 18)
        trend = rng.uniform(-0.002, 0.01) * np.arange(days)
        weekly = 1 + 0.3 * np.sin(2 * np.pi * (np.arange(days) + item) / 7)
        promotion = rng.random(days) < 0.05
        price = np.full(days, rng.uniform(2, 25)) * np.where(promotion, 0.85, 1.0)
        demand = np.maximum(0, level * weekly + trend + promotion * level * 0.7)
        sales = rng.poisson(demand).astype(float)
        rows.extend(
            {
                "date": date,
                "series_id": f"item_{item:03d}",
                "sales": sale,
                "sell_price": round(float(item_price), 2),
                "event_type": "promotion" if promo else "none",
            }
            for date, sale, item_price, promo in zip(dates, sales, price, promotion, strict=True)
        )
    return validate_frame(pd.DataFrame(rows))


def prepare_m5(raw_dir: str | Path, n_items: int = 100) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    sales = pd.read_csv(raw_dir / "sales_train_validation.csv", nrows=n_items)
    calendar = pd.read_csv(raw_dir / "calendar.csv")
    prices = pd.read_csv(raw_dir / "sell_prices.csv")
    id_columns = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_columns = [column for column in sales if column.startswith("d_")]
    long = sales.melt(id_vars=id_columns, value_vars=day_columns, var_name="d", value_name="sales")
    calendar_columns = [
        "d",
        "date",
        "wm_yr_wk",
        "wday",
        "month",
        "year",
        "event_type_1",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    ]
    long = long.merge(calendar[calendar_columns], on="d", how="left", validate="many_to_one")
    long = long.merge(
        prices, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one"
    )
    long = long.rename(columns={"id": "series_id", "event_type_1": "event_type"})
    long["event_type"] = long["event_type"].fillna("none")
    long["sell_price"] = (
        long.groupby("series_id")["sell_price"].transform(lambda x: x.ffill().bfill()).fillna(0)
    )
    return validate_frame(long.drop(columns=["d", "wm_yr_wk"]))


def save_data(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)
