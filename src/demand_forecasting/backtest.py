from dataclasses import dataclass

import numpy as np
import pandas as pd

from demand_forecasting.metrics import all_metrics
from demand_forecasting.models import make_model, recursive_forecast


@dataclass(frozen=True)
class Fold:
    number: int
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp


def time_folds(
    frame: pd.DataFrame, horizon: int = 28, n_folds: int = 3, min_train_days: int = 90
) -> list[Fold]:
    dates = np.array(sorted(pd.to_datetime(frame["date"]).unique()))
    required = min_train_days + horizon * n_folds
    if len(dates) < required:
        raise ValueError(f"Need at least {required} daily observations, got {len(dates)}")
    folds = []
    for number in range(n_folds):
        valid_end_index = len(dates) - horizon * (n_folds - number - 1) - 1
        valid_start_index = valid_end_index - horizon + 1
        folds.append(
            Fold(
                number,
                pd.Timestamp(dates[valid_start_index - 1]),
                pd.Timestamp(dates[valid_start_index]),
                pd.Timestamp(dates[valid_end_index]),
            )
        )
    return folds


def backtest(
    frame: pd.DataFrame,
    model_name: str = "baseline",
    horizon: int = 28,
    n_folds: int = 3,
    **model_params,
):
    predictions = []
    fold_metrics = []
    for fold in time_folds(frame, horizon, n_folds):
        train = frame[frame["date"] <= fold.train_end].copy()
        valid = frame[
            (frame["date"] >= fold.valid_start) & (frame["date"] <= fold.valid_end)
        ].copy()
        model = make_model(model_name, **model_params).fit(train)
        predicted = recursive_forecast(model, train, horizon)
        joined = valid[["date", "series_id", "sales"]].merge(
            predicted, on=["date", "series_id"], how="inner", validate="one_to_one"
        )
        metrics = all_metrics(joined["sales"], joined["forecast"])
        metrics["fold"] = fold.number
        fold_metrics.append(metrics)
        joined["fold"] = fold.number
        predictions.append(joined)
    metrics_frame = pd.DataFrame(fold_metrics)
    summary = {key: float(metrics_frame[key].mean()) for key in ("wmape", "mae", "bias")}
    return summary, metrics_frame, pd.concat(predictions, ignore_index=True)


def residual_std(predictions: pd.DataFrame) -> dict[str, float]:
    errors = predictions.assign(error=lambda x: x["sales"] - x["forecast"])
    return errors.groupby("series_id")["error"].std().fillna(0).to_dict()
