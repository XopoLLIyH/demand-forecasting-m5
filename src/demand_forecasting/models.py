from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from demand_forecasting.features import build_features, future_rows

TARGET = "sales"
IGNORED = {"sales", "date", "id", "d"}


class SeasonalBaseline:
    name = "baseline"

    def fit(self, frame: pd.DataFrame) -> "SeasonalBaseline":
        return self

    def predict_rows(self, frame: pd.DataFrame) -> np.ndarray:
        featured = build_features(frame)
        fallback = featured.groupby("series_id")["sales"].transform(
            lambda x: x.shift(1).expanding().mean()
        )
        return featured["lag_7"].fillna(fallback).fillna(0).clip(lower=0).to_numpy()


class GradientBoostingModel:
    def __init__(self, kind: str = "catboost", random_state: int = 42, **params: Any):
        if kind not in {"catboost", "lightgbm"}:
            raise ValueError("kind must be catboost or lightgbm")
        self.kind = kind
        self.name = kind
        self.random_state = random_state
        self.params = params
        self.feature_columns: list[str] = []
        self.category_maps: dict[str, dict[str, int]] = {}
        self.estimator: Any = None

    def _encode(self, frame: pd.DataFrame, fitting: bool = False) -> pd.DataFrame:
        data = frame.copy()
        columns = self.feature_columns or [column for column in data if column not in IGNORED]
        data = data.reindex(columns=columns)
        for column in data:
            if not pd.api.types.is_numeric_dtype(data[column]):
                values = data[column].fillna("unknown").astype(str)
                if fitting:
                    uniques = sorted(values.unique())
                    self.category_maps[column] = {
                        value: index for index, value in enumerate(uniques)
                    }
                mapping = self.category_maps.get(column, {})
                data[column] = values.map(mapping).fillna(-1)
        return data.replace([np.inf, -np.inf], np.nan).fillna(-1).astype(float)

    def fit(self, frame: pd.DataFrame) -> "GradientBoostingModel":
        featured = build_features(frame).dropna(subset=[TARGET])
        self.feature_columns = [column for column in featured if column not in IGNORED]
        x = self._encode(featured, fitting=True)
        y = featured[TARGET].to_numpy()
        if self.kind == "catboost":
            try:
                from catboost import CatBoostRegressor
            except ImportError as exc:
                raise ImportError(
                    "Install the catboost extra: pip install -e '.[catboost]'"
                ) from exc
            defaults = {
                "iterations": 400,
                "depth": 8,
                "learning_rate": 0.05,
                "loss_function": "MAE",
                "verbose": False,
            }
            self.estimator = CatBoostRegressor(
                random_seed=self.random_state, **(defaults | self.params)
            )
        else:
            try:
                from lightgbm import LGBMRegressor
            except ImportError as exc:
                raise ImportError(
                    "Install the lightgbm extra: pip install -e '.[lightgbm]'"
                ) from exc
            defaults = {
                "n_estimators": 400,
                "num_leaves": 31,
                "learning_rate": 0.05,
                "objective": "regression_l1",
                "verbosity": -1,
            }
            self.estimator = LGBMRegressor(
                random_state=self.random_state, **(defaults | self.params)
            )
        self.estimator.fit(x, y)
        return self

    def predict_rows(self, frame: pd.DataFrame) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Model is not fitted")
        featured = build_features(frame)
        return np.maximum(0, self.estimator.predict(self._encode(featured)))


def make_model(name: str, **params: Any):
    return SeasonalBaseline() if name == "baseline" else GradientBoostingModel(name, **params)


def recursive_forecast(model, history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    working = history.copy()
    future = future_rows(history, horizon)
    predictions = []
    for date in sorted(future["date"].unique()):
        current = future[future["date"] == date].copy()
        combined = pd.concat([working, current], ignore_index=True)
        values = model.predict_rows(combined)[-len(current) :]
        current["sales"] = np.maximum(0, values)
        current["forecast"] = current["sales"]
        predictions.append(current[["date", "series_id", "forecast"]])
        working = pd.concat([working, current.drop(columns="forecast")], ignore_index=True)
    return pd.concat(predictions, ignore_index=True)


@dataclass
class ModelBundle:
    model: Any
    history: pd.DataFrame
    model_name: str
    trained_at: str
    residual_std: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)

    def forecast(self, series_id: str, horizon: int) -> pd.DataFrame:
        if series_id not in set(self.history["series_id"]):
            raise KeyError(f"Unknown series_id: {series_id}")
        return recursive_forecast(
            self.model, self.history[self.history["series_id"] == series_id], horizon
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        return joblib.load(path)
