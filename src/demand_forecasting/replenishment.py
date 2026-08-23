from statistics import NormalDist

import numpy as np
import pandas as pd


def recommend_order(
    forecast: pd.DataFrame,
    on_hand: float,
    on_order: float = 0,
    lead_time_days: int = 7,
    service_level: float = 0.95,
    residual_std: float = 0,
) -> dict[str, float]:
    if on_hand < 0 or on_order < 0:
        raise ValueError("Inventory values cannot be negative")
    if not 1 <= lead_time_days <= len(forecast):
        raise ValueError("lead_time_days must be within the forecast horizon")
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level must be in [0.5, 1)")
    lead_demand = float(forecast.sort_values("date")["forecast"].head(lead_time_days).sum())
    safety_stock = (
        NormalDist().inv_cdf(service_level) * max(0, residual_std) * np.sqrt(lead_time_days)
    )
    recommendation = max(0, np.ceil(lead_demand + safety_stock - on_hand - on_order))
    return {
        "lead_time_demand": round(lead_demand, 2),
        "safety_stock": round(float(safety_stock), 2),
        "recommended_order": float(recommendation),
    }
