import pandas as pd

from demand_forecasting.replenishment import recommend_order


def test_order_accounts_for_stock_and_pipeline_inventory():
    forecast = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=7), "forecast": [10.0] * 7}
    )
    result = recommend_order(forecast, on_hand=20, on_order=10, lead_time_days=7, service_level=0.5)
    assert result["lead_time_demand"] == 70
    assert result["safety_stock"] == 0
    assert result["recommended_order"] == 40


def test_order_is_never_negative():
    forecast = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=7), "forecast": [1.0] * 7})
    assert recommend_order(forecast, on_hand=100)["recommended_order"] == 0
