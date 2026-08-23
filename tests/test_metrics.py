import math

import pytest

from demand_forecasting.metrics import bias, mae, wmape


def test_metrics_have_expected_values():
    actual = [10, 20, 30]
    predicted = [12, 18, 33]
    assert mae(actual, predicted) == pytest.approx(7 / 3)
    assert wmape(actual, predicted) == pytest.approx(7 / 60)
    assert bias(actual, predicted) == pytest.approx(3 / 60)


def test_zero_demand_behavior_is_explicit():
    assert wmape([0, 0], [0, 0]) == 0
    assert math.isinf(wmape([0, 0], [1, 0]))
