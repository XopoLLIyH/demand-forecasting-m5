import pandas as pd

from demand_forecasting.backtest import backtest, time_folds
from demand_forecasting.data import make_demo_data


def test_time_folds_are_strictly_ordered():
    frame = make_demo_data(n_items=2, days=160)
    folds = time_folds(frame, horizon=7, n_folds=2, min_train_days=90)
    assert all(fold.train_end < fold.valid_start <= fold.valid_end for fold in folds)
    assert folds[0].valid_end < folds[1].valid_start


def test_baseline_backtest_returns_all_metrics():
    frame = make_demo_data(n_items=2, days=120)
    summary, folds, predictions = backtest(frame, "baseline", horizon=7, n_folds=2)
    assert set(summary) == {"wmape", "mae", "bias"}
    assert len(folds) == 2
    assert len(predictions) == 2 * 2 * 7
    assert pd.notna(predictions["forecast"]).all()
