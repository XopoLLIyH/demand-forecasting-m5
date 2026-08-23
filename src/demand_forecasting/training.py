from datetime import UTC, datetime
from pathlib import Path

import mlflow

from demand_forecasting.backtest import backtest, residual_std
from demand_forecasting.config import settings
from demand_forecasting.data import load_data
from demand_forecasting.models import ModelBundle, make_model


def train(
    data_path: str | Path, model_name: str, horizon: int, output: str | Path, n_folds: int = 3
) -> ModelBundle:
    frame = load_data(data_path)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    with mlflow.start_run(run_name=f"{model_name}-{datetime.now(UTC):%Y%m%d-%H%M%S}"):
        mlflow.log_params(
            {
                "model": model_name,
                "horizon": horizon,
                "n_folds": n_folds,
                "rows": len(frame),
                "series": frame["series_id"].nunique(),
            }
        )
        summary, fold_metrics, predictions = backtest(frame, model_name, horizon, n_folds)
        mlflow.log_metrics(summary)
        model = make_model(model_name).fit(frame)
        bundle = ModelBundle(
            model,
            frame,
            model_name,
            datetime.now(UTC).isoformat(),
            residual_std(predictions),
            summary,
        )
        bundle.save(output)
        fold_path = Path(output).with_name("backtest_metrics.csv")
        prediction_path = Path(output).with_name("backtest_predictions.csv")
        fold_metrics.to_csv(fold_path, index=False)
        predictions.to_csv(prediction_path, index=False)
        mlflow.log_artifacts(str(Path(output).parent), artifact_path="model")
    return bundle
