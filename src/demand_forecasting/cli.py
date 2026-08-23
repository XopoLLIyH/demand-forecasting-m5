from pathlib import Path

import typer

from demand_forecasting.backtest import backtest
from demand_forecasting.data import load_data, make_demo_data, prepare_m5, save_data
from demand_forecasting.models import ModelBundle, recursive_forecast

app = typer.Typer(no_args_is_help=True, help="Demand forecasting pipeline")


@app.command("make-demo-data")
def demo(
    output: Path = Path("data/processed/demo.csv"),
    n_items: int = 10,
    days: int = 400,
    seed: int = 42,
):
    frame = make_demo_data(n_items, days, seed)
    save_data(frame, output)
    typer.echo(f"Saved {len(frame):,} rows to {output}")


@app.command("prepare-m5")
def prepare(raw_dir: Path, output: Path = Path("data/processed/m5_subset.csv"), n_items: int = 100):
    frame = prepare_m5(raw_dir, n_items)
    save_data(frame, output)
    typer.echo(f"Saved {len(frame):,} rows / {frame.series_id.nunique()} series to {output}")


@app.command("backtest")
def backtest_command(data: Path, model: str = "baseline", horizon: int = 28, n_folds: int = 3):
    summary, folds, _ = backtest(load_data(data), model, horizon, n_folds)
    typer.echo(folds.to_string(index=False))
    typer.echo(f"Summary: {summary}")


@app.command()
def train(
    data: Path,
    model: str = "baseline",
    horizon: int = 28,
    output: Path = Path("artifacts/model.joblib"),
    n_folds: int = 3,
):
    from demand_forecasting.training import train as train_pipeline

    if model not in {"baseline", "catboost", "lightgbm"}:
        raise typer.BadParameter("model must be baseline, catboost or lightgbm")
    bundle = train_pipeline(data, model, horizon, output, n_folds)
    typer.echo(f"Saved {bundle.model_name} model to {output}; metrics={bundle.metrics}")


@app.command()
def predict(
    data: Path,
    model_path: Path = Path("artifacts/model.joblib"),
    horizon: int = 14,
    output: Path = Path("artifacts/forecast.csv"),
):
    bundle = ModelBundle.load(model_path)
    forecast = recursive_forecast(bundle.model, load_data(data), horizon)
    output.parent.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(output, index=False)
    typer.echo(f"Saved {len(forecast):,} predictions to {output}")


if __name__ == "__main__":
    app()
