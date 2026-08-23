from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from demand_forecasting.config import settings
from demand_forecasting.models import ModelBundle
from demand_forecasting.replenishment import recommend_order
from demand_forecasting.schemas import (
    ForecastRequest,
    ForecastResponse,
    ReplenishmentRequest,
    ReplenishmentResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = (
        ModelBundle.load(settings.model_path) if settings.model_path.exists() else None
    )
    yield


app = FastAPI(title="Demand Forecasting API", version="0.1.0", lifespan=lifespan)


def get_bundle(request: Request) -> ModelBundle:
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(
            status_code=503, detail="Model artifact is not available; run training first"
        )
    return bundle


@app.get("/health")
def health(request: Request):
    bundle = request.app.state.bundle
    return {
        "status": "ok" if bundle else "not_ready",
        "model": bundle.model_name if bundle else None,
        "trained_at": bundle.trained_at if bundle else None,
    }


@app.post("/forecast", response_model=ForecastResponse)
def forecast(payload: ForecastRequest, request: Request):
    bundle = get_bundle(request)
    try:
        values = bundle.forecast(payload.series_id, payload.horizon)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "series_id": payload.series_id,
        "model": bundle.model_name,
        "points": values[["date", "forecast"]].to_dict("records"),
    }


@app.post("/replenishment", response_model=ReplenishmentResponse)
def replenishment(payload: ReplenishmentRequest, request: Request):
    bundle = get_bundle(request)
    if payload.lead_time_days > payload.horizon:
        raise HTTPException(status_code=422, detail="lead_time_days cannot exceed horizon")
    try:
        values = bundle.forecast(payload.series_id, payload.horizon)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    recommendation = recommend_order(
        values,
        payload.on_hand,
        payload.on_order,
        payload.lead_time_days,
        payload.service_level,
        bundle.residual_std.get(payload.series_id, 0),
    )
    return {
        "series_id": payload.series_id,
        "model": bundle.model_name,
        "points": values[["date", "forecast"]].to_dict("records"),
        **recommendation,
    }
