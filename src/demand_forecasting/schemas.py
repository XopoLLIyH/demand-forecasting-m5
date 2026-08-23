from datetime import date

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    series_id: str
    horizon: int = Field(default=14, ge=7, le=30)


class ReplenishmentRequest(ForecastRequest):
    on_hand: float = Field(ge=0)
    on_order: float = Field(default=0, ge=0)
    lead_time_days: int = Field(default=7, ge=1, le=30)
    service_level: float = Field(default=0.95, ge=0.5, lt=1)


class ForecastPoint(BaseModel):
    date: date
    forecast: float


class ForecastResponse(BaseModel):
    series_id: str
    model: str
    points: list[ForecastPoint]


class ReplenishmentResponse(ForecastResponse):
    lead_time_demand: float
    safety_stock: float
    recommended_order: float
